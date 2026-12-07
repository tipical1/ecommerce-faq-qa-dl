"""Train the matched M4a/M4b comparison and evaluate full-bank and Top-10 reranking."""

import argparse
from dataclasses import dataclass
import random

import numpy as np
import torch
from torch.nn import functional as F

from src.data.dataset_io import read_json, read_jsonl
from src.data.prepare_data import write_json
from src.eval.metrics import measure_latency_ms
from src.models.bi_encoder import BiEncoder
from src.models.cross_encoder import CrossEncoder, rdrop_loss
from src.train.train_bi_encoder import NAMES as BI_NAMES, dense_scores
from src.train.wp2_common import (
    DEVICE, SEED, Datasets, TokenBank, add_common_args, faq_report, finish_save, length_batches,
    load_backbone, optimizer_setup, pair_report, restore_checkpoint, run_epochs, seed_cuda,
    setup_trainable_layers, update_step, validation_values,
)


NAMES = {
    "m4a": ("m4_crossencoder_no_rdrop", "m4_no_rdrop_history.csv", 0.0),
    "m4b": ("m4_crossencoder_rdrop", "m4_rdrop_history.csv", 0.5),
}


class CrossPairs:
    def __init__(self, tokenizer, rows, length):
        left = [row["text_a"] for row in rows]
        right = [row["text_b"] for row in rows]
        self.bank = TokenBank(tokenizer, left, length, right)
        self.labels = torch.tensor([row["label"] for row in rows], dtype=torch.long, device=DEVICE)

    def batches(self, size, rng=None):
        return length_batches(self.bank.lengths, size, self.bank.max_length, rng)

    @torch.inference_mode()
    def predict(self, model, batch_size):
        assert not model.training
        logits = torch.empty((len(self.labels), 2), dtype=torch.float32, device=DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            for indices, width in self.batches(batch_size):
                logits[indices] = model(**self.bank.batch(indices, width)).float()
        return self.labels.cpu().numpy(), model.positive_scores(logits).cpu().numpy(), F.cross_entropy(logits, self.labels).item()

    def train_epoch(self, model, args, epoch, alpha, optimizer, schedule, scaler):
        total = torch.zeros((), device=DEVICE)
        for indices, width in self.batches(args.batch_size, random.Random(SEED + epoch)):
            optimizer.zero_grad(set_to_none=True)
            batch = self.bank.batch(indices, width)
            labels = self.labels[indices]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                if alpha:
                    first, second = model.paired_forward(batch, args.trainable_layers)
                    loss = rdrop_loss(first, second, labels, alpha)
                else:
                    loss = F.cross_entropy(model(**batch).float(), labels)
            update_step(loss, model, optimizer, schedule, scaler)
            total += loss.detach().float() * len(indices)
        return total.item() / len(self.labels)


@dataclass
class CrossReranking:
    bank: TokenBank
    candidates: np.ndarray
    faq_ids: list

    @classmethod
    def from_candidates(cls, tokenizer, rows, kb, candidates, length):
        left = [row["query"] for row in rows for _ in range(candidates.shape[1])]
        right = [kb[index]["standard_question"] for index in candidates.ravel()]
        return cls(TokenBank(tokenizer, left, length, right), candidates, [row["faq_id"] for row in kb])

    @torch.inference_mode()
    def predict(self, model, batch_size):
        scores = torch.empty(self.candidates.size, device=DEVICE)
        batches = length_batches(self.bank.lengths, batch_size, self.bank.max_length)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            for indices, width in batches:
                scores[indices] = model.positive_scores(model(**self.bank.batch(indices, width)))
        ranks = np.argsort(-scores.cpu().numpy().reshape(self.candidates.shape), axis=1, kind="stable")
        ordered = np.take_along_axis(self.candidates, ranks, axis=1)
        return [[self.faq_ids[index] for index in row] for row in ordered]


def m3_candidates(args, data):
    checkpoint = args.checkpoints_dir / BI_NAMES["m3"]
    model, tokenizer, source = restore_checkpoint(checkpoint, BiEncoder)
    queries = [row["query"] for row in data.faq_val + data.faq_test]
    kb_questions = [row["standard_question"] for row in data.kb]
    scores = dense_scores(model, tokenizer, queries, kb_questions, source["max_length"], args.batch_size)
    ranks = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    return ranks[:len(data.faq_val)], ranks[len(data.faq_val):], source


def full_kb_evaluation(model, tokenizer, rows, kb, max_length):
    questions = [row["standard_question"] for row in kb]
    ids = [row["faq_id"] for row in kb]
    recorded = {}

    @torch.inference_mode()
    def query_all(query):
        inputs = tokenizer([query] * len(kb), text_pair=questions, truncation=True, padding=True,
                           pad_to_multiple_of=8, max_length=max_length, return_tensors="pt").to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            predictions = model.positive_scores(model(**inputs))
        indices = predictions.argsort(descending=True, stable=True)[:5].cpu().tolist()
        recorded[query] = [ids[index] for index in indices]

    queries = [row["query"] for row in rows]
    latency = measure_latency_ms(query_all, queries)
    return [recorded[query] for query in queries], latency


def train(args):
    data = Datasets.load(args.data_dir)
    seed_cuda()
    val_candidates, test_candidates, previous = m3_candidates(args, data)
    # Initialization and batch order are shared across the two ablation runs.
    seed_cuda()
    encoder, tokenizer, source = load_backbone(previous["backbone"])
    if source["backbone_revision"] != previous["backbone_revision"]:
        raise ValueError("M4 must start from the same backbone revision as M2/M3")
    source["fallback_failures"] = previous["fallback_failures"]
    name, history_file, alpha = NAMES[args.stage]
    model_options = {"dropout": .1}
    model = setup_trainable_layers(CrossEncoder(encoder, **model_options), args.trainable_layers)
    mined = read_jsonl(args.outputs_dir / "hard_negatives.jsonl")
    train_rows = data.af_train + data.faq_train + mined
    training = CrossPairs(tokenizer, train_rows, args.max_length)
    val = CrossPairs(tokenizer, data.af_val, args.max_length)
    val_rerank = CrossReranking.from_candidates(tokenizer, data.faq_val, data.kb, val_candidates, args.max_length)
    steps = len(training.batches(args.batch_size))
    optimizer, schedule, scaler = optimizer_setup(model, args.lr, steps * args.epochs)
    print(f"{name}: alpha={alpha}, batch={args.batch_size}, {len(train_rows)} pairs "
          f"per epoch, {args.epochs} epochs on {DEVICE}", flush=True)

    def validate():
        pair = val.predict(model, args.batch_size)
        rankings = val_rerank.predict(model, args.batch_size)
        return validation_values(pair, data.faq_val, rankings)

    training_info = run_epochs(model, args, lambda epoch: training.train_epoch(
        model, args, epoch, alpha, optimizer, schedule, scaler), validate, history_file)
    model.eval()
    result = {
        "model": name, **source, **training_info,
        "model_options": model_options, "max_length": args.max_length, "rdrop_alpha": alpha,
        "training_counts": {"afqmc": len(data.af_train), "faq": len(data.faq_train), "mined": len(mined)},
        "objective": "cross entropy" if not alpha else "mean cross entropy + symmetric KL",
        "rdrop_reuses_frozen_prefix": bool(alpha),
        "selection": "mean(AFQMC val Macro-F1 at 0.5, FAQ M3 Top-10 rerank val Recall@1)",
    }
    finish_save(args.checkpoints_dir / name, model, tokenizer, result)
    val_pair = val.predict(model, args.batch_size)
    test = CrossPairs(tokenizer, data.af_test, args.max_length)
    test_pair = test.predict(model, args.batch_size)
    rerank = CrossReranking.from_candidates(tokenizer, data.faq_test, data.kb, test_candidates, args.max_length)
    reranked = rerank.predict(model, args.batch_size)
    source_ranks = [[rerank.faq_ids[index] for index in row] for row in test_candidates]
    print(f"{name}: scoring all {len(data.kb)} FAQs for each of {len(data.faq_test)} queries", flush=True)
    full_ranks, latency = full_kb_evaluation(model, tokenizer, data.faq_test, data.kb, args.max_length)
    result.update(
        afqmc=pair_report(val_pair, test_pair),
        faq=faq_report(data.faq_test, full_ranks),
        faq_m3_top10_rerank=faq_report(data.faq_test, reranked),
        faq_m3_before_rerank=faq_report(data.faq_test, source_ranks),
        latency_ms=latency,
        latency_protocol={"device": str(DEVICE), "query_count": len(data.faq_test), "warmup": 10,
                          "scored_candidates_per_query": len(data.kb), "tokenization_included": True},
    )
    write_json(args.outputs_dir / f"{name}.json", result)
    print(f"{name}: {training_info['train_time_sec']:.1f}s; AFQMC F1={result['afqmc']['macro_f1']:.4f}; "
          f"FAQ full R@1={result['faq']['overall']['recall_at_1']:.4f}; "
          f"FAQ rerank R@1={result['faq_m3_top10_rerank']['overall']['recall_at_1']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(NAMES))
    parser.add_argument("--epochs", type=int, default=3)
    add_common_args(parser, batch=128, length=96)
    train(parser.parse_args())


if __name__ == "__main__":
    main()

