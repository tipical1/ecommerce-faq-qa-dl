"""Train M2/M3 and mine FAQ hard negatives using BM25 and the M2 checkpoint."""

import argparse
from collections import Counter
import random

import numpy as np
import torch

from src.data.dataset_io import read_json, read_jsonl
from src.data.prepare_data import write_json, write_jsonl
from src.eval.metrics import measure_latency_ms
from src.models.bi_encoder import BiEncoder, HardNegativeInfoNCELoss, PairwiseCosineBCELoss
from src.models.lexical_baseline import LexicalBaseline
from src.train.wp2_common import (
    DEVICE, SEED, Datasets, TokenBank, add_common_args, faq_report, finish_save, length_batches,
    load_backbone, optimizer_setup, pair_report, restore_checkpoint, run_epochs,
    seed_cuda, setup_trainable_layers, update_step, validation_values,
)


NAMES = {"m2": "m2_biencoder_base", "m3": "m3_biencoder_hnm"}


def unique_bank(tokenizer, texts, max_length):
    by_text = dict.fromkeys(texts)
    by_text = {text: index for index, text in enumerate(by_text)}
    return TokenBank(tokenizer, by_text, max_length), by_text


def row_ids(rows, by_text):
    return np.asarray([(by_text[row["text_a"]], by_text[row["text_b"]]) for row in rows], dtype=np.int64)


@torch.inference_mode()
def encode_bank(model, bank, batch_size):
    vectors = None
    batches = length_batches(bank.lengths, batch_size, bank.max_length)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for indices, width in batches:
            result = model(**bank.batch(indices, width))
            if vectors is None:
                vectors = torch.empty((len(bank.lengths), result.shape[1]), dtype=torch.float32, device=DEVICE)
            vectors[indices] = result
    return vectors


class BiEvaluation:
    def __init__(self, tokenizer, pairs, queries, kb, length):
        questions = [row["standard_question"] for row in kb]
        texts = [text for row in pairs for text in (row["text_a"], row["text_b"])]
        texts.extend(row["query"] for row in queries)
        self.bank, by_text = unique_bank(tokenizer, texts + questions, length)
        self.pair_ids = row_ids(pairs, by_text)
        self.labels = np.asarray([row["label"] for row in pairs])
        self.query_ids = [by_text[row["query"]] for row in queries]
        self.kb_ids = [by_text[question] for question in questions]
        self.faq_ids = [row["faq_id"] for row in kb]

    @torch.inference_mode()
    def predict(self, model, batch_size):
        vectors = encode_bank(model, self.bank, batch_size)
        left, right = self.pair_ids.T
        logits = model.pair_logits(vectors[left], vectors[right]).float()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, torch.as_tensor(self.labels, device=DEVICE, dtype=torch.float32)).item()
        kb_vectors = vectors[self.kb_ids].contiguous()
        ordered = (vectors[self.query_ids] @ kb_vectors.T).argsort(dim=1, descending=True, stable=True)
        rankings = [[self.faq_ids[i] for i in indices] for indices in ordered[:, :10].tolist()]
        return (self.labels, logits.sigmoid().cpu().numpy(), loss), rankings, kb_vectors


def dense_scores(model, tokenizer, queries, questions, max_length, batch_size):
    query_vectors = encode_bank(model, TokenBank(tokenizer, queries, max_length), batch_size)
    kb_vectors = encode_bank(model, TokenBank(tokenizer, questions, max_length), batch_size)
    return (query_vectors @ kb_vectors.T).cpu().numpy()


def mine_hard_negatives(model, tokenizer, positive_rows, kb, max_length, batch_size, k=5):
    """Fuse BM25 and M2 ranks using reciprocal rank fusion on training queries only."""
    questions = [row["standard_question"] for row in kb]
    faq_index = {row["faq_id"]: index for index, row in enumerate(kb)}
    model.eval()
    dense = dense_scores(model, tokenizer, [row["text_a"] for row in positive_rows],
                         questions, max_length, batch_size)
    lexical = LexicalBaseline(questions)
    mined = []
    for index, row in enumerate(positive_rows):
        lexical_scores, _ = lexical.query_components(row["text_a"])
        lexical_order = np.argsort(-lexical_scores, kind="stable")
        dense_order = np.argsort(-dense[index], kind="stable")
        lexical_rank = np.argsort(lexical_order) + 1
        dense_rank = np.argsort(dense_order) + 1
        fused = 1 / (60 + lexical_rank) + 1 / (60 + dense_rank)
        source = faq_index[row["faq_id"]]
        fused[source] = -np.inf
        for rank, candidate in enumerate(np.argsort(-fused, kind="stable")[:k], 1):
            mined.append({
                "source_train_id": row["id"], "query_faq_id": row["faq_id"],
                "faq_id": kb[candidate]["faq_id"], "text_a": row["text_a"], "text_b": questions[candidate],
                "label": 0, "rank": rank, "bm25_rank": int(lexical_rank[candidate]),
                "m2_rank": int(dense_rank[candidate]), "rrf_score": float(fused[candidate]),
                "same_category": kb[source]["category"] == kb[candidate]["category"],
            })
    return mined


def mine(args, data):
    m2 = args.checkpoints_dir / NAMES["m2"]
    model, tokenizer, source = restore_checkpoint(m2, BiEncoder)
    positives = [row for row in data.faq_train if row["label"] == 1]
    rows = mine_hard_negatives(model, tokenizer, positives, data.kb, source["max_length"], args.batch_size)
    same = sum(row["same_category"] for row in rows)
    stats = {
        "backbone": source["backbone"], "methods": ["BM25Okapi/jieba", "M2 cosine", "RRF k=60"],
        "query_split": "ecom_faq/train_pairs positives", "query_count": len(positives),
        "negatives_per_query": 5, "mined_count": len(rows), "same_category_count": same,
        "same_category_fraction": same / len(rows),
        "retained_afqmc_negatives": sum(row["label"] == 0 for row in data.af_train),
        "categories": dict(Counter(next(faq["category"] for faq in data.kb if faq["faq_id"] == row["faq_id"])
                                   for row in rows)),
    }
    write_jsonl(args.outputs_dir / "hard_negatives.jsonl", rows)
    write_json(args.outputs_dir / "hard_negatives_stats.json", stats)
    print(f"HNM: {len(rows)} negatives for {len(positives)} FAQ queries; {same} in-category", flush=True)


class BiTraining:
    def __init__(self, args, tokenizer, data, mined):
        self.args = args
        self.rows = data.af_train + data.faq_train
        self.af_count = len(data.af_train)
        self.labels = np.asarray([row["label"] for row in self.rows], dtype=np.float32)
        self.bce = PairwiseCosineBCELoss()
        self.contrastive = HardNegativeInfoNCELoss()
        text = [row[field] for row in self.rows for field in ("text_a", "text_b")]
        text.extend(row["standard_question"] for row in data.kb)
        self.bank, by_text = unique_bank(tokenizer, text, args.max_length)
        self.indices = row_ids(self.rows, by_text)
        self.lengths = self.bank.lengths[self.indices].max(axis=1)
        self.faq_ids = {row["faq_id"]: by_text[row["standard_question"]] for row in data.kb}
        self.mined = mined
        if mined:
            grouped = {}
            for row in mined:
                key = row["source_train_id"]
                if key not in grouped:
                    grouped[key] = [by_text[row["text_a"]], self.faq_ids[row["query_faq_id"]]]
                grouped[key].append(self.faq_ids[row["faq_id"]])
            self.hard_rows = np.asarray(list(grouped.values()))

    def batches(self, epoch):
        rng = random.Random(SEED + epoch)
        standard = length_batches(self.lengths, self.args.batch_size, self.args.max_length, rng)
        batches = [("pairs", indices, width) for indices, width in standard]
        if self.mined:
            hard_batch = max(1, self.args.batch_size // 4)
            order = list(range(len(self.hard_rows)))
            rng.shuffle(order)
            batches.extend(("hard", np.asarray(order[i:i + hard_batch]), None)
                           for i in range(0, len(order), hard_batch))
            rng.shuffle(batches)
        return batches

    def pair_loss(self, model, indices, width):
        pair_ids = self.indices[indices]
        tokens = self.bank.batch(pair_ids.T.ravel(), width)
        left, right = model(**tokens).chunk(2)
        labels = torch.as_tensor(self.labels[indices], device=DEVICE)
        loss = self.bce(model.pair_logits(left, right), labels)
        if self.mined:
            af_rows = indices < self.af_count
            positive_rows = np.flatnonzero(af_rows & (self.labels[indices] == 1))
            candidate_rows = np.flatnonzero(af_rows)
            if len(positive_rows) and len(candidate_rows) > 1:
                candidate_ids = pair_ids[candidate_rows, 1]
                positive_ids = pair_ids[positive_rows, 1]
                mask = torch.as_tensor(positive_ids[:, None] == candidate_ids[None, :], device=DEVICE)
                info = self.contrastive(left[positive_rows], right[candidate_rows], model.logit_scale,
                                        positive_mask=mask)
                loss = loss + 0.25 * info
        return loss

    def hard_loss(self, model, indices):
        rows = self.hard_rows[indices]
        positive_ids = rows[:, 1]
        in_batch = np.unique(positive_ids)
        explicit = np.setdiff1d(rows[:, 2:].ravel(), in_batch)
        candidates = np.concatenate((in_batch, explicit))
        tokens = self.bank.batch(np.concatenate((rows[:, 0], candidates)))
        embeddings = model(**tokens)
        queries, bank = embeddings[:len(rows)], embeddings[len(rows):]
        mask = torch.as_tensor(positive_ids[:, None] == candidates[None, :], device=DEVICE)
        return self.contrastive(queries, bank[:len(in_batch)], model.logit_scale,
                                hard_negatives=bank[len(in_batch):], positive_mask=mask)

    def train_epoch(self, model, epoch, optimizer, schedule, scaler):
        total = torch.zeros((), device=DEVICE)
        count = 0
        for kind, indices, width in self.batches(epoch):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = self.pair_loss(model, indices, width) if kind == "pairs" else self.hard_loss(model, indices)
            update_step(loss, model, optimizer, schedule, scaler)
            total += loss.detach().float() * len(indices)
            count += len(indices)
        return total.item() / count


def train(args, data):
    seed_cuda()
    name = NAMES[args.stage]
    if args.stage == "m2":
        encoder, tokenizer, source = load_backbone()
        mined = []
    else:
        reference = read_json(args.checkpoints_dir / NAMES["m2"] / "wp2_model.json")
        encoder, tokenizer, source = load_backbone(reference["backbone"])
        if source["backbone_revision"] != reference["backbone_revision"]:
            raise ValueError("M3 must start from the same backbone revision as M2")
        source["fallback_failures"] = reference["fallback_failures"]
        mined = read_jsonl(args.outputs_dir / "hard_negatives.jsonl")

    options = {"projection_dim": args.projection_dim}
    model = setup_trainable_layers(BiEncoder(encoder, **options), args.trainable_layers)
    training = BiTraining(args, tokenizer, data, mined)
    val = BiEvaluation(tokenizer, data.af_val, data.faq_val, data.kb, args.max_length)
    step_count = len(training.batches(1))
    optimizer, schedule, scaler = optimizer_setup(model, args.lr, step_count * args.epochs)
    print(f"{name}: {args.epochs} epochs, {step_count} batches/epoch, {len(training.rows)} labeled pairs, "
          f"{len(mined)} mined negatives, batch={args.batch_size}, {DEVICE}", flush=True)

    def validate():
        pair, rankings, _ = val.predict(model, args.batch_size)
        return validation_values(pair, data.faq_val, rankings)

    elapsed = run_epochs(model, args, lambda epoch: training.train_epoch(model, epoch, optimizer, schedule, scaler),
                         validate, f"{args.stage}_history.csv")
    model.eval()
    result = {
        "model": name, **source, **elapsed, "max_length": args.max_length, "model_options": options,
        "training_counts": {"afqmc": len(data.af_train), "faq": len(data.faq_train), "mined": len(mined)},
        "objective": "cosine BCE" if not mined else "cosine BCE + AFQMC In-Batch InfoNCE + mined FAQ InfoNCE",
    }
    finish_save(args.checkpoints_dir / name, model, tokenizer, result)
    val_pairs, _, _ = val.predict(model, args.batch_size)
    test = BiEvaluation(tokenizer, data.af_test, data.faq_test, data.kb, args.max_length)
    pair, rankings, kb_vectors = test.predict(model, args.batch_size)

    @torch.inference_mode()
    def retrieve(query):
        batch = tokenizer(query, truncation=True, max_length=args.max_length, return_tensors="pt").to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            vector = model(**batch)
        return (vector @ kb_vectors.T).argsort(dim=1, descending=True)[:, :5].cpu().tolist()

    queries = [row["query"] for row in data.faq_test]
    result.update(afqmc=pair_report(val_pairs, pair), faq=faq_report(data.faq_test, rankings),
                  latency_ms=measure_latency_ms(retrieve, queries))
    write_json(args.outputs_dir / f"{name}.json", result)
    print(f"{name}: {elapsed['train_time_sec']:.1f}s; AFQMC F1={result['afqmc']['macro_f1']:.4f}; "
          f"FAQ R@1={result['faq']['overall']['recall_at_1']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("m2", "mine", "m3"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--projection-dim", type=int, default=0)
    add_common_args(parser, batch=128, length=64)
    args = parser.parse_args()
    data = Datasets.load(args.data_dir)
    seed_cuda()
    if args.stage == "mine":
        mine(args, data)
    else:
        args.epochs = args.epochs or (3 if args.stage == "m2" else 4)
        train(args, data)


if __name__ == "__main__":
    main()

