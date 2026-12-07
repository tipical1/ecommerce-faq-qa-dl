"""Train and evaluate the M1 character BiLSTM baseline on CUDA."""

import argparse
import csv
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from src.data.dataset_io import read_json, read_jsonl
from src.data.prepare_data import ROOT, write_json
from src.eval.metrics import binary_metrics, faq_metrics, macro_f1, measure_latency_ms, retrieval_metrics, search_f1_threshold
from src.models.siamese_bilstm import CharacterVocabulary, SiameseBiLSTM


SEED = 42
MAX_LEN = 48
MODEL_NAME = "m1_siamese_bilstm"
HISTORY_FIELDS = ("epoch", "train_loss", "val_loss", "val_f1", "val_recall_at_1", "selection_score", "lr", "epoch_time_sec")


def encode_texts(vocab, texts, device):
    return torch.tensor([vocab.encode(text) for text in texts], dtype=torch.long, device=device)


def encode_pairs(vocab, rows, device):
    left = encode_texts(vocab, (row["text_a"] for row in rows), device)
    right = encode_texts(vocab, (row["text_b"] for row in rows), device)
    labels = torch.tensor([row["label"] for row in rows], dtype=torch.float32, device=device)
    return left, right, labels


def train_epoch(model, data, optimizer, scaler, batch_size):
    model.train()
    left, right, labels = data
    total_loss = torch.zeros((), device=labels.device)
    order = torch.randperm(len(labels), device=labels.device)
    for indices in order.split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(left[indices], right[indices])
            loss = F.binary_cross_entropy_with_logits(logits, labels[indices])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.detach() * len(indices)
    return float(total_loss.item() / len(labels))


@torch.inference_mode()
def pair_predictions(model, data, batch_size):
    model.eval()
    left, right, labels = data
    logits = []
    with torch.amp.autocast("cuda", dtype=torch.float16):
        for offset in range(0, len(labels), batch_size):
            batch = slice(offset, offset + batch_size)
            logits.append(model(left[batch], right[batch]).float())
    logits = torch.cat(logits)
    loss = F.binary_cross_entropy_with_logits(logits, labels).item()
    return labels.cpu().numpy().astype(int), logits.sigmoid().cpu().numpy(), float(loss)


@torch.inference_mode()
def sentence_vectors(model, ids, batch_size):
    model.eval()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        return torch.cat([model.encode_sentences(batch, normalize=True) for batch in ids.split(batch_size)])


@torch.inference_mode()
def rank_faqs(query_vectors, kb_vectors, faq_ids):
    # Stable sorting makes tied scores follow the knowledge-base order.
    scores = query_vectors @ kb_vectors.T
    indices = scores.argsort(dim=1, descending=True, stable=True)[:, :5].cpu().tolist()
    return [[faq_ids[index] for index in row] for row in indices]


def save_checkpoint(path, model, optimizer, epoch, selection_score):
    temporary = path.with_suffix(".pt.tmp")
    torch.save({
        "model_state_dict": model.state_dict(), "model_config": {"vocab_size": model.embedding.num_embeddings},
        "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch, "selection_score": selection_score,
        "device": str(next(model.parameters()).device), "seed": SEED, "max_len": MAX_LEN,
    }, temporary)
    os.replace(temporary, path)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("M1 requires a CUDA GPU")
    if not 1 <= args.min_epochs <= args.epochs or args.patience < 1 or args.ecom_repeat < 1 or args.batch_size < 1:
        raise ValueError("invalid epoch, patience, batch-size or repetition configuration")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda:0")
    print(f"M1: {device}, {torch.cuda.get_device_name(device)}, torch {torch.__version__}, seed {SEED}", flush=True)

    afqmc = args.data_dir / "afqmc"
    ecom = args.data_dir / "ecom_faq"
    af_train = read_jsonl(afqmc / "train.jsonl")
    af_val = read_jsonl(afqmc / "val.jsonl")
    domain_train = read_jsonl(ecom / "train_pairs.jsonl")
    kb = read_json(ecom / "kb.json")
    faq_ids = [row["faq_id"] for row in kb]
    questions = [row["standard_question"] for row in kb]
    val_rows = [row for row in read_jsonl(ecom / "val_queries.jsonl") if not row["is_ood"]]
    vocab = CharacterVocabulary.build(
        [row[field] for row in af_train + domain_train for field in ("text_a", "text_b")] + questions,
        MAX_LEN,
    )
    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.outputs_dir / "m1_vocab.json", vocab.to_dict())
    joint_train = af_train + domain_train * args.ecom_repeat
    train_data = encode_pairs(vocab, joint_train, device)
    val_data = encode_pairs(vocab, af_val, device)
    kb_tokens = encode_texts(vocab, questions, device)
    val_tokens = encode_texts(vocab, (row["query"] for row in val_rows), device)

    model = SiameseBiLSTM(len(vocab.token_to_id)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr / 20)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    num_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    best_score, best_epoch = -1.0, 0
    print(f"Training {len(joint_train)} pairs/epoch, batch={args.batch_size}, "
          f"AFQMC={len(af_train)}, FAQ={len(domain_train)} x{args.ecom_repeat}, FP16 AMP", flush=True)
    started = perf_counter()
    with (args.outputs_dir / "m1_history.csv").open("w", encoding="utf-8", newline="") as history:
        writer = csv.DictWriter(history, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            epoch_start = perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            train_loss = train_epoch(model, train_data, optimizer, scaler, args.batch_size)
            val_true, val_scores, val_loss = pair_predictions(model, val_data, args.batch_size)
            val_f1 = macro_f1(val_true, val_scores >= 0.5)
            kb_vectors = sentence_vectors(model, kb_tokens, args.batch_size)
            val_vectors = sentence_vectors(model, val_tokens, args.batch_size)
            ranks = rank_faqs(val_vectors, kb_vectors, faq_ids)
            val_recall = retrieval_metrics(ranks, [row["faq_id"] for row in val_rows])["recall_at_1"]
            selection = (val_f1 + val_recall) / 2
            if selection > best_score:
                best_score, best_epoch = selection, epoch
                save_checkpoint(args.checkpoint, model, optimizer, epoch, selection)
            scheduler.step()
            elapsed = perf_counter() - epoch_start
            writer.writerow(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                                 val_f1=val_f1, val_recall_at_1=val_recall,
                                 selection_score=selection, lr=lr, epoch_time_sec=elapsed))
            history.flush()
            print(f"epoch {epoch:02d}: loss={train_loss:.5f} val_loss={val_loss:.5f} "
                  f"val_f1={val_f1:.4f} val_R@1={val_recall:.4f} [{elapsed:.1f}s]", flush=True)
            if epoch >= args.min_epochs and epoch - best_epoch >= args.patience:
                print(f"Early stopping at epoch {epoch}; best epoch {best_epoch}", flush=True)
                break
    train_seconds = perf_counter() - started

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    val_true, val_scores, _ = pair_predictions(model, val_data, args.batch_size)
    threshold, tuned_val_f1 = search_f1_threshold(val_true, val_scores)
    af_test = read_jsonl(afqmc / "test.jsonl")
    test_true, test_scores, test_loss = pair_predictions(model, encode_pairs(vocab, af_test, device), args.batch_size)
    test_rows = [row for row in read_jsonl(ecom / "test_queries.jsonl") if not row["is_ood"]]
    test_tokens = encode_texts(vocab, (row["query"] for row in test_rows), device)
    kb_vectors = sentence_vectors(model, kb_tokens, args.batch_size)
    rankings = rank_faqs(sentence_vectors(model, test_tokens, args.batch_size), kb_vectors, faq_ids)

    def retrieve_one(query):
        tokens = encode_texts(vocab, [query], device)
        return rank_faqs(sentence_vectors(model, tokens, 1), kb_vectors, faq_ids)[0]

    latency = measure_latency_ms(retrieve_one, [row["query"] for row in test_rows])
    results = {
        "model": MODEL_NAME, "seed": SEED, "device": str(device), "gpu_name": torch.cuda.get_device_name(device),
        "cuda_version": torch.version.cuda, "torch_version": str(torch.__version__),
        "num_params": num_params, "train_time_sec": train_seconds, "epochs": epoch, "best_epoch": best_epoch,
        "batch_size": args.batch_size, "max_len": MAX_LEN, "init_lr": args.lr, "amp_dtype": "float16",
        "training_counts": {"afqmc": len(af_train), "faq": len(domain_train), "faq_repeat": args.ecom_repeat,
                            "pairs_per_epoch": len(joint_train)},
        "selection": "mean(AFQMC val macro-F1 at 0.5, FAQ val recall@1)",
        "afqmc": {"count": len(af_test), "threshold": threshold, "val_macro_f1": tuned_val_f1,
                  "loss": test_loss, **binary_metrics(test_true, test_scores, threshold)},
        "faq": faq_metrics(test_rows, rankings),
        "latency_ms": latency,
        "latency_protocol": {"device": str(device), "warmup_queries": 10, "timed_queries": len(test_rows),
                             "batch_size": 1, "precomputed_kb": True},
    }
    write_json(args.outputs_dir / f"{MODEL_NAME}.json", results)
    print(f"M1 finished: best epoch {best_epoch}, train {train_seconds:.1f}s, "
          f"AFQMC macro-F1={results['afqmc']['macro_f1']:.4f}, "
          f"FAQ R@1={results['faq']['overall']['recall_at_1']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / f"{MODEL_NAME}.pt")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--min-epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ecom-repeat", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.001)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

