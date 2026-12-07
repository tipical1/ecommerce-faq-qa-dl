"""Fit M0 from the training corpus and knowledge base, then evaluate WP1."""

import argparse
from pathlib import Path

import numpy as np

from src.data.dataset_io import read_json, read_jsonl
from src.data.prepare_data import ROOT, write_json
from src.eval.metrics import binary_metrics, faq_metrics, measure_latency_ms, retrieval_metrics, search_f1_threshold
from src.models.lexical_baseline import LexicalBaseline


def select_alpha(model, rows, faq_ids):
    prepared = [model.query_components(row["query"]) for row in rows]
    truth = [row["faq_id"] for row in rows]
    candidates = []
    for alpha in np.linspace(0, 1, 21):
        ranks = [[faq_ids[i] for i in model.rank(*components, alpha)] for components in prepared]
        scores = retrieval_metrics(ranks, truth)
        candidates.append({"alpha": float(alpha), **scores})
    winner = max(candidates, key=lambda row: (row["recall_at_1"], row["mrr_at_5"], -abs(row["alpha"] - .5)))
    return winner["alpha"], candidates


def afqmc_predictions(model, rows, alpha):
    scores = model.pair_scores([row["text_a"] for row in rows], [row["text_b"] for row in rows], alpha)
    return [row["label"] for row in rows], scores


def run(args):
    ecom = args.data_dir / "ecom_faq"
    afqmc = args.data_dir / "afqmc"
    kb = read_json(ecom / "kb.json")
    faq_ids = [row["faq_id"] for row in kb]
    questions = {row["faq_id"]: row["standard_question"] for row in kb}
    faq_model = LexicalBaseline(questions.values())
    val_rows = [row for row in read_jsonl(ecom / "val_queries.jsonl") if not row["is_ood"]]
    alpha, alpha_grid = select_alpha(faq_model, val_rows, faq_ids)
    test_rows = [row for row in read_jsonl(ecom / "test_queries.jsonl") if not row["is_ood"]]

    def retrieve(query):
        return [faq_ids[i] for i in faq_model.retrieve(query, alpha)]

    rankings = [retrieve(row["query"]) for row in test_rows]
    faq_scores = faq_metrics(test_rows, rankings)
    mismatches = []
    for subset in ("standard", "colloquial", "typo"):
        examples = []
        for row, ranked in zip(test_rows, rankings, strict=True):
            target = row["faq_id"]
            if row["subset"] == subset and ranked[0] != target:
                examples.append({
                    "id": row["id"], "query": row["query"], "subset": subset, "target_faq_id": target,
                    "target_question": questions[target], "target_rank_at_5": ranked.index(target) + 1 if target in ranked else None,
                    "top5": [{"faq_id": faq_id, "question": questions[faq_id]} for faq_id in ranked],
                })
        # Include misses outside the whole top five before recoverable top-one misses.
        mismatches.extend(sorted(examples, key=lambda case: case["target_rank_at_5"] is not None)[:3])
    latency = measure_latency_ms(retrieve, [row["query"] for row in test_rows])

    train = read_jsonl(afqmc / "train.jsonl")
    training_sentences = dict.fromkeys(row[field] for row in train for field in ("text_a", "text_b"))
    pair_model = LexicalBaseline(training_sentences)
    val_labels, val_scores = afqmc_predictions(pair_model, read_jsonl(afqmc / "val.jsonl"), alpha)
    threshold, val_f1 = search_f1_threshold(val_labels, val_scores)
    test = read_jsonl(afqmc / "test.jsonl")
    labels, predictions = afqmc_predictions(pair_model, test, alpha)
    result = {
        "model": "m0_bm25_tfidf", "device": "cpu", "alpha": alpha, "faq_validation_grid": alpha_grid,
        "afqmc": {"count": len(test), "threshold": threshold, "val_macro_f1": val_f1,
                  "fit_unique_training_sentences": len(training_sentences),
                  **binary_metrics(labels, predictions, threshold)},
        "faq": faq_scores,
        "latency_ms": latency,
        "latency_protocol": {"device": "cpu", "warmup_queries": 10, "timed_queries": len(test_rows),
                             "batch_size": 1, "precomputed_kb": True},
        "faq_mismatch_cases": mismatches,
    }
    write_json(args.output, result)
    print(f"M0 alpha={alpha:.2f}, threshold={threshold:.3f}, "
          f"AFQMC macro-F1={result['afqmc']['macro_f1']:.4f}, FAQ R@1={faq_scores['overall']['recall_at_1']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "m0_bm25_tfidf.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

