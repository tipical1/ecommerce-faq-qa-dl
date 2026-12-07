"""Fit validation-only temperature scaling, fusion and rejection thresholds."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch

from src.data.dataset_io import read_jsonl
from src.data.prepare_data import ROOT, write_json
from src.eval.metrics import retrieval_metrics
from src.pipeline.inference_backends import CPU_THREADS
from src.pipeline.qa_engine import BRUTE_FORCE, CASCADE_MODES, MODES, EcommerceQAEngine, ranked_scores


def reliability(scores, correct, bins=10):
    scores, correct = np.asarray(scores, dtype=float), np.asarray(correct, dtype=bool)
    indices = np.minimum((np.clip(scores, 0, 1) * bins).astype(int), bins - 1)
    result = []
    ece = 0.0
    for index in range(bins):
        mask = indices == index
        count = int(mask.sum())
        confidence = float(scores[mask].mean()) if count else None
        accuracy = float(correct[mask].mean()) if count else None
        if count:
            ece += count / len(scores) * abs(confidence - accuracy)
        result.append({"lower": index / bins, "upper": (index + 1) / bins, "count": count,
                       "mean_confidence": confidence, "accuracy": accuracy})
    return {"ece": float(ece), "bins": result, "count": len(scores)}


def fit_temperature(observations, rows, faq_ids):
    top_logits, correct = [], []
    for obs, row in zip(observations, rows, strict=True):
        rank = int(np.argmax(obs.cross_logits))
        top_logits.append(float(obs.cross_logits[rank]))
        correct.append(not row["is_ood"] and faq_ids[obs.recall_order[rank]] == row["faq_id"])
    logits, target = np.asarray(top_logits, dtype=np.float64), np.asarray(correct, dtype=np.float64)

    def nll(log_temperature):
        scaled = logits / np.exp(log_temperature)
        return float(np.mean(np.logaddexp(0, scaled) - target * scaled))

    optimized = minimize_scalar(nll, method="bounded", bounds=(np.log(.05), np.log(30)))
    if not optimized.success:
        raise RuntimeError("validation temperature optimization failed")
    temperature = float(np.exp(optimized.x))
    return temperature, {
        "target": "top cross-encoder candidate is the correct FAQ; OOD queries are incorrect",
        "before_nll": nll(0), "after_nll": nll(optimized.x),
        "before": reliability(expit(logits), target), "after": reliability(expit(logits / temperature), target),
    }


def ranking_samples(observations, rows, faq_ids, temperature=1, weight=1):
    rankings, confidence, correct = [], [], []
    for obs, row in zip(observations, rows, strict=True):
        order, scores = ranked_scores(obs, temperature, weight)
        rank = [faq_ids[index] for index in order[:5]]
        rankings.append(rank)
        confidence.append(float(scores[0]))
        correct.append(not row["is_ood"] and rank[0] == row["faq_id"])
    return rankings, np.asarray(confidence), np.asarray(correct)


def fit_fusion(observations, rows, faq_ids, temperature):
    id_mask = [not row["is_ood"] for row in rows]
    truth = [row["faq_id"] for row in rows if not row["is_ood"]]
    grid = []
    for weight in np.linspace(.05, .95, 19):
        rankings, _, _ = ranking_samples(observations, rows, faq_ids, temperature, weight)
        values = retrieval_metrics([rank for rank, in_domain in zip(rankings, id_mask) if in_domain], truth)
        grid.append({"weight": float(weight), **values})
    best = max(grid, key=lambda row: (row["recall_at_1"], row["mrr_at_5"], -abs(row["weight"] - .5)))
    return best["weight"], grid


def ood_metrics(confidence, is_ood, rejected):
    confidence, is_ood, rejected = np.asarray(confidence), np.asarray(is_ood), np.asarray(rejected)
    return {
        "auroc": float(roc_auc_score(is_ood, 1 - confidence)),
        "tnr": float(np.mean(rejected[is_ood])), "fpr": float(np.mean(rejected[~is_ood])),
        "ood_count": int(is_ood.sum()), "id_count": int((~is_ood).sum()),
    }


def fit_policy(confidence, correct, is_ood):
    valid = sorted(set((0.0, 1.0, *confidence.tolist())))
    ood = np.asarray(is_ood, dtype=bool)
    correct = np.asarray(correct, dtype=bool)

    def youden(threshold):
        accept = confidence >= threshold
        id_tpr = float(accept[~ood].mean())
        return (id_tpr - float(accept[ood].mean()), id_tpr)

    reject = max(valid, key=youden)

    def precision_recall(threshold):
        answer = confidence >= threshold
        tp = np.count_nonzero(answer & correct)
        total = answer.sum() + correct.sum()
        f1 = 2 * tp / total if total else 0.0
        precision = tp / answer.sum() if answer.any() else 0.0
        return float(f1), float(precision)

    higher = [threshold for threshold in valid if threshold > reject]
    if not higher:
        raise ValueError("validation scores leave no threshold above the rejection operating point")
    clarify = max(higher, key=precision_recall)
    return {"t_reject": float(reject), "t_clarify": float(clarify),
            "validation_youden_j": youden(reject)[0], "validation_answer_f1": precision_recall(clarify)[0],
            "validation_ood": ood_metrics(confidence, ood, confidence < reject)}


def calibrate(args):
    rows = read_jsonl(args.data_dir / "ecom_faq/val_queries.jsonl")
    engine = EcommerceQAEngine(data_dir=args.data_dir, checkpoints_dir=args.checkpoints_dir,
                               exports_dir=args.exports_dir, outputs_dir=args.outputs_dir,
                               device="cuda:0", calibration={})
    ood = np.asarray([row["is_ood"] for row in rows])
    main = CASCADE_MODES[0]
    observations = [engine.observe(row["query"], main, args.top_k) for row in rows]
    temperature, temperature_fit = fit_temperature(observations, rows, engine.faq_ids)
    weight, grid = fit_fusion(observations, rows, engine.faq_ids, temperature)
    _, before, correct_before = ranking_samples(observations, rows, engine.faq_ids, 1, weight)
    _, after, correct_after = ranking_samples(observations, rows, engine.faq_ids, temperature, weight)
    policy = fit_policy(after, correct_after, ood)
    policies = {main: policy, CASCADE_MODES[1]: policy}
    for mode in (*MODES[:4], BRUTE_FORCE):
        raw = [engine.observe(row["query"], mode, args.top_k) for row in rows]
        _, scores, correct = ranking_samples(raw, rows, engine.faq_ids)
        policies[mode] = fit_policy(scores, correct, ood)
        print(f"Validation policy {mode}: t_reject={policies[mode]['t_reject']:.4f}", flush=True)
    result = {
        "selection_split": "data/ecom_faq/val_queries.jsonl", "fit_ids": [row["id"] for row in rows],
        "validation_counts": {"total": len(rows), "id": int((~ood).sum()), "ood": int(ood.sum())},
        "top_k": args.top_k, "temperature": temperature, "fusion_weight": weight,
        "temperature_fit": temperature_fit,
        "fusion_validation_grid": grid,
        "threshold_selection": {"reject": "maximize validation ID-vs-OOD Youden J",
                                "clarify": "maximize validation correct-answer F1 above rejection threshold"},
        "t_reject": policy["t_reject"], "t_clarify": policy["t_clarify"], "policies": policies,
        "validation_confidence": {"before": reliability(before, correct_before),
                                  "after": reliability(after, correct_after),
                                  "ood_after": policy["validation_ood"]},
    }
    write_json(args.outputs_dir / "calibration_ood.json", result)
    print(f"Validation calibration T={temperature:.4f}, lambda={weight:.2f}, "
          f"reject={policy['t_reject']:.4f}, clarify={policy['t_clarify']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--checkpoints-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--exports-dir", type=Path, default=ROOT / "exports")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(CPU_THREADS)
    calibrate(args)


if __name__ == "__main__":
    main()

