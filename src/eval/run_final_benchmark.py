"""Run the frozen WP3 test benchmark and extract auditable example predictions."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.data.dataset_io import read_json, read_jsonl
from src.data.prepare_data import ROOT, write_json
from src.eval.calibrate_ood import ood_metrics, ranking_samples, reliability
from src.eval.metrics import faq_metrics, measure_latency_ms
from src.pipeline.inference_backends import CPU_THREADS
from src.pipeline.qa_engine import BRUTE_FORCE, CASCADE_MODES, MODES, EcommerceQAEngine


ORDER = (*MODES[:4], BRUTE_FORCE, *CASCADE_MODES)
LABELS = dict(zip(ORDER, ("M0", "M1", "M2", "M3", "M4b-full", "M5-PyTorch", "M5-ONNX")))


def run_mode(engine, rows, mode, *, top_k=None):
    engine.warm(mode)
    observations, responses = {}, {}

    def capture(query):
        start = perf_counter()
        obs = engine.observe(query, mode, top_k)
        answer = engine.present(obs, start=start)
        observations[query], responses[query] = obs, answer
        return answer

    latency = measure_latency_ms(capture, (row["query"] for row in rows), warmup=10)
    return ([observations[row["query"]] for row in rows], [responses[row["query"]] for row in rows], latency)


def mode_metrics(engine, mode, rows, run):
    observations, results, latency = run
    cal = engine.calibration
    tau = cal["temperature"] if mode in CASCADE_MODES else 1
    weight = cal["fusion_weight"] if mode in CASCADE_MODES else 1
    rankings, confidence, correct = ranking_samples(observations, rows, engine.faq_ids, tau, weight)
    _, raw_confidence, raw_correct = ranking_samples(observations, rows, engine.faq_ids, 1, weight)
    id_mask = np.asarray([not row["is_ood"] for row in rows])
    rejected = np.asarray([record["decision"] == "reject_ood" for record in results])
    answered = np.asarray([record["decision"] == "answer" for record in results])
    accepted = ~rejected & id_mask
    ranking = faq_metrics([row for row, keep in zip(rows, id_mask) if keep],
                          [ranked for ranked, keep in zip(rankings, id_mask) if keep])
    baseline_ece = reliability(raw_confidence, raw_correct)
    calibrated_ece = reliability(confidence, correct)
    ood = ood_metrics(confidence, ~id_mask, rejected)
    return {
        "mode": mode, "label": LABELS[mode], "num_params": engine.parameter_count(mode),
        "device": "cpu" if mode in (MODES[0], CASCADE_MODES[1]) else str(engine.device),
        "ranking": ranking,
        "ood": {**ood, "ece_before": baseline_ece["ece"], "ece_after": calibrated_ece["ece"]},
        "reliability": {"before": baseline_ece, "after": calibrated_ece},
        "confidence_distribution": {"id": confidence[id_mask].tolist(), "ood": confidence[~id_mask].tolist()},
        "decisions": dict(Counter(record["decision"] for record in results)),
        "decision_quality": {"id_correct_accepted_rate": float(np.mean((accepted & correct)[id_mask])),
                             "answer_precision": float(correct[answered].mean()) if answered.any() else None,
                             "correct_among_accepted_id": float(correct[accepted].mean()) if accepted.any() else None},
        "latency_ms": latency,
    }


def confusion_matrix(rows, results, engine):
    categories = list(dict.fromkeys(row["category"] for row in engine.kb))
    offsets = {value: key for key, value in enumerate(categories)}
    actual = np.zeros((len(categories), len(categories)), dtype=int)
    ranking = np.zeros_like(actual)
    abstain = np.zeros(len(categories), dtype=int)
    for row, prediction in zip(rows, results, strict=True):
        if row["is_ood"]:
            continue
        true_index = offsets[engine.by_id[row["faq_id"]]["category"]]
        rank_index = offsets[prediction["rerank_top5"][0]["category"]]
        ranking[true_index, rank_index] += 1
        if prediction["category"] is None:
            abstain[true_index] += 1
        else:
            actual[true_index, offsets[prediction["category"]]] += 1
    per_category = {}
    for index, name in enumerate(categories):
        tp = int(actual[index, index])
        predicted = int(actual[:, index].sum())
        support = int(actual[index, :].sum() + abstain[index])
        precision, recall = tp / max(1, predicted), tp / max(1, support)
        per_category[name] = {"precision": precision, "recall": recall,
                              "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                              "support": support, "rejected": int(abstain[index])}
    return {"labels": categories, "matrix": actual.tolist(), "rejected_by_true_category": abstain.tolist(),
            "ranking_matrix_before_rejection": ranking.tolist(), "per_category": per_category}


def extract_cases(rows, all_runs, engine):
    correction, noise, refusals, failures = [], [], [], []
    cascade = CASCADE_MODES[0]
    for index, row in enumerate(rows):
        expected = row["faq_id"]
        m0, m1, m3, m5 = [all_runs[mode][1][index] for mode in (MODES[0], MODES[1], MODES[3], cascade)]
        observed = all_runs[cascade][0][index]
        m4_order = observed.recall_order[np.argsort(-observed.cross_logits, kind="stable")]
        m4_rank = [engine.faq_ids[position] for position in m4_order]
        bm_rank = [item["faq_id"] for item in m0["rerank_top5"]]
        m1_rank = [item["faq_id"] for item in m1["rerank_top5"]]
        m3_rank = [item["faq_id"] for item in m3["recall_top5"]]
        m5_rank = [item["faq_id"] for item in m5["rerank_top5"]]
        case = {"id": row["id"], "query": row["query"], "subset": row["subset"], "expected_faq_id": expected,
                "expected_question": engine.by_id[expected]["standard_question"] if expected else None,
                "m0_top1": bm_rank[0], "m1_top1": m1_rank[0], "m3_top5": m3_rank,
                "m4b_top5_within_m3_candidates": m4_rank, "m5_top5": m5_rank,
                "m5_matched_faq_id": m5["matched_faq_id"], "m5_matched_question": m5["matched_question"],
                "m5_decision": m5["decision"], "m5_confidence": m5["confidence"], "m5_answer": m5["answer"]}
        if row["is_ood"]:
            if m5["decision"] == "reject_ood":
                refusals.append(case)
            continue
        if expected not in (bm_rank[0], m1_rank[0]) and expected in m3_rank[1:] and m4_rank[0] == expected:
            correction.append(case)
        if row["subset"] in {"typo", "colloquial"} and m5["matched_faq_id"] == expected:
            noise.append(case)
        if m5["matched_faq_id"] != expected:
            reason = ("candidate_missed" if expected not in m3_rank else
                      "misranked" if m5_rank[0] != expected else "in_domain_rejection")
            failures.append({**case, "failure_type": reason})
    # Prefer corrections visible in the complete M5 output, then keep stable test order.
    correction.sort(key=lambda record: record["m5_matched_faq_id"] != record["expected_faq_id"])
    failures.sort(key=lambda record: record["failure_type"] == "in_domain_rejection")
    noise_examples = [case for subset in ("typo", "colloquial")
                      for case in [record for record in noise if record["subset"] == subset][:2]]
    return {
        "source": "data/ecom_faq/test_queries.jsonl",
        "rerank_corrections": correction[:5], "noise_hits": noise_examples,
        "ood_rejections": refusals[:5], "m5_failures": failures[:5],
        "eligible_counts": {"rerank_corrections": len(correction), "noise_hits": len(noise),
                            "ood_rejections": len(refusals), "m5_failures": len(failures)},
    }


def write_csv(path, measurements):
    flattened = []
    for model in measurements:
        overall = model["ranking"]["overall"]
        line = {key: model[key] for key in ("mode", "label", "device", "num_params")}
        line.update(overall)
        line.update(model["latency_ms"])
        line.update({f"ood_{key}": value for key, value in model["ood"].items()})
        for subset in ("standard", "colloquial", "typo"):
            for metric in ("recall_at_1", "mrr_at_5"):
                line[f"{subset}_{metric}"] = model["ranking"][subset][metric]
        flattened.append(line)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)


def benchmark(args):
    rows = read_jsonl(args.data_dir / "ecom_faq/test_queries.jsonl")
    calibration = read_json(args.outputs_dir / "calibration_ood.json")
    if {row["id"] for row in rows} & set(calibration["fit_ids"]):
        raise ValueError("benchmark overlaps the calibration split")
    engine = EcommerceQAEngine(data_dir=args.data_dir, checkpoints_dir=args.checkpoints_dir,
                               exports_dir=args.exports_dir, outputs_dir=args.outputs_dir,
                               device="cuda:0", calibration=calibration, cpu_threads=args.cpu_threads)
    measurements, runs = [], {}
    for mode in ORDER:
        run = run_mode(engine, rows, mode)
        runs[mode] = run
        metrics = mode_metrics(engine, mode, rows, run)
        measurements.append(metrics)
        print(f"{LABELS[mode]}: FAQ R@1={metrics['ranking']['overall']['recall_at_1']:.4f}, "
              f"OOD AUROC={metrics['ood']['auroc']:.4f}, P95={metrics['latency_ms']['p95_ms']:.2f}ms", flush=True)
    cascade = CASCADE_MODES[0]
    ablation = {}
    for top_k in (3, 5, 10):
        run = runs[cascade] if top_k == calibration["top_k"] else run_mode(engine, rows, cascade, top_k=top_k)
        recall = mode_metrics(engine, cascade, rows, run)["ranking"]["overall"]["recall_at_1"]
        ablation[str(top_k)] = {"recall_at_1": recall, "latency_ms": run[2]}
        print(f"Top-{top_k}: FAQ R@1={recall:.4f}, P95={run[2]['p95_ms']:.2f}ms", flush=True)
    cases = extract_cases(rows, runs, engine)
    result = {
        "source": "data/ecom_faq/test_queries.jsonl", "test_count": len(rows),
        "counts_by_subset": dict(Counter(row["subset"] for row in rows)),
        "protocol": {"ranking": "in-domain, before rejection", "latency_queries": len(rows),
                     "warmup": 10, "batch_size": 1, "cpu_threads": args.cpu_threads,
                     "gpu_name": torch.cuda.get_device_name(), "top_k": calibration["top_k"]},
        "models": measurements, "top_k_ablation": ablation,
        "category_confusion": confusion_matrix(rows, runs[cascade][1], engine),
    }
    write_json(args.outputs_dir / "final_benchmark.json", result)
    write_csv(args.outputs_dir / "final_comparison.csv", measurements)
    write_json(args.outputs_dir / "case_studies.json", cases)
    print(f"Extracted held-out cases: {cases['eligible_counts']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--checkpoints-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--exports-dir", type=Path, default=ROOT / "exports")
    parser.add_argument("--cpu-threads", type=int, default=CPU_THREADS)
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    benchmark(args)


if __name__ == "__main__":
    main()

