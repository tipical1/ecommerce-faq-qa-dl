"""Validate WP3 artifacts, held-out evidence, and live predictions from six modes."""

from collections import Counter
import csv
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RANKING = ("recall_at_1", "recall_at_3", "recall_at_5", "mrr_at_5", "ndcg_at_5")
SUBSETS = ("standard", "colloquial", "typo")
LATENCY = ("mean_ms", "p50_ms", "p95_ms", "qps")
RESPONSE_KEYS = (
    "query", "mode", "decision", "confidence", "matched_faq_id", "matched_question", "category",
    "answer", "recall_top5", "rerank_top5", "suggestions", "latency_ms",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def artifact(path):
    require(path.is_file() and path.stat().st_size > 0, f"missing or empty artifact: {path}")
    return path


def finite(value):
    if isinstance(value, dict):
        return all(finite(value) for value in value.values())
    if isinstance(value, list):
        return all(finite(value) for value in value)
    return not isinstance(value, float) or math.isfinite(value)


def probabilities(metrics, keys):
    require(all(type(metrics[key]) in (int, float) and 0 <= metrics[key] <= 1 for key in keys),
            f"invalid probability metric in {keys}")


def verify_latency(metric):
    require(all(math.isfinite(metric[key]) and metric[key] > 0 for key in LATENCY)
            and metric["p50_ms"] <= metric["p95_ms"], "invalid measured latency")


def verify_reliability(reliability, size):
    require(reliability["count"] == size and len(reliability["bins"]) == 10
            and sum(row["count"] for row in reliability["bins"]) == size, "invalid reliability bin counts")
    expected = sum(row["count"] / size * abs(row["accuracy"] - row["mean_confidence"])
                   for row in reliability["bins"] if row["count"])
    require(math.isclose(expected, reliability["ece"], abs_tol=1e-10), "ECE disagrees with its ten bins")


def verify_calibration(calibration, validation, rows, modes):
    require(calibration["selection_split"] == "data/ecom_faq/val_queries.jsonl"
            and set(calibration["fit_ids"]) == {row["id"] for row in validation}
            and not set(calibration["fit_ids"]) & {row["id"] for row in rows},
            "calibration used invalid IDs or overlaps held-out queries")
    require(calibration["temperature"] > 0 and 0 < calibration["fusion_weight"] < 1,
            "invalid temperature or degenerate fusion")
    require(calibration["top_k"] in {3, 5, 10}, "invalid cascade K")
    for mode in modes:
        policy = calibration["policies"][mode]
        require(0 <= policy["t_reject"] < policy["t_clarify"] <= 1, f"{mode}: invalid thresholds")
    require(calibration["temperature_fit"]["after_nll"] <= calibration["temperature_fit"]["before_nll"],
            "validation temperature did not reduce NLL")
    for group in (calibration["temperature_fit"], calibration["validation_confidence"]):
        for name in ("before", "after"):
            verify_reliability(group[name], len(validation))
    print(f"[PASS] Validation-only calibration on {len(validation)} queries; "
          f"T={calibration['temperature']:.4f}, lambda={calibration['fusion_weight']:.2f}, "
          f"thresholds={calibration['t_reject']:.4f}/{calibration['t_clarify']:.4f}")


def verify_onnx(report):
    import onnx

    from src.pipeline.inference_backends import M3, M4B, ONNX_FILES

    for name in (M3, M4B):
        result = report["parity"][name]
        path = artifact(ROOT / "exports" / ONNX_FILES[name])
        require(path.name == result["file"] and path.stat().st_size == result["bytes"], "ONNX artifact mismatch")
        onnx.checker.check_model(str(path))
        require(len(result["cases"]) >= 4 and result["max_abs_diff"] < 1e-4
                and result["max_abs_diff"] == max(row["max_abs_diff"] for row in result["cases"]),
                f"ONNX parity failed for {path.name}")
        print(f"[PASS] {path.name} max_abs_diff={result['max_abs_diff']:.9g}")
    expected = {"brute_force_cpu_fp32", "brute_force_gpu_fp16", "m5_pytorch_cpu_fp32",
                "m5_pytorch_gpu_fp16", "m5_onnx_cpu_fp32"}
    require(set(report["latency"]) == expected and report["protocol"]["queries"] > 0,
            "missing CPU/GPU latency comparisons")
    for metric in report["latency"].values():
        verify_latency(metric)
    for percentile in ("p50_ms", "p95_ms"):
        ratio = report["latency"]["m5_pytorch_cpu_fp32"][percentile] / report["latency"]["m5_onnx_cpu_fp32"][percentile]
        require(math.isclose(ratio, report["speedup"]["onnx_vs_torch_cpu"][percentile]), "ONNX speedup mismatch")


def verify_benchmark(result, csv_rows, test, modes):
    counts = dict(Counter(row["subset"] for row in test))
    require(result["test_count"] == len(test) and result["counts_by_subset"] == counts
            and result["protocol"]["latency_queries"] == len(test), "test coverage or latency sample count mismatch")
    expected_id = len(test) - counts["ood"]
    require([row["mode"] for row in result["models"]] == list(modes)
            and [row["mode"] for row in csv_rows] == list(modes), "seven leaderboard modes are required")
    for row, csv_row in zip(result["models"], csv_rows, strict=True):
        for name, count in (("overall", expected_id), *((subset, counts[subset]) for subset in SUBSETS)):
            values = row["ranking"][name]
            require(values["count"] == count, f"{row['mode']} {name}: incorrect ranking sample count")
            probabilities(values, RANKING)
        probabilities(row["ood"], ("auroc", "tnr", "fpr", "ece_before", "ece_after"))
        require(row["num_params"] >= 0 and row["ood"]["ood_count"] == counts["ood"]
                and row["ood"]["id_count"] == expected_id and sum(row["decisions"].values()) == len(test),
                f"{row['mode']}: incomplete OOD or decision coverage")
        verify_latency(row["latency_ms"])
        for key in RANKING:
            require(float(csv_row[key]) == row["ranking"]["overall"][key], "leaderboard CSV mismatch")
        for name in ("before", "after"):
            verify_reliability(row["reliability"][name], len(test))
    ablation = result["top_k_ablation"]
    require(set(ablation) == {"3", "5", "10"}, "missing Top-K ablation levels")
    for data in ablation.values():
        probabilities(data, ("recall_at_1",))
        verify_latency(data["latency_ms"])
    confusion = result["category_confusion"]
    require(len(confusion["labels"]) == len(confusion["matrix"]) == len(confusion["rejected_by_true_category"]) == 8
            and all(len(row) == 8 for row in confusion["matrix"])
            and sum(map(sum, confusion["matrix"])) + sum(confusion["rejected_by_true_category"]) == expected_id
            and sum(map(sum, confusion["ranking_matrix_before_rejection"])) == expected_id
            and set(confusion["labels"]) == set(confusion["per_category"]),
            "confusion matrix or category metrics do not cover the in-domain test split")
    print(f"[PASS] Seven modes, {len(test)} test queries, Top-K ablation and 8-category confusion matrix")


def verify_cases(cases, test):
    by_id = {row["id"]: row for row in test}
    for name, minimum in (("rerank_corrections", 3), ("noise_hits", 2), ("ood_rejections", 2), ("m5_failures", 2)):
        group = cases[name]
        require(len({row["id"] for row in group}) == len(group) >= minimum, f"insufficient {name}")
        for row in group:
            truth = by_id[row["id"]]
            expected = truth["faq_id"]
            require(row["query"] == truth["query"] and row["expected_faq_id"] == expected,
                    f"{name}: case does not match a held-out row")
            if name == "rerank_corrections":
                require(expected not in (row["m0_top1"], row["m1_top1"])
                        and expected in row["m3_top5"][1:] and row["m4b_top5_within_m3_candidates"][0] == expected,
                        "invalid rerank correction")
            elif name == "noise_hits":
                require(truth["subset"] in {"colloquial", "typo"} and row["m5_matched_faq_id"] == expected,
                        "invalid robustness example")
            elif name == "ood_rejections":
                require(truth["is_ood"] and row["m5_decision"] == "reject_ood", "invalid OOD case")
            else:
                require(not truth["is_ood"] and expected != row["m5_matched_faq_id"], "invalid failure case")
    print("[PASS] Held-out correction, noise, OOD and failure examples")


def verify_inference(cases):
    import torch

    from src.pipeline.inference_backends import CPU_THREADS
    from src.pipeline.qa_engine import CASCADE_MODES, MODES, EcommerceQAEngine

    torch.set_num_threads(CPU_THREADS)
    engine = EcommerceQAEngine()
    sample = cases["noise_hits"][0]["query"]
    for mode in MODES:
        result = engine.answer(sample, mode)
        require(all(key in result for key in RESPONSE_KEYS) and result["mode"] == mode and result["query"] == sample
                and result["decision"] in {"answer", "clarify", "reject_ood"} and isinstance(result["answer"], str)
                and result["answer"] and result["recall_top5"] and result["rerank_top5"]
                and 0 < len(result["suggestions"]) <= 3
                and set(result["latency_ms"]) == {"total", "recall", "rerank"}
                and all(value >= 0 for value in result["latency_ms"].values()) and finite(result),
                f"{mode}: invalid response")
        probabilities(result, ("confidence",))
    ood = min(cases["ood_rejections"], key=lambda row: row["m5_confidence"])["query"]
    for mode in CASCADE_MODES:
        result = engine.answer(ood, mode)
        require(result["decision"] == "reject_ood" and result["matched_faq_id"] is None,
                f"{mode}: failed live OOD rejection")
    print("[PASS] Six live modes and live OOD rejection on both M5 backends")


def print_table(result):
    print(f"{'Model':14} {'R@1':>7} {'R@3':>7} {'R@5':>7} {'MRR@5':>7} {'NDCG@5':>7} "
          f"{'OOD AUC':>8} {'P95 ms':>9}")
    for row in result["models"]:
        ranking = row["ranking"]["overall"]
        values = " ".join(f"{ranking[key]:7.4f}" for key in RANKING)
        print(f"{row['label']:14} {values} {row['ood']['auroc']:8.4f} {row['latency_ms']['p95_ms']:9.2f}")


def main():
    try:
        require(sys.version_info >= (3, 10), f"expected Python 3.10+, found {sys.version.split()[0]}")
        from src.data.dataset_io import read_json, read_jsonl
        from src.eval.run_final_benchmark import ORDER

        outputs = ROOT / "outputs"
        calibration, report, result, cases = [read_json(artifact(outputs / name)) for name in
            ("calibration_ood.json", "onnx_benchmark.json", "final_benchmark.json", "case_studies.json")]
        require(all(finite(item) for item in (calibration, report, result, cases)), "nonfinite JSON artifact")
        with artifact(outputs / "final_comparison.csv").open(encoding="utf-8", newline="") as stream:
            csv_rows = list(csv.DictReader(stream))
        val, test = [read_jsonl(ROOT / "data" / "ecom_faq" / f"{split}_queries.jsonl") for split in ("val", "test")]
        verify_calibration(calibration, val, test, ORDER)
        verify_onnx(report)
        verify_benchmark(result, csv_rows, test, ORDER)
        verify_cases(cases, test)
        verify_inference(cases)
        print_table(result)
        print("WP3 verification passed.")
        return 0
    except Exception as error:
        print(f"[FAIL] {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

