"""Validate WP1 artifacts and print the measured baseline comparison."""

import csv
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BINARY = ("accuracy", "precision", "recall", "macro_f1", "roc_auc")
RETRIEVAL = ("recall_at_1", "recall_at_3", "recall_at_5", "mrr_at_5", "ndcg_at_5")
SUBSETS = ("standard", "colloquial", "typo")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bounded(metrics, keys):
    for key in keys:
        score = metrics[key]
        require(type(score) is float and math.isfinite(score) and 0 <= score <= 1,
                f"{key} must be a finite result in [0, 1], found {score!r}")


def verify_result(result, stats):
    require(result["afqmc"]["count"] == stats["afqmc"]["split_counts"]["test"],
            "AFQMC result count disagrees with WP0 held-out split")
    bounded(result["afqmc"], BINARY)
    subset_counts = stats["ecom_faq"]["split_subset_counts"]["test"]
    expected = {subset: subset_counts[subset] for subset in SUBSETS}
    expected["overall"] = sum(expected.values())
    for name, count in expected.items():
        metrics = result["faq"][name]
        require(metrics["count"] == count, f"FAQ {name}: incorrect sample count")
        bounded(metrics, RETRIEVAL)
        require(metrics["recall_at_1"] <= metrics["recall_at_3"] <= metrics["recall_at_5"],
                f"FAQ {name}: recall must be nondecreasing in k")
    latency = result["latency_ms"]
    for key in ("mean_ms", "p50_ms", "p95_ms", "qps"):
        require(math.isfinite(latency[key]) and latency[key] > 0, f"invalid latency metric {key}")
    require(latency["p50_ms"] <= latency["p95_ms"], "latency percentiles are out of order")
    require(result["latency_protocol"]["timed_queries"] == expected["overall"], "incorrect latency sample count")


def verify_training(checkpoint_path, vocab_path, history_path, result):
    import torch

    from src.data.dataset_io import read_json
    from src.models.siamese_bilstm import CharacterVocabulary, SiameseBiLSTM

    require(torch.cuda.is_available() and result["device"].startswith("cuda")
            and "RTX 4060" in result["gpu_name"] and result["seed"] == 42,
            "M1 must be trained on the project's CUDA RTX 4060 with seed 42")
    require(math.isfinite(result["train_time_sec"]) and result["train_time_sec"] > 0, "invalid training duration")

    with history_path.open(encoding="utf-8", newline="") as file:
        history = list(csv.DictReader(file))
    n = len(history)
    require(n >= 5 and n == result["epochs"], "M1 history is truncated or fewer than five epochs")
    for epoch, row in enumerate(history, 1):
        require(int(row["epoch"]) == epoch, "training history has a missing or duplicate epoch")
        for field in ("train_loss", "val_loss", "lr", "epoch_time_sec"):
            value = float(row[field])
            require(math.isfinite(value) and value > 0, f"epoch {epoch}: invalid {field}")
        bounded({key: float(row[key]) for key in ("val_f1", "val_recall_at_1", "selection_score")},
                ("val_f1", "val_recall_at_1", "selection_score"))
        score = (float(row["val_f1"]) + float(row["val_recall_at_1"])) / 2
        require(math.isclose(float(row["selection_score"]), score), f"epoch {epoch}: inconsistent selection score")
    losses = [float(row["train_loss"]) for row in history]
    slope_numerator = sum((index - (n - 1) / 2) * loss for index, loss in enumerate(losses))
    require(losses[-1] < losses[0] and slope_numerator < 0, "M1 training loss did not trend downward")
    best = max(history, key=lambda row: float(row["selection_score"]))
    require(int(best["epoch"]) == result["best_epoch"], "best M1 epoch does not match the validation history")

    vocabulary = CharacterVocabulary(**read_json(vocab_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    require(checkpoint["epoch"] == result["best_epoch"] and checkpoint["device"] == result["device"]
            and checkpoint["seed"] == result["seed"]
            and math.isclose(checkpoint["selection_score"], float(best["selection_score"])),
            "checkpoint training metadata disagrees with results")
    require(checkpoint["max_len"] == result["max_len"] == vocabulary.max_len == 48
            and checkpoint["model_config"]["vocab_size"] == len(vocabulary.token_to_id),
            "checkpoint does not agree with the 48-character vocabulary configuration")
    optimizer_state = checkpoint["optimizer_state_dict"]["state"]
    require(optimizer_state and all(float(state["step"]) > 0 for state in optimizer_state.values()),
            "M1 checkpoint is missing trained optimizer state")
    model = SiameseBiLSTM(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    require(sum(parameter.numel() for parameter in model.parameters()) == result["num_params"],
            "M1 parameter count differs from the loadable checkpoint")
    require(all(torch.isfinite(parameter).all().item() for parameter in model.parameters()),
            "M1 checkpoint contains nonfinite parameters")
    print(f"[PASS] M1 {result['device']} {result['gpu_name']}, {n} epochs, best epoch {result['best_epoch']}, "
          f"train loss {losses[0]:.5f} -> {losses[-1]:.5f}, {result['train_time_sec']:.1f}s; checkpoint loaded")


def print_comparison(m0, m1):
    print(f"{'Measured metric':32s} {'M0':>9s} {'M1':>9s}")
    for key in BINARY:
        print(f"{'AFQMC ' + key:32s} {m0['afqmc'][key]:9.4f} {m1['afqmc'][key]:9.4f}")
    for key in RETRIEVAL:
        print(f"{'FAQ overall ' + key:32s} {m0['faq']['overall'][key]:9.4f} {m1['faq']['overall'][key]:9.4f}")
    for subset in SUBSETS:
        left, right = m0["faq"][subset], m1["faq"][subset]
        print(f"{'FAQ ' + subset + ' recall_at_1':32s} {left['recall_at_1']:9.4f} {right['recall_at_1']:9.4f}")
    print(f"{'FAQ latency p95 (ms)':32s} {m0['latency_ms']['p95_ms']:9.4f} {m1['latency_ms']['p95_ms']:9.4f}")


def main():
    try:
        require(sys.version_info >= (3, 10), f"expected Python 3.10+, found {sys.version.split()[0]}")
        from src.data.dataset_io import read_json

        outputs = ROOT / "outputs"
        paths = [outputs / name for name in ("m0_bm25_tfidf.json", "m1_siamese_bilstm.json",
                                             "m1_history.csv", "m1_vocab.json")]
        checkpoint = ROOT / "checkpoints" / "m1_siamese_bilstm.pt"
        for path in [*paths, checkpoint]:
            require(path.is_file() and path.stat().st_size > 0, f"missing or empty: {path}")
        m0, m1 = [read_json(path) for path in paths[:2]]
        stats = read_json(outputs / "data_stats.json")
        for result in (m0, m1):
            verify_result(result, stats)
        require(m0["faq_mismatch_cases"] and 0 <= m0["alpha"] <= 1, "missing M0 mismatch cases or invalid alpha")
        verify_training(checkpoint, paths[3], paths[2], m1)
        print("[PASS] M0/M1 AFQMC, FAQ overall/subset metrics and latency")
        print_comparison(m0, m1)
        print("WP1 verification passed.")
        return 0
    except Exception as error:
        print(f"[FAIL] {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

