"""Validate the four WP2 runs and derive the M0–M4b comparison from real artifacts."""

from collections import defaultdict
import csv
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BINARY = ("accuracy", "precision", "recall", "macro_f1", "roc_auc")
RANKING = ("recall_at_1", "recall_at_3", "recall_at_5", "mrr_at_5", "ndcg_at_5")
SUBSETS = ("standard", "colloquial", "typo")
RUNS = {
    "M0": ("m0_bm25_tfidf", None),
    "M1": ("m1_siamese_bilstm", "m1_history.csv"),
    "M2": ("m2_biencoder_base", "m2_history.csv"),
    "M3": ("m3_biencoder_hnm", "m3_history.csv"),
    "M4a": ("m4_crossencoder_no_rdrop", "m4_no_rdrop_history.csv"),
    "M4b": ("m4_crossencoder_rdrop", "m4_rdrop_history.csv"),
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def artifact(path):
    require(path.is_file() and path.stat().st_size > 0, f"missing or empty: {path}")
    return path


def finite(value):
    if isinstance(value, dict):
        return all(finite(element) for element in value.values())
    if isinstance(value, list):
        return all(finite(element) for element in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def bounded(metrics, keys, scope):
    for key in keys:
        value = metrics[key]
        require(type(value) is float and math.isfinite(value) and 0 <= value <= 1,
                f"{scope}: invalid {key} = {value!r}")


def check_faq(groups, expected, tag):
    for subset, count in expected.items():
        fields = groups[subset]
        require(fields["count"] == count, f"{tag}: wrong {subset} count")
        bounded(fields, RANKING, f"{tag}/{subset}")
        require(fields["recall_at_1"] <= fields["recall_at_3"] <= fields["recall_at_5"],
                f"{tag}: recall decreased as k increased")


def check_metrics(result, stats, tag):
    require(finite(result), f"{tag}: nonfinite metric")
    require(result["afqmc"]["count"] == stats["afqmc"]["split_counts"]["test"],
            f"{tag}: wrong AFQMC test count")
    bounded(result["afqmc"], BINARY, tag)
    test_counts = stats["ecom_faq"]["split_subset_counts"]["test"]
    expected = {name: test_counts[name] for name in SUBSETS}
    expected["overall"] = sum(expected.values())
    check_faq(result["faq"], expected, tag)
    latency = result["latency_ms"]
    require(all(latency[key] > 0 for key in ("mean_ms", "p50_ms", "p95_ms", "qps"))
            and latency["p50_ms"] <= latency["p95_ms"], f"{tag}: invalid latency")
    if tag in {"M4a", "M4b"}:
        check_faq(result["faq_m3_top10_rerank"], expected, f"{tag} rerank")
        check_faq(result["faq_m3_before_rerank"], expected, f"{tag} prerank")
        protocol = result["latency_protocol"]
        require(protocol["query_count"] == expected["overall"]
                and protocol["scored_candidates_per_query"] == stats["ecom_faq"]["counts"]["kb"],
                f"{tag}: full-bank latency did not cover the FAQ test queries and entire KB")


def check_history(path, result, tag):
    with artifact(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == result["epochs"] and rows, f"{tag}: invalid history length")
    for number, row in enumerate(rows, 1):
        require(int(row["epoch"]) == number, f"{tag}: invalid epoch numbering")
        values = {key: float(row[key]) for key in ("train_loss", "val_loss", "val_f1", "val_recall_at_1",
                                                    "selection_score", "epoch_time_sec")}
        require(finite(values) and values["train_loss"] >= 0 and values["val_loss"] >= 0
                and values["epoch_time_sec"] > 0, f"{tag}: invalid training history")
        bounded(values, ("val_f1", "val_recall_at_1", "selection_score"), tag)
        require(math.isclose(values["selection_score"], (values["val_f1"] + values["val_recall_at_1"]) / 2),
                f"{tag}: inconsistent validation selection score")
    best = max(rows, key=lambda row: float(row["selection_score"]))
    require(int(best["epoch"]) == result["best_epoch"], f"{tag}: checkpoint is not the best validation epoch")
    require(math.isclose(sum(float(row["epoch_time_sec"]) for row in rows), result["train_time_sec"],
                         rel_tol=.03, abs_tol=1.0), f"{tag}: run duration disagrees with the history")


def check_checkpoint(path, result, tag):
    import torch
    from safetensors import safe_open

    from src.data.dataset_io import read_json

    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt", "wp2_model.json",
                     "head.pt", "model.safetensors"):
        artifact(path / filename)
    metadata = read_json(path / "wp2_model.json")
    require(all(metadata[key] == result[key] for key in (
        "model", "backbone", "backbone_revision", "device", "seed", "best_epoch", "epochs", "training_counts",
        "train_time_sec", "max_length", "amp_dtype", "model_options")), f"{tag}: checkpoint metadata mismatch")
    state = torch.load(path / "head.pt", weights_only=True, map_location="cpu")
    if tag in {"M2", "M3"}:
        keys = {"logit_scale", "logit_bias"}
        if result["model_options"]["projection_dim"]:
            keys.add("projection.weight")
    else:
        keys = {"classifier.0.weight", "classifier.0.bias", "classifier.2.weight", "classifier.2.bias"}
    require(set(state) == keys and all(torch.isfinite(tensor).all().item() for tensor in state.values()),
            f"{tag}: invalid task head")
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as backbone:
        sizes = [math.prod(backbone.get_slice(key).get_shape()) for key in backbone.keys()]
        require(len(sizes) >= 190 and sum(sizes) + sum(v.numel() for v in state.values()) == result["num_params"],
                f"{tag}: incomplete backbone checkpoint")
        for key in backbone.keys():
            tensor = backbone.get_tensor(key)
            require(torch.isfinite(tensor).all().item(), f"{tag}: nonfinite checkpoint tensor {key}")


def check_mining(outputs):
    from src.data.dataset_io import read_json, read_jsonl

    faq = ROOT / "data/ecom_faq"
    sources = {row["id"]: row for row in read_jsonl(faq / "train_pairs.jsonl") if row["label"] == 1}
    knowledge = {row["faq_id"]: row for row in read_json(faq / "kb.json")}
    stats = read_json(artifact(outputs / "hard_negatives_stats.json"))
    mined = read_jsonl(artifact(outputs / "hard_negatives.jsonl"))
    groups = defaultdict(list)
    same_count = 0
    for row in mined:
        source = sources[row["source_train_id"]]
        candidate = knowledge[row["faq_id"]]
        require(row["label"] == 0 and row["query_faq_id"] == source["faq_id"] != row["faq_id"]
                and row["text_a"] == source["text_a"] and row["text_b"] == candidate["standard_question"],
                "invalid or leaked mined pair")
        is_same = knowledge[source["faq_id"]]["category"] == candidate["category"]
        require(row["same_category"] == is_same, "mining category flag mismatch")
        require(1 <= row["bm25_rank"] <= len(knowledge) and 1 <= row["m2_rank"] <= len(knowledge)
                and math.isfinite(row["rrf_score"]) and row["rrf_score"] > 0, "invalid mining score")
        same_count += is_same
        groups[row["source_train_id"]].append(row)
    require(set(groups) == set(sources), "some FAQ training positives were omitted from mining")
    for rows in groups.values():
        require(len(rows) == len({row["faq_id"] for row in rows}) == 5
                and [row["rank"] for row in rows] == list(range(1, 6)), "not five unique mined candidates")
    require(stats["mined_count"] == len(mined) and stats["query_count"] == len(sources)
            and stats["same_category_count"] == same_count and stats["negatives_per_query"] == 5
            and math.isclose(stats["same_category_fraction"], same_count / len(mined)),
            "mining statistics disagree with the actual pairs")
    require(stats["retained_afqmc_negatives"] == sum(row["label"] == 0 for row in read_jsonl(ROOT / "data/afqmc/train.jsonl")),
            "AFQMC negatives were not accounted for")
    print(f"[PASS] HNM {len(mined)} negatives, {len(groups)} positives, {same_count} same-category")
    return len(mined)


def compare_row(tag, result):
    return {
        "model": tag, "run": result["model"], "backbone": result.get("backbone"), "device": result["device"],
        "train_time_sec": result.get("train_time_sec"), "num_params": result.get("num_params"),
        "afqmc": result["afqmc"], "faq": result["faq"], "latency_ms": result["latency_ms"],
        **({"faq_m3_top10_rerank": result["faq_m3_top10_rerank"],
            "faq_m3_before_rerank": result["faq_m3_before_rerank"], "rdrop_alpha": result["rdrop_alpha"]}
           if tag in {"M4a", "M4b"} else {}),
    }


def write_comparison(outputs, rows):
    from src.data.prepare_data import write_json

    write_json(outputs / "model_comparison_wp2.json", {"models": rows})
    flattened = []
    for row in rows:
        rerank = row.get("faq_m3_top10_rerank", {}).get("overall", {})
        flat = {key: row[key] for key in ("model", "run", "backbone", "device", "train_time_sec", "num_params")}
        flat.update({f"afqmc_{key}": row["afqmc"][key] for key in BINARY})
        flat.update({f"faq_{key}": row["faq"]["overall"][key] for key in RANKING})
        flat.update({f"m3_top10_rerank_{key}": rerank.get(key) for key in RANKING})
        flat.update({f"latency_{key}": value for key, value in row["latency_ms"].items()})
        flattened.append(flat)
    with (outputs / "model_comparison_wp2.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flattened[0]))
        writer.writeheader()
        writer.writerows(flattened)

    print(f"{'Model':6} {'AF Acc':>8} {'AF F1':>8} {'R@1':>8} {'R@3':>8} {'MRR@5':>8} {'NDCG@5':>8} {'Top10 R@1':>10} {'Train s':>9}")
    for row in flattened:
        rerank = row["m3_top10_rerank_recall_at_1"]
        elapsed = row["train_time_sec"]
        print(f"{row['model']:6} {row['afqmc_accuracy']:8.4f} {row['afqmc_macro_f1']:8.4f} "
              f"{row['faq_recall_at_1']:8.4f} {row['faq_recall_at_3']:8.4f} "
              f"{row['faq_mrr_at_5']:8.4f} {row['faq_ndcg_at_5']:8.4f} "
              f"{format(rerank,'.4f') if rerank is not None else '-':>10} "
              f"{format(elapsed,'.1f') if elapsed is not None else '-':>9}")


def main():
    try:
        require(sys.version_info >= (3, 10), f"expected Python 3.10+, found {sys.version.split()[0]}")
        import torch
        from src.data.dataset_io import read_json

        require(torch.cuda.is_available(), "CUDA unavailable")
        # Reduce the CPU thread-pool overhead of verifying many weight tensors.
        torch.set_num_threads(2)
        outputs = ROOT / "outputs"
        stats = read_json(artifact(outputs / "data_stats.json"))
        mined = check_mining(outputs)
        rows, results = [], {}
        artifact(ROOT / "checkpoints/m1_siamese_bilstm.pt")
        artifact(outputs / "m1_vocab.json")
        for tag, (name, history) in RUNS.items():
            result = read_json(artifact(outputs / f"{name}.json"))
            results[tag] = result
            check_metrics(result, stats, tag)
            if history:
                require(result["device"].startswith("cuda") and "RTX 4060" in result["gpu_name"]
                        and result["seed"] == 42 and result["train_time_sec"] > 0,
                        f"{tag}: no valid CUDA training record")
                check_history(outputs / history, result, tag)
            if tag in {"M2", "M3", "M4a", "M4b"}:
                expected_counts = {"afqmc": stats["afqmc"]["split_counts"]["train"],
                                   "faq": stats["ecom_faq"]["counts"]["train_pairs"],
                                   "mined": 0 if tag == "M2" else mined}
                require(result["training_counts"] == expected_counts and result["amp_dtype"] == "float16",
                        f"{tag}: unexpected training data or precision")
                require(result["max_length"] == (96 if tag.startswith("M4") else 64), f"{tag}: wrong maximum length")
                check_checkpoint(ROOT / "checkpoints" / name, result, tag)
                print(f"[PASS] {tag} {result['device']} {result['backbone']} "
                      f"{result['epochs']} epochs, {result['train_time_sec']:.1f}s")
            rows.append(compare_row(tag, result))
        require(3 <= results["M2"]["epochs"] <= 4 and 4 <= results["M3"]["epochs"] <= 5,
                "M2/M3 do not meet the requested epoch counts")
        require(len({(results[tag]["backbone"], results[tag]["backbone_revision"])
                     for tag in ("M2", "M3", "M4a", "M4b")}) == 1, "WP2 backbones differ")
        a, b = results["M4a"], results["M4b"]
        for field in ("seed", "epochs", "lr", "batch_size", "training_counts", "trainable_transformer_layers",
                      "model_options", "faq_m3_before_rerank"):
            require(a[field] == b[field], f"M4 controls were not matched: {field}")
        require(a["rdrop_alpha"] == 0.0 and b["rdrop_alpha"] == 0.5, "invalid R-Drop ablation")
        write_comparison(outputs, rows)
        print("WP2 verification passed.")
        return 0
    except Exception as error:
        print(f"[FAIL] {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

