"""Check the WP0 runtime, generated dataset schemas, coverage and split isolation."""

from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REQUIRED_IMPORTS = (
    "torch", "transformers", "datasets", "accelerate", "sklearn", "rank_bm25",
    "jieba", "onnx", "onnxruntime", "fastapi", "uvicorn", "httpx", "reportlab",
    "pypdf", "pymupdf", "seaborn",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    with (ROOT / path).open(encoding="utf-8") as source:
        return json.load(source)


def read_jsonl(path):
    with (ROOT / path).open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    require(rows, f"{path} is empty")
    require(all(isinstance(row, dict) for row in rows), f"{path} contains a non-object row")
    return rows


def verify_environment():
    require(sys.version_info >= (3, 10),
            f"expected Python 3.10+, found {sys.version.split()[0]}")
    for module in REQUIRED_IMPORTS:
        import_module(module)
    import torch

    require(torch.cuda.is_available(), "torch.cuda.is_available() returned False")
    print(f"[PASS] Python {sys.version.split()[0]}, {len(REQUIRED_IMPORTS)} imports, torch {torch.__version__}, "
          f"CUDA {torch.version.cuda}, {torch.cuda.get_device_name()}")


def verify_afqmc(stats):
    from src.data.prepare_data import label_counts, overlap_counts, pair_key

    splits = {}
    all_ids = set()
    for name in ("train", "val", "test"):
        rows = read_jsonl(f"data/afqmc/{name}.jsonl")
        origin = "official_validation" if name == "test" else "official_train"
        for row in rows:
            require(set(row) == {"id", "text_a", "text_b", "label"}, f"AFQMC/{name}: invalid fields")
            require(type(row["label"]) is int and row["label"] in (0, 1), f"AFQMC/{name}: invalid label")
            require(all(isinstance(row[field], str) and row[field].strip() for field in ("text_a", "text_b")),
                    f"AFQMC/{name}: empty sentence")
            require(row["id"].startswith(f"afqmc_{origin}_") and row["id"] not in all_ids,
                    f"AFQMC/{name}: invalid or duplicate id")
            all_ids.add(row["id"])
        splits[name] = rows
    keys = {name: {pair_key(row) for row in rows} for name, rows in splits.items()}
    overlaps = overlap_counts(keys)
    require(not any(overlaps.values()), f"AFQMC split leakage: {overlaps}")
    for name in ("train", "val"):
        require(len(keys[name]) == len(splits[name]), f"duplicate normalized AFQMC/{name} pair")
    counts = {name: len(rows) for name, rows in splits.items()}
    training_total = counts["train"] + counts["val"]
    require(abs(counts["val"] - 0.1 * training_total) < 1, "AFQMC train/val is not a 90/10 split")
    labels = {name: label_counts(rows) for name, rows in splits.items()}
    for label in ("0", "1"):
        expected = counts["val"] * (labels["val"][label] + labels["train"][label]) / training_total
        require(abs(labels["val"][label] - expected) < 1, "AFQMC train/val is not label-stratified")
    require(stats["dataset_id"] in {"IDEA-CCNL/AFQMC", "C-MTEB/AFQMC", "clue/clue"},
            "AFQMC source is missing or invalid")
    require(counts == stats["split_counts"] and labels == stats["label_counts"]
            and overlaps == stats["pair_overlap"] and stats["seed"] == 42,
            "AFQMC stats disagree with the generated splits")
    raw = stats["raw_counts"]
    require(raw["validation"] == counts["test"]
            and raw["train"] - sum(stats["removed_from_official_train"].values()) == training_total,
            "AFQMC source counts do not reconcile with the generated splits")
    print(f"[PASS] AFQMC {stats['dataset_id']}: {counts}; normalized pair overlap: {overlaps}")


def verify_queries(rows, kb_ids, name):
    from src.data.text_utils import normalized_key

    seen = set()
    ids = set()
    for row in rows:
        require(row["id"] not in ids, f"{name}: duplicate query ID {row['id']}")
        ids.add(row["id"])
        key = normalized_key(row["query"])
        require(key and key not in seen, f"{name}: empty or duplicate normalized query")
        seen.add(key)
        subset = row["subset"]
        if subset == "ood":
            require(row["faq_id"] is None and row["is_ood"] is True and bool(row["ood_topic"]),
                    f"{name}: invalid out-of-domain row")
        else:
            require(subset in {"standard", "colloquial", "typo"} and row["faq_id"] in kb_ids
                    and row["is_ood"] is False, f"{name}: invalid in-domain row")
    return dict(Counter(row["subset"] for row in rows))


def verify_faq(stats):
    from src.data.prepare_data import CATEGORIES, TEST_MINIMUMS, faq_text_groups, label_counts, overlap_counts
    from src.data.text_utils import normalized_key

    kb = read_json("data/ecom_faq/kb.json")
    pairs = read_jsonl("data/ecom_faq/train_pairs.jsonl")
    val = read_jsonl("data/ecom_faq/val_queries.jsonl")
    test = read_jsonl("data/ecom_faq/test_queries.jsonl")
    require(isinstance(kb, list) and len(kb) >= 150, "FAQ knowledge base needs at least 150 records")
    faq_ids = {row["faq_id"]: row["category"] for row in kb}
    require(len(faq_ids) == len(kb) and all(faq_ids), "FAQ IDs are missing or duplicated")
    require(all(row["answer"].strip() and normalized_key(row["standard_question"]) and row["keywords"] for row in kb),
            "FAQ has an empty answer, normalized question or keywords")
    categories = dict(Counter(faq_ids.values()))
    require(set(categories) == set(CATEGORIES) and all(18 <= count <= 22 for count in categories.values()),
            f"FAQ category coverage is invalid: {categories}")

    require(len(pairs) >= 2000, "FAQ training needs at least 2000 pairs")
    coverage = defaultdict(lambda: defaultdict(set))
    pair_keys = set()
    for row in pairs:
        query_id, candidate_id = row["query_faq_id"], row["faq_id"]
        require(query_id in faq_ids and candidate_id in faq_ids, "unknown FAQ in training pair")
        positive = query_id == candidate_id
        kind = "positive" if positive else ("same_category" if faq_ids[query_id] == faq_ids[candidate_id]
                                            else "cross_category")
        a, b = normalized_key(row["text_a"]), normalized_key(row["text_b"])
        # Direction matters for later query-to-candidate fine-tuning.
        require(a and b and a != b and (a, b) not in pair_keys, "empty, identical or duplicated training pair")
        pair_keys.add((a, b))
        require(row["pair_type"] == kind and type(row["label"]) is int and row["label"] == int(positive),
                "FAQ pair type or label disagrees with the referenced FAQ IDs")
        coverage[query_id][kind].add(a if positive else candidate_id)
    require(all(len(coverage[faq_id]["positive"]) >= 2 and coverage[faq_id]["same_category"]
                and coverage[faq_id]["cross_category"] for faq_id in faq_ids),
            "each FAQ needs multiple positive queries and both within-category and cross-category negatives")

    val_subsets = verify_queries(val, faq_ids, "FAQ validation")
    test_subsets = verify_queries(test, faq_ids, "FAQ test")
    val_ood = val_subsets.get("ood", 0)
    require(150 <= len(val) - val_ood <= 170 and 55 <= val_ood <= 65, f"invalid validation counts: {val_subsets}")
    require(set(test_subsets) == set(TEST_MINIMUMS)
            and all(test_subsets[subset] >= minimum for subset, minimum in TEST_MINIMUMS.items()),
            f"insufficient FAQ test coverage: {test_subsets}")
    groups = faq_text_groups(kb, pairs, val, test)
    overlaps = overlap_counts(groups)
    require(len(groups["kb"]) == len(kb) and not any(overlaps.values()), f"FAQ text leakage: {overlaps}")
    counts = {"kb": len(kb), "train_pairs": len(pairs), "val_queries": len(val), "test_queries": len(test)}
    require(counts == stats["counts"] and categories == stats["kb_category_counts"]
            and overlaps == stats["text_overlap"] and label_counts(pairs) == stats["train_label_counts"]
            and stats["split_subset_counts"] == {"val": val_subsets, "test": test_subsets}
            and stats["normalized_unique_question_counts"] == {name: len(keys) for name, keys in groups.items()},
            "FAQ stats disagree with the generated splits")
    print(f"[PASS] FAQ: {counts}; categories: {len(categories)}")
    print(f"[PASS] FAQ test subsets: {test_subsets}; normalized split overlaps: {overlaps}")


def main():
    try:
        verify_environment()
        stats = read_json("outputs/data_stats.json")
        verify_afqmc(stats["afqmc"])
        verify_faq(stats["ecom_faq"])
    except Exception as error:
        print(f"[FAIL] {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print("[PASS] outputs/data_stats.json agrees with generated datasets")
    print("WP0 verification passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

