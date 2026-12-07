"""Build WP0 datasets from the public AFQMC files and authored FAQ examples."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

from src.data.text_utils import char_ngrams, normalize_text, normalized_key


ROOT = Path(__file__).resolve().parents[2]
SEED = 42
AFQMC_REVISION = "fd907148d4cfaaadad98cd8d39b967ecf95bd094"
AFQMC_ID = "IDEA-CCNL/AFQMC"
CATEGORIES = (
    "物流配送", "退换货售后", "退款与价保", "支付与优惠", "发票与账单",
    "商品与库存", "订单操作", "账号与会员",
)
TEST_MINIMUMS = {"standard": 120, "colloquial": 90, "typo": 90, "ood": 80}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def pair_key(row):
    return tuple(sorted(normalized_key(row[field]) for field in ("text_a", "text_b")))


def label_counts(rows):
    return dict(Counter(str(row["label"]) for row in rows))


def length_quantiles(texts):
    values = np.quantile([len(text) for text in texts], [0, .25, .5, .75, .95, 1])
    return dict(zip(("min", "p25", "p50", "p75", "p95", "max"), values.tolist()))


def clean_afqmc(rows, split):
    cleaned = []
    for index, row in enumerate(rows):
        label = int(row["label"])
        text_a = normalize_text(row["sentence1"])
        text_b = normalize_text(row["sentence2"])
        if label not in (0, 1) or not text_a or not text_b:
            raise ValueError(f"invalid labeled row {split}[{index}]")
        cleaned.append(dict(id=f"afqmc_{split}_{index:05d}", text_a=text_a, text_b=text_b, label=label))
    if not cleaned:
        raise ValueError(f"empty labeled split {split}")
    return cleaned


def load_afqmc():
    from datasets import load_dataset

    # The primary repo ships a legacy dataset script. Read its official JSON
    # files through the datasets JSON loader, without executing remote code.
    base = f"https://huggingface.co/datasets/{AFQMC_ID}/resolve/{AFQMC_REVISION}/afqmc_public"
    files = {"train": f"{base}/train.json", "validation": f"{base}/dev.json"}
    sources = [
        ({"dataset_id": AFQMC_ID, "revision": AFQMC_REVISION, "data_files": files},
         ("json",), {"data_files": files}),
        ({"dataset_id": "C-MTEB/AFQMC", "revision": "b44c3b011063adb25877c13823db83bb193913c4"},
         ("C-MTEB/AFQMC",), {"revision": "b44c3b011063adb25877c13823db83bb193913c4"}),
        ({"dataset_id": "clue/clue", "config": "afqmc", "revision": "28178267a609dd08bdc703dd6c931dfc2c2f4431"},
         ("clue/clue", "afqmc"), {"revision": "28178267a609dd08bdc703dd6c931dfc2c2f4431"}),
    ]
    failures = []
    for source, args, kwargs in sources:
        try:
            raw = load_dataset(*args, **kwargs)
            raw_counts = {split: len(raw[split]) for split in ("train", "validation")}
            train = clean_afqmc(raw["train"], "official_train")
            test = clean_afqmc(raw["validation"], "official_validation")
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            print(f"AFQMC source {source['dataset_id']} failed: {message}", file=sys.stderr)
            failures.append({"dataset_id": source["dataset_id"], "error": message})
            continue
        print(f"AFQMC source: {source['dataset_id']}; official rows: {raw_counts}")
        return train, test, {**source, "fallback_failures": failures, "raw_counts": raw_counts}
    raise RuntimeError("All configured AFQMC sources failed; see attempted sources above")


def build_afqmc():
    from sklearn.model_selection import train_test_split

    official_train, test, source = load_afqmc()
    test_keys = {pair_key(row) for row in test}
    groups = defaultdict(list)
    for row in official_train:
        groups[pair_key(row)].append(row)
    eligible = []
    removed = Counter({"held_out_pair": 0, "conflicting_labels": 0, "duplicate": 0})
    for key, rows in groups.items():
        if key in test_keys:
            removed["held_out_pair"] += len(rows)
        elif len({row["label"] for row in rows}) > 1:
            removed["conflicting_labels"] += len(rows)
        else:
            eligible.append(rows[0])
            removed["duplicate"] += len(rows) - 1
    train, val = train_test_split(eligible, test_size=0.1, random_state=SEED,
                                  stratify=[row["label"] for row in eligible])
    splits = {"train": train, "val": val, "test": test}
    keys = {name: {pair_key(row) for row in rows} for name, rows in splits.items()}
    stats = {
        **source,
        "seed": SEED,
        "test_source_split": "official validation",
        "official_train_after_dedup_and_holdout_filter": len(eligible),
        "removed_from_official_train": dict(removed),
        "split_counts": {name: len(rows) for name, rows in splits.items()},
        "label_counts": {name: label_counts(rows) for name, rows in splits.items()},
        "question_length_quantiles": {
            name: length_quantiles(row[field] for row in rows for field in ("text_a", "text_b"))
            for name, rows in splits.items()
        },
        "pair_overlap": overlap_counts(keys),
    }
    return splits, stats


def source_lines(path):
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            line = line.strip()
            if line:
                yield number, line


def read_faq_source(path):
    category = None
    for number, line in source_lines(path):
        if line.startswith("# "):
            category = line[2:]
            if category not in CATEGORIES:
                raise ValueError(f"{path}:{number}: unknown FAQ category {category}")
            continue
        fields = line.split("|")
        if category is None or len(fields) != 10 or not all(fields):
            raise ValueError(f"{path}:{number}: expected a category and ten non-empty columns")
        yield category, fields


def read_ood_source(path):
    split = topic = None
    for number, line in source_lines(path):
        if line.startswith("# "):
            split, topic = line[2:], None
        elif line.startswith("## "):
            topic = line[3:]
        elif split in {"val", "test"} and topic:
            yield split, topic, line
        else:
            raise ValueError(f"{path}:{number}: expected a val/test split and topic")


def build_train_pairs(kb, aliases):
    # Rank near neighbors using character bigrams of the knowledge base
    # questions. Held-out rewrites are never consulted for negative selection.
    grams = {row["faq_id"]: set(char_ngrams(row["standard_question"], 2, 2)) for row in kb}
    pairs = []
    for faq in kb:
        faq_id = faq["faq_id"]

        def lexical_rank(candidate):
            shared = grams[faq_id] & grams[candidate["faq_id"]]
            total = grams[faq_id] | grams[candidate["faq_id"]]
            return (-len(shared) / len(total), candidate["faq_id"])

        within = sorted(
            (row for row in kb if row["category"] == faq["category"] and row["faq_id"] != faq_id),
            key=lexical_rank,
        )[:2]
        across = sorted((row for row in kb if row["category"] != faq["category"]), key=lexical_rank)[:2]
        negatives = [(row["faq_id"], "same_category") for row in within]
        negatives.extend((row["faq_id"], "cross_category") for row in across)
        for index, query in enumerate(aliases[faq_id]):
            candidates = [(faq_id, "positive"), *negatives]
            for candidate_id, kind in candidates:
                pairs.append({
                    "id": f"train_{len(pairs) + 1:05d}",
                    "text_a": query,
                    "text_b": aliases[candidate_id][(index + 1) % len(aliases[candidate_id])],
                    "label": int(kind == "positive"),
                    "query_faq_id": faq_id,
                    "faq_id": candidate_id,
                    "pair_type": kind,
                })
    return pairs


def overlap_counts(groups):
    return {f"{a}__{b}": len(groups[a] & groups[b]) for a, b in combinations(groups, 2)}


def faq_text_groups(kb, pairs, val, test):
    return {
        "train": {normalized_key(row[field]) for row in pairs for field in ("text_a", "text_b")},
        "val": {normalized_key(row["query"]) for row in val},
        "test": {normalized_key(row["query"]) for row in test},
        "kb": {normalized_key(row["standard_question"]) for row in kb},
    }


def build_ecom(source_dir):
    kb, val, test = [], [], []
    aliases, seen = {}, {}
    source_counts = Counter()

    def unique(text, split):
        source_counts[split] += 1
        cleaned = normalize_text(text)
        key = normalized_key(cleaned)
        if not key or key in seen:
            raise ValueError(f"empty or repeated {split} query {text!r}; previous split: {seen.get(key)}")
        seen[key] = split
        return cleaned

    def add_query(target, split, query, subset, faq_id=None, topic=None):
        record = {
            "id": f"{split}_{len(target) + 1:04d}", "query": unique(query, split),
            "faq_id": faq_id, "subset": subset, "is_ood": faq_id is None,
        }
        if topic is not None:
            record["ood_topic"] = topic
        target.append(record)

    for category, fields in read_faq_source(source_dir / "faq_source.txt"):
        question, answer, keywords, first, second, third, val_query, standard, colloquial, typo = fields
        faq_id = f"FAQ_{len(kb) + 1:03d}"
        kb.append({"faq_id": faq_id, "category": category, "standard_question": unique(question, "kb"),
                   "answer": normalize_text(answer), "keywords": keywords.split(",")})
        aliases[faq_id] = [unique(query, "train") for query in (first, second, third)]
        add_query(val, "val", val_query, "standard", faq_id)
        for subset, query in zip(("standard", "colloquial", "typo"), (standard, colloquial, typo)):
            add_query(test, "test", query, subset, faq_id)
    for split, topic, query in read_ood_source(source_dir / "ood_source.txt"):
        add_query(val if split == "val" else test, split, query, "ood", topic=topic)

    pairs = build_train_pairs(kb, aliases)
    groups = faq_text_groups(kb, pairs, val, test)
    categories = {row["faq_id"]: row["category"] for row in kb}
    stats = {
        "source": {
            "type": "author-created benchmark examples based on common Chinese e-commerce workflows",
            "files": ["data/ecom_faq/faq_source.txt", "data/ecom_faq/ood_source.txt"],
            "real_customer_logs": False,
        },
        "raw_question_counts": dict(source_counts),
        "normalized_unique_question_counts": {name: len(keys) for name, keys in groups.items()},
        "counts": {"kb": len(kb), "train_pairs": len(pairs), "val_queries": len(val), "test_queries": len(test)},
        "kb_category_counts": dict(Counter(categories.values())),
        "train_label_counts": label_counts(pairs),
        "train_pair_type_counts": dict(Counter(row["pair_type"] for row in pairs)),
        "train_query_category_counts": dict(Counter(categories[faq_id] for faq_id, texts in aliases.items() for _ in texts)),
        "split_subset_counts": {name: dict(Counter(row["subset"] for row in rows))
                                for name, rows in (("val", val), ("test", test))},
        "split_category_counts": {
            name: dict(Counter(categories[row["faq_id"]] for row in rows if not row["is_ood"]))
            for name, rows in (("val", val), ("test", test))
        },
        "ood_topic_counts": {
            name: dict(Counter(row["ood_topic"] for row in rows if row["is_ood"]))
            for name, rows in (("val", val), ("test", test))
        },
        "question_length_quantiles": {
            "kb": length_quantiles(row["standard_question"] for row in kb),
            "train": length_quantiles(query for texts in aliases.values() for query in texts),
            "val": length_quantiles(row["query"] for row in val),
            "test": length_quantiles(row["query"] for row in test),
        },
        "text_overlap": overlap_counts(groups),
    }
    return kb, pairs, val, test, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--faq-source-dir", type=Path, default=ROOT / "data" / "ecom_faq")
    parser.add_argument("--stats-file", type=Path, default=ROOT / "outputs" / "data_stats.json")
    args = parser.parse_args()
    kb, pairs, val, test, ecom_stats = build_ecom(args.faq_source_dir)
    afqmc, afqmc_stats = build_afqmc()
    if any(afqmc_stats["pair_overlap"].values()) or any(ecom_stats["text_overlap"].values()):
        raise ValueError("normalized split overlap detected")
    for split, rows in afqmc.items():
        write_jsonl(args.data_dir / "afqmc" / f"{split}.jsonl", rows)
    ecom = args.data_dir / "ecom_faq"
    write_json(ecom / "kb.json", kb)
    write_jsonl(ecom / "train_pairs.jsonl", pairs)
    write_jsonl(ecom / "val_queries.jsonl", val)
    write_jsonl(ecom / "test_queries.jsonl", test)
    write_json(args.stats_file, {"afqmc": afqmc_stats, "ecom_faq": ecom_stats})
    print(f"AFQMC splits: {afqmc_stats['split_counts']}")
    print(f"E-commerce: {ecom_stats['counts']}; test subsets: {ecom_stats['split_subset_counts']['test']}")


if __name__ == "__main__":
    main()

