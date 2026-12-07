"""Read the JSON artifacts produced by data preparation."""

import json


def read_json(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]

