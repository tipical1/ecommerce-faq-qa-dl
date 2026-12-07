"""Export FP32 ONNX graphs, verify numerical parity and time the QA backends."""

import argparse
import gc
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.data.dataset_io import read_json, read_jsonl
from src.data.prepare_data import ROOT, write_json
from src.eval.metrics import measure_latency_ms
from src.pipeline.inference_backends import (
    CPU_THREADS, M3, M4B, ONNX_FILES, load_torch_encoder, ort_session, pair_segment_ids,
)


TOLERANCE = 1e-4


def encode_sample(tokenizer, queries, candidates, length):
    options = dict(return_tensors="pt", truncation=True, max_length=length, padding=True,
                   split_special_tokens=True)
    return tokenizer(queries, text_pair=candidates, **options)


def export_and_check(model_name, args, validation, kb):
    output_name = "embeddings" if model_name == M3 else "logits"
    destination = args.exports_dir / ONNX_FILES[model_name]
    model, tokenizer, metadata = load_torch_encoder(args.checkpoints_dir, model_name, torch.device("cpu"))
    model.eval()
    length = metadata["max_length"]
    cross = model_name == M4B
    cases = []
    for batch_size, offset in ((1, 0), (5, 51), (10, 142), (16, len(validation) - 16)):
        queries = [row["query"] for row in validation[offset:offset + batch_size]]
        candidates = [row["standard_question"] for row in kb[offset % 30:offset % 30 + batch_size]] if cross else None
        cases.append(encode_sample(tokenizer, queries, candidates, length))

    temporary = destination.with_suffix(".tmp")
    with torch.no_grad():
        torch.onnx.export(
            model, (cases[1]["input_ids"], cases[1]["attention_mask"]), str(temporary),
            input_names=["input_ids", "attention_mask"], output_names=[output_name],
            dynamic_axes={name: {0: "batch", 1: "tokens"} for name in ("input_ids", "attention_mask")}
                         | {output_name: {0: "batch"}},
            opset_version=17, dynamo=False,
        )
    onnx.checker.check_model(str(temporary))
    session = ort_session(temporary, args.cpu_threads)
    comparisons = []
    with torch.inference_mode():
        for batch in cases:
            inputs = {name: batch[name] for name in ("input_ids", "attention_mask")}
            if cross:
                reconstructed = pair_segment_ids(inputs["input_ids"], inputs["attention_mask"], tokenizer.sep_token_id)
                if not torch.equal(reconstructed, batch["token_type_ids"]):
                    raise ValueError("Two-input cross-encoder segment reconstruction did not match tokenizer")
            expected = model.model(**batch).float().numpy()
            actual = session.run([output_name], {key: value.numpy() for key, value in inputs.items()})[0]
            if expected.shape != actual.shape or not np.isfinite(actual).all():
                raise ValueError(f"Invalid ONNX outputs from {destination.name}")
            comparisons.append({
                "batch_size": int(expected.shape[0]), "sequence_length": int(batch["input_ids"].shape[1]),
                "max_abs_diff": float(np.max(np.abs(expected - actual))),
            })
    max_diff = max(case["max_abs_diff"] for case in comparisons)
    if not max_diff < TOLERANCE:
        raise ValueError(f"{destination.name} abs diff {max_diff:.3g} >= {TOLERANCE:.3g}")
    del session
    temporary.replace(destination)
    print(f"{destination.name}: max_abs_diff={max_diff:.9g}, {len(comparisons)} shapes", flush=True)
    return {"file": destination.name, "dtype": "float32", "max_abs_diff": max_diff, "cases": comparisons,
            "bytes": destination.stat().st_size, "output": output_name}


def benchmark(args, existing):
    from src.pipeline.qa_engine import EcommerceQAEngine

    calibration = read_json(args.outputs_dir / "calibration_ood.json")
    rows = read_jsonl(args.data_dir / "ecom_faq/test_queries.jsonl")
    sampled = []
    for subset in ("standard", "colloquial", "typo", "ood"):
        group = [row for row in rows if row["subset"] == subset]
        indices = np.linspace(0, len(group) - 1, args.samples_per_subset, dtype=int)
        sampled.extend(group[index] for index in indices)
    queries = [row["query"] for row in sampled]
    configurations = {
        "brute_force_cpu_fp32": ("cpu", "brute_force"),
        "m5_pytorch_cpu_fp32": ("cpu", "m5_cascade_pt"),
        "brute_force_gpu_fp16": ("cuda:0", "brute_force"),
        "m5_pytorch_gpu_fp16": ("cuda:0", "m5_cascade_pt"),
        "m5_onnx_cpu_fp32": ("cpu", "m5_cascade_onnx"),
    }
    results = {}
    for name, (device, mode) in configurations.items():
        engine = EcommerceQAEngine(data_dir=args.data_dir, checkpoints_dir=args.checkpoints_dir,
                                   exports_dir=args.exports_dir, outputs_dir=args.outputs_dir,
                                   calibration=calibration, device=device, cpu_threads=args.cpu_threads)
        fn = engine.brute_force if mode == "brute_force" else lambda query: engine.answer(query, mode)
        results[name] = {"device": device, "precision": "float16" if device.startswith("cuda") else "float32",
                         **measure_latency_ms(fn, queries, warmup=10)}
        print(f"{name}: p95={results[name]['p95_ms']:.3f} ms", flush=True)
        del fn, engine
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    def ratio(first, second):
        return {metric: results[first][metric] / results[second][metric] for metric in ("p50_ms", "p95_ms")}
    existing.update({
        "latency": results,
        "speedup": {
            "onnx_vs_torch_cpu": ratio("m5_pytorch_cpu_fp32", "m5_onnx_cpu_fp32"),
            "cascade_vs_brute_cpu": ratio("brute_force_cpu_fp32", "m5_pytorch_cpu_fp32"),
            "cascade_vs_brute_gpu": ratio("brute_force_gpu_fp16", "m5_pytorch_gpu_fp16"),
            "onnx_cpu_vs_brute_gpu": ratio("brute_force_gpu_fp16", "m5_onnx_cpu_fp32"),
        },
        "protocol": {"queries": len(sampled), "query_ids": [row["id"] for row in sampled],
                     "samples_per_subset": args.samples_per_subset, "warmup": 10, "batch_size": 1,
                     "cpu_threads": args.cpu_threads, "gpu_name": torch.cuda.get_device_name(),
                     "top_k": calibration["top_k"], "end_to_end": True},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("export", "benchmark"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--checkpoints-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--exports-dir", type=Path, default=ROOT / "exports")
    parser.add_argument("--cpu-threads", type=int, default=CPU_THREADS)
    parser.add_argument("--samples-per-subset", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    output = args.outputs_dir / "onnx_benchmark.json"
    if args.stage == "export":
        args.exports_dir.mkdir(parents=True, exist_ok=True)
        validation = read_jsonl(args.data_dir / "ecom_faq/val_queries.jsonl")
        kb = read_json(args.data_dir / "ecom_faq/kb.json")
        models = {}
        for name in (M3, M4B):
            models[name] = export_and_check(name, args, validation, kb)
            gc.collect()
        existing = {"parity": models, "tolerance": TOLERANCE, "opset": 17,
                    "onnxruntime_version": ort.__version__, "onnx_providers": ort.get_available_providers()}
    else:
        existing = read_json(output)
        benchmark(args, existing)
    write_json(output, existing)


if __name__ == "__main__":
    main()

