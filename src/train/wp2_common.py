"""Backbone loading, token batches and shared training/validation for WP2."""

from collections import defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path
import random
from time import perf_counter

from huggingface_hub import snapshot_download
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from src.data.dataset_io import read_json, read_jsonl
from src.data.prepare_data import ROOT, write_json
from src.eval.metrics import binary_metrics, faq_metrics, macro_f1, retrieval_metrics, search_f1_threshold


SEED = 42
BACKBONES = ("hfl/chinese-macbert-base", "bert-base-chinese")
KNOWN_WEIGHTS = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "vocab.txt", "added_tokens.json")
DEVICE = torch.device("cuda:0")


def seed_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("WP2 requires CUDA")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("high")


def load_backbone(selected=None):
    """Use safetensors compatible with the existing CUDA Torch installation."""
    failures = []
    for model_id in (selected,) if selected else BACKBONES:
        try:
            snapshot = Path(snapshot_download(model_id, allow_patterns=list(KNOWN_WEIGHTS)))
            if not (snapshot / "model.safetensors").is_file():
                raise FileNotFoundError("repository has no model.safetensors for the fixed Torch 2.5.1 environment")
            encoder = AutoModel.from_pretrained(snapshot, use_safetensors=True, add_pooling_layer=False)
            tokenizer = AutoTokenizer.from_pretrained(snapshot)
        except (OSError, RuntimeError, ValueError) as error:
            failures.append({"backbone": model_id, "reason": str(error)})
            print(f"Backbone unavailable: {model_id}: {error}", flush=True)
            continue
        source = {"backbone": model_id, "backbone_revision": snapshot.name, "fallback_failures": failures}
        print(f"Backbone: {model_id} ({snapshot.name})", flush=True)
        return encoder, tokenizer, source
    raise RuntimeError(f"No compatible backbone: {failures}")


def setup_trainable_layers(model, layers):
    """Fine-tune the upper BERT blocks with the embedding/lower blocks fixed."""
    blocks = model.encoder.encoder.layer
    if not 1 <= layers <= len(blocks):
        raise ValueError(f"trainable layers must be in [1, {len(blocks)}]")
    model.encoder.requires_grad_(False)
    model.encoder.embeddings.half()
    for block in blocks[:-layers]:
        block.half()
    for block in blocks[-layers:]:
        block.requires_grad_(True)
    return model.to(DEVICE)


def set_train_mode(model, layers):
    model.train()
    model.encoder.embeddings.eval()
    for block in model.encoder.encoder.layer[:-layers]:
        block.eval()


def finish_save(checkpoint, model, tokenizer, metadata):
    checkpoint.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    torch.save({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
                if not name.startswith("encoder.")}, checkpoint / "head.pt")
    write_json(checkpoint / "wp2_model.json", metadata)


def restore_checkpoint(checkpoint, model_factory, *, device=DEVICE, fp16=True):
    metadata = read_json(checkpoint / "wp2_model.json")
    encoder = AutoModel.from_pretrained(checkpoint, use_safetensors=True, add_pooling_layer=False)
    model = model_factory(encoder, **metadata["model_options"])
    state = torch.load(checkpoint / "head.pt", map_location="cpu", weights_only=True)
    expected = {name for name in model.state_dict() if not name.startswith("encoder.")}
    if set(state) != expected:
        raise ValueError(f"Invalid WP2 head keys in {checkpoint}")
    model.load_state_dict(state, strict=False)
    if fp16:
        model.encoder.embeddings.half()
        for block in model.encoder.encoder.layer[:-metadata["trainable_transformer_layers"]]:
            block.half()
    model.to(device).eval().requires_grad_(False)
    return model, AutoTokenizer.from_pretrained(checkpoint), metadata


class TokenBank:
    def __init__(self, tokenizer, texts, max_length, other=None):
        encoded = tokenizer(list(texts), text_pair=None if other is None else list(other), padding="max_length",
                            max_length=max_length, truncation=True, return_tensors="pt",
                            return_token_type_ids=True)
        self.inputs = {key: value.to(DEVICE) for key, value in encoded.items()}
        self.lengths = encoded["attention_mask"].sum(dim=1).numpy()
        self.max_length = max_length

    def batch(self, indices, width=None):
        host_ids = np.asarray(indices, dtype=np.int64)
        if width is None:
            width = padded_width(self.lengths[host_ids].max(), self.max_length)
        device_ids = torch.as_tensor(host_ids, device=DEVICE)
        return {key: value[device_ids, :width].contiguous() for key, value in self.inputs.items()}


def padded_width(length, max_length):
    return min(max_length, int((length + 7) // 8) * 8)


def length_batches(lengths, batch_size, max_length, rng=None):
    groups = defaultdict(list)
    for index, length in enumerate(lengths):
        groups[padded_width(length, max_length)].append(index)
    batches = []
    for width, indices in sorted(groups.items()):
        if rng is not None:
            rng.shuffle(indices)
        batches.extend((np.asarray(indices[start:start + batch_size]), width)
                       for start in range(0, len(indices), batch_size))
    if rng is not None:
        rng.shuffle(batches)
    return batches


@dataclass
class Datasets:
    af_train: list
    af_val: list
    af_test: list
    faq_train: list
    faq_val: list
    faq_test: list
    kb: list

    @classmethod
    def load(cls, data):
        afqmc, faq = data / "afqmc", data / "ecom_faq"
        return cls(*(read_jsonl(afqmc / f"{split}.jsonl") for split in ("train", "val", "test")),
                   read_jsonl(faq / "train_pairs.jsonl"),
                   *([row for row in read_jsonl(faq / f"{split}_queries.jsonl") if not row["is_ood"]]
                     for split in ("val", "test")), read_json(faq / "kb.json"))


def optimizer_setup(model, lr, steps):
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=.01,
                                  fused=True)
    warmup = max(1, round(steps * .1))

    def rate(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return float((1 + np.cos(np.pi * min(progress, 1))) / 2)

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, rate), torch.amp.GradScaler("cuda")


def update_step(loss, model, optimizer, schedule, scaler):
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() >= previous_scale:
        schedule.step()


def write_history(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_epochs(model, args, train_epoch, validate, history_file):
    history, best_model, best_score = [], None, -1.0
    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = perf_counter()
        set_train_mode(model, args.trainable_layers)
        train_loss = train_epoch(epoch)
        model.eval()
        val_loss, val_f1, val_recall = validate()
        score = (val_f1 + val_recall) / 2
        if not np.isfinite([train_loss, val_loss, val_f1, val_recall]).all():
            raise ValueError(f"nonfinite training or validation metric in epoch {epoch}")
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_model = {name: value.detach().cpu().clone() for name, value in model.named_parameters()
                          if value.requires_grad}
        row = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_f1=val_f1,
                   val_recall_at_1=val_recall, selection_score=score, epoch_time_sec=perf_counter()-epoch_start)
        history.append(row)
        write_history(args.outputs_dir / history_file, history)
        print(f"epoch {epoch}: loss={train_loss:.5f} val_loss={val_loss:.5f} val_f1={val_f1:.4f} "
              f"val_R@1={val_recall:.4f} ({row['epoch_time_sec']:.1f}s)", flush=True)
    elapsed = perf_counter() - start
    model.load_state_dict(best_model, strict=False)
    return {"seed": SEED, "device": str(DEVICE), "gpu_name": torch.cuda.get_device_name(DEVICE),
            "torch_version": str(torch.__version__), "amp_dtype": "float16", "epochs": args.epochs,
            "best_epoch": best_epoch, "train_time_sec": elapsed, "batch_size": args.batch_size, "lr": args.lr,
            "trainable_transformer_layers": args.trainable_layers,
            "num_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "selection": "mean(AFQMC val Macro-F1 at 0.5, FAQ validation Recall@1)"}


def pair_report(val, test):
    labels_val, scores_val, _ = val
    labels, scores, loss = test
    threshold, score = search_f1_threshold(labels_val, scores_val)
    return {"count": len(labels), "loss": loss, "threshold": threshold, "val_macro_f1": score,
            **binary_metrics(labels, scores, threshold)}


def faq_report(rows, rankings):
    return faq_metrics(rows, rankings)


def validation_values(val_pairs, val_queries, rankings):
    labels, scores, loss = val_pairs
    recall = retrieval_metrics(rankings, [row["faq_id"] for row in val_queries])["recall_at_1"]
    return loss, macro_f1(labels, scores >= 0.5), recall


def add_common_args(parser, *, batch, length):
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--checkpoints-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--batch-size", type=int, default=batch)
    parser.add_argument("--max-length", type=int, default=length)
    parser.add_argument("--trainable-layers", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2.5e-5)

