"""Reusable FAQ retrieval, optional cross-encoding, and calibrated decisions."""

from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter

import numpy as np
from scipy.special import expit
import torch
from transformers import AutoTokenizer

from src.data.dataset_io import read_json
from src.data.prepare_data import ROOT
from src.models.lexical_baseline import LexicalBaseline, mix_scores
from src.models.siamese_bilstm import CharacterVocabulary, SiameseBiLSTM
from src.pipeline.inference_backends import (
    CPU_THREADS, M2, M3, M4B, ONNX_FILES, EncoderBackend, load_torch_encoder, ort_session,
)


MODES = ("m0_bm25", "m1_bilstm", "m2_biencoder", "m3_biencoder_hnm", "m5_cascade_pt", "m5_cascade_onnx")
CASCADE_MODES = MODES[-2:]
BRUTE_FORCE = "m4b_bruteforce"
DEFAULT_MODE = "m5_cascade_pt"


@dataclass
class Observation:
    query: str
    mode: str
    recall_order: np.ndarray
    recall_scores: np.ndarray
    cross_logits: np.ndarray | None
    recall_ms: float
    rerank_ms: float


def ranked_scores(observation, temperature=1.0, fusion_weight=1.0):
    if observation.cross_logits is None:
        return observation.recall_order, np.clip(observation.recall_scores, 0, 1)
    cross_prob = expit(observation.cross_logits / temperature)
    source_order = observation.recall_order[:len(cross_prob)]
    if observation.mode == BRUTE_FORCE:
        scores = cross_prob
    else:
        dense = np.clip(observation.recall_scores[:len(cross_prob)], 0, 1)
        scores = fusion_weight * cross_prob + (1 - fusion_weight) * dense
    rank = np.argsort(-scores, kind="stable")
    return source_order[rank], scores[rank]


class EcommerceQAEngine:
    MODES = MODES

    def __init__(self, *, data_dir=ROOT / "data", checkpoints_dir=ROOT / "checkpoints",
                 exports_dir=ROOT / "exports", outputs_dir=ROOT / "outputs", calibration=None,
                 device=None, cpu_threads=CPU_THREADS):
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.checkpoints = Path(checkpoints_dir)
        self.exports = Path(exports_dir)
        self.outputs = Path(outputs_dir)
        self.cpu_threads = cpu_threads
        path = self.outputs / "calibration_ood.json"
        self.calibration = calibration if calibration is not None else (read_json(path) if path.is_file() else {})
        self.kb = read_json(Path(data_dir) / "ecom_faq" / "kb.json")
        self.questions = [row["standard_question"] for row in self.kb]
        self.faq_ids = [row["faq_id"] for row in self.kb]
        self.by_id = {row["faq_id"]: row for row in self.kb}
        self._models = {}
        self._vectors = {}
        self._lock = RLock()
        self._hot = [
            next(index for index, row in enumerate(self.kb) if row["category"] == category)
            for category in ("物流配送", "退换货售后", "退款与价保")
        ]

    def _encoder(self, name, use_onnx=False):
        key = (name, use_onnx)
        if key not in self._models:
            if use_onnx:
                checkpoint = self.checkpoints / name
                metadata = read_json(checkpoint / "wp2_model.json")
                tokenizer = AutoTokenizer.from_pretrained(checkpoint)
                network = ort_session(self.exports / ONNX_FILES[name], self.cpu_threads)
                device = torch.device("cpu")
            else:
                network, tokenizer, metadata = load_torch_encoder(self.checkpoints, name, self.device)
                device = self.device
            self._models[key] = EncoderBackend(tokenizer, metadata["max_length"], metadata["num_params"],
                                                device, network, use_onnx)
        return self._models[key]

    def _lexical(self):
        if "lexical" not in self._models:
            self._models["lexical"] = (LexicalBaseline(self.questions),
                                       read_json(self.outputs / "m0_bm25_tfidf.json")["alpha"])
        return self._models["lexical"]

    @torch.inference_mode()
    def _m1_encode(self, texts):
        if "m1" not in self._models:
            vocab = CharacterVocabulary(**read_json(self.outputs / "m1_vocab.json"))
            bundle = torch.load(self.checkpoints / "m1_siamese_bilstm.pt", map_location="cpu", weights_only=True)
            model = SiameseBiLSTM(**bundle["model_config"])
            model.load_state_dict(bundle["model_state_dict"], strict=True)
            model.to(self.device).eval()
            if self.device.type == "cuda":
                model.half()
            self._models["m1"] = (model, vocab)
        model, vocab = self._models["m1"]
        inputs = torch.tensor([vocab.encode(text) for text in texts], dtype=torch.long, device=self.device)
        return model.encode_sentences(inputs, normalize=True).cpu().numpy()

    def _dense(self, name, use_onnx=False):
        if name == "m1":
            encode = self._m1_encode
        else:
            encode = self._encoder(name, use_onnx)
        key = name, use_onnx
        if key not in self._vectors:
            self._vectors[key] = np.concatenate([encode(self.questions[i:i+64])
                                                  for i in range(0, len(self.questions), 64)])
        return encode, self._vectors[key]

    def warm(self, mode):
        with self._lock:
            if mode == MODES[0]:
                self._lexical()
            elif mode == MODES[1]:
                self._dense("m1")
            elif mode in (MODES[2], MODES[3], *CASCADE_MODES):
                self._dense(M2 if mode == MODES[2] else M3, mode == CASCADE_MODES[1])
                if mode in CASCADE_MODES:
                    self._encoder(M4B, mode == CASCADE_MODES[1])
            elif mode == BRUTE_FORCE:
                self._encoder(M4B)
            else:
                raise ValueError(f"unknown QA mode: {mode}")

    def parameter_count(self, mode):
        self.warm(mode)
        if mode == MODES[0]:
            return 0
        if mode == MODES[1]:
            return sum(item.numel() for item in self._models["m1"][0].parameters())
        if mode == BRUTE_FORCE:
            return self._encoder(M4B).num_params
        name = M2 if mode == MODES[2] else M3
        use_onnx = mode == CASCADE_MODES[1]
        count = self._encoder(name, use_onnx).num_params
        return count + self._encoder(M4B, use_onnx).num_params if mode in CASCADE_MODES else count

    def _cross(self, query, candidates, use_onnx=False):
        sentences = [self.questions[index] for index in candidates]
        logits = self._encoder(M4B, use_onnx)([query] * len(sentences), sentences)
        return logits[:, 1] - logits[:, 0]

    def observe(self, query, mode=DEFAULT_MODE, top_k=None):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")
        self.warm(mode)
        k = self.calibration.get("top_k", 5) if top_k is None else top_k
        if type(k) is not int or not 1 <= k <= len(self.kb):
            raise ValueError(f"top_k must be an integer between 1 and {len(self.kb)}")
        start = perf_counter()
        if mode == BRUTE_FORCE:
            candidates = np.arange(len(self.kb))
            logits = self._cross(query, candidates)
            return Observation(query, mode, candidates, expit(logits), logits, 0.0,
                               (perf_counter() - start) * 1000)
        if mode == MODES[0]:
            lexical, alpha = self._lexical()
            scores = mix_scores(*lexical.query_components(query), alpha)
        else:
            name = "m1" if mode == MODES[1] else M2 if mode == MODES[2] else M3
            encode, matrix = self._dense(name, mode == CASCADE_MODES[1])
            scores = np.einsum("ij,j->i", matrix, encode([query])[0])
        order = np.argsort(-scores, kind="stable")[:max(k, 5)]
        split = perf_counter()
        cross = self._cross(query, order[:k], mode == CASCADE_MODES[1]) if mode in CASCADE_MODES else None
        return Observation(query, mode, order, scores[order], cross, (split - start) * 1000,
                           (perf_counter() - split) * 1000 if cross is not None else 0.0)

    def _item(self, index, score=None):
        row = self.kb[index]
        value = {key: row[key] for key in ("faq_id", "standard_question", "category")}
        if score is not None:
            value["score"] = float(score)
        return value

    def present(self, obs, *, start=None):
        if start is None:
            start = perf_counter() - (obs.recall_ms + obs.rerank_ms) / 1000
        policy = self.calibration.get("policies", {}).get(obs.mode)
        if policy is None:
            raise ValueError(f"missing calibrated decision policy for {obs.mode}")
        temperature = self.calibration["temperature"] if obs.mode in CASCADE_MODES else 1.0
        fusion_weight = self.calibration["fusion_weight"] if obs.mode in CASCADE_MODES else 1.0
        ranked, scores = ranked_scores(obs, temperature, fusion_weight)
        confidence = float(scores[0])
        decision = ("reject_ood" if confidence < policy["t_reject"] else
                    "clarify" if confidence < policy["t_clarify"] else "answer")
        best = self.kb[ranked[0]]
        if decision == "reject_ood":
            match = {}
            answer = "这个问题超出购物客服的服务范围。您可以转人工客服，或从下方常见问题中选择。"
            suggestions = [self._item(index) for index in self._hot]
        else:
            match = best
            answer = best["answer"]
            if decision == "clarify":
                answer = f"您想问的是「{best['standard_question']}」吗？{answer}"
            suggestions = [self._item(index, score) for index, score in zip(ranked[:3], scores[:3])]
        recall_order = ranked if obs.mode == BRUTE_FORCE else obs.recall_order
        recall_scores = scores if obs.mode == BRUTE_FORCE else obs.recall_scores
        ranked_items = [self._item(index, score) for index, score in zip(ranked[:5], scores[:5])]
        return {
            "query": obs.query, "mode": obs.mode, "decision": decision, "confidence": confidence,
            "matched_faq_id": match.get("faq_id"), "matched_question": match.get("standard_question"),
            "category": match.get("category"), "answer": answer,
            "recall_top5": [self._item(index, score) for index, score in zip(recall_order[:5], recall_scores[:5])],
            "rerank_top5": ranked_items, "suggestions": suggestions,
            "latency_ms": {"total": (perf_counter() - start) * 1000,
                           "recall": obs.recall_ms, "rerank": obs.rerank_ms},
        }

    def answer(self, query, mode=DEFAULT_MODE, top_k=None):
        if mode not in MODES:
            raise ValueError(f"unknown QA mode: {mode}")
        start = perf_counter()
        return self.present(self.observe(query, mode, top_k), start=start)

    def brute_force(self, query):
        start = perf_counter()
        return self.present(self.observe(query, BRUTE_FORCE), start=start)

