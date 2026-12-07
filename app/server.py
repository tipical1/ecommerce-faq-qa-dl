"""Local FastAPI front end for the six WP3 inference modes."""

import asyncio
from collections import Counter
from contextlib import asynccontextmanager
import logging
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints
from starlette.concurrency import run_in_threadpool
import torch

from src.data.dataset_io import read_json
from src.data.prepare_data import ROOT
from src.data.text_utils import normalized_key
from src.pipeline.inference_backends import CPU_THREADS
from src.pipeline.qa_engine import DEFAULT_MODE, MODES, EcommerceQAEngine


TITLE = "智购通 · 电商客服 FAQ 智能问答系统"
LABELS = dict(zip(MODES, (
    "M0 · BM25 / TF-IDF", "M1 · BiLSTM-Attention", "M2 · Bi-Encoder",
    "M3 · 难负样本双塔", "M5 · 两阶段级联 PyTorch", "M5 · 两阶段级联 ONNX",
), strict=True))
COMPARE = ("m0_bm25", "m3_biencoder_hnm", "m5_cascade_onnx")
MODE = Literal["m0_bm25", "m1_bilstm", "m2_biencoder", "m3_biencoder_hnm",
               "m5_cascade_pt", "m5_cascade_onnx"]
logger = logging.getLogger(__name__)


class ChatInput(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
    mode: MODE = DEFAULT_MODE
    top_k: int = Field(default=5, ge=1, le=10, strict=True)


def examples(engine):
    cases = read_json(ROOT / "outputs" / "case_studies.json")
    first_questions = {}
    for row in engine.kb:
        first_questions.setdefault(row["category"], row["standard_question"])

    def sample(case, label):
        return {"label": label, "query": case["query"], "case_id": case["id"]}

    noise = {key: [record for record in cases["noise_hits"] if record["subset"] == key]
             for key in ("colloquial", "typo")}
    return {
        "categories": [{"label": key, "query": value} for key, value in first_questions.items()],
        "groups": [
            {"label": "标准问法", "kind": "standard", "items": [
                {"label": "查发货时间", "query": first_questions["物流配送"]},
                {"label": "申请开票", "query": first_questions["发票与账单"]},
            ]},
            {"label": "口语改写", "kind": "colloquial",
             "items": [sample(case, "口语咨询") for case in noise["colloquial"][:1]]},
            {"label": "错别字容错", "kind": "typo",
             "items": [sample(case, "错别字咨询") for case in noise["typo"][:1]]},
            {"label": "易混淆对比", "kind": "confusable",
             "items": [sample(cases["rerank_corrections"][0], "查看排序变化")]},
            {"label": "OOD 拒识测试", "kind": "ood",
             "items": [sample(min(cases["ood_rejections"], key=lambda case: case["m5_confidence"]), "域外问题")]},
        ],
    }


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(CPU_THREADS)
    engine = EcommerceQAEngine()
    unavailable = set()
    for mode in MODES:
        try:
            engine.warm(mode)
        except Exception:
            unavailable.add(mode)
            logger.exception("Unable to warm mode %s", mode)
    app.state.engine = engine
    app.state.unavailable = unavailable
    app.state.examples = examples(engine)
    yield


app = FastAPI(title=TITLE, lifespan=lifespan, docs_url=None, redoc_url=None)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html", media_type="text/html; charset=utf-8")


@app.get("/api/meta")
def meta(request: Request):
    engine, unavailable = request.app.state.engine, request.app.state.unavailable
    counts = Counter(row["category"] for row in engine.kb)
    models = [
        {"id": mode, "label": LABELS[mode], "available": mode not in unavailable,
         "thresholds": {name: engine.calibration["policies"][mode][name] for name in ("t_reject", "t_clarify")}}
        for mode in MODES
    ]
    default_mode = next((mode for mode in (DEFAULT_MODE, *MODES) if mode not in unavailable), None)
    return {
        "title": TITLE, "status": "ready" if not unavailable else "degraded", "models": models,
        "default_mode": default_mode, "default_top_k": engine.calibration["top_k"], "device": str(engine.device),
        "knowledge_base": {"total": len(engine.kb), "category_counts": dict(counts)},
        "categories": list(counts), "quick_questions": request.app.state.examples, "compare_modes": list(COMPARE),
    }


@app.get("/api/kb")
def knowledge_base(request: Request, q: Annotated[str, Query(max_length=100)] = "",
                   category: Annotated[str, Query(max_length=32)] = "",
                   offset: Annotated[int, Query(ge=0)] = 0,
                   limit: Annotated[int, Query(ge=1, le=100)] = 24):
    engine = request.app.state.engine
    key = normalized_key(q)
    rows = []
    for row in engine.kb:
        if category and category != row["category"]:
            continue
        searchable = " ".join((row["standard_question"], row["answer"], *row["keywords"]))
        if not key or key in normalized_key(searchable):
            rows.append(row)
    return {"total": len(rows), "offset": offset, "limit": limit, "items": rows[offset:offset + limit]}


def infer(request, payload, mode):
    if mode in request.app.state.unavailable:
        raise HTTPException(503, detail=f"{LABELS[mode]} 暂时不可用")
    try:
        return request.app.state.engine.answer(payload.query, mode=mode, top_k=payload.top_k)
    except Exception as error:
        logger.exception("Inference failed for mode %s", mode)
        raise HTTPException(503, detail=f"{LABELS[mode]} 推理失败，请重试或切换模型") from error


@app.post("/api/chat")
async def chat(payload: ChatInput, request: Request):
    return await run_in_threadpool(infer, request, payload, payload.mode)


@app.post("/api/compare")
async def compare(payload: ChatInput, request: Request):
    results = await asyncio.gather(
        *(run_in_threadpool(infer, request, payload, mode) for mode in COMPARE), return_exceptions=True,
    )
    successes, errors = [], []
    for mode, result in zip(COMPARE, results, strict=True):
        if isinstance(result, HTTPException):
            errors.append({"mode": mode, "detail": result.detail})
        elif isinstance(result, Exception):
            errors.append({"mode": mode, "detail": "推理失败，请重试"})
        else:
            successes.append(result)
    if not successes:
        raise HTTPException(503, detail=errors)
    return {"query": payload.query, "results": successes, "errors": errors}

