"""Check the eight 300-DPI figures and exercise the live local FastAPI application."""

from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULT_KEYS = (
    "query", "mode", "answer", "decision", "confidence", "matched_faq_id", "matched_question",
    "category", "recall_top5", "rerank_top5", "suggestions", "latency_ms",
)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def figure_checks():
    for number in range(1, 9):
        paths = list((ROOT / "figures").glob(f"fig{number}_*.png"))
        require(len(paths) == 1, f"missing or ambiguous figure {number}")
        path = paths[0]
        with Image.open(path) as image:
            width, height = image.size
            dpi = image.info.get("dpi", (0, 0))
            require(image.format == "PNG" and width >= 1200 and path.stat().st_size > 30 * 1024
                    and all(abs(value - 300) < 1 for value in dpi), f"figure quality check failed: {path}")
            image.verify()
        print(f"[PASS] {path.name}: {width}×{height}, {path.stat().st_size / 1024:.1f} KiB, 300 DPI", flush=True)


def response_json(response):
    require(response.status_code == 200, f"HTTP {response.status_code}: {response.url} {response.text[:500]}")
    return response.json()


def check_prediction(result, query, mode):
    require(set(RESULT_KEYS) <= set(result) and result["query"] == query and result["mode"] == mode,
            f"malformed prediction for {mode}")
    require(result["decision"] in {"answer", "clarify", "reject_ood"} and isinstance(result["answer"], str)
            and result["answer"] and 0 <= result["confidence"] <= 1
            and 1 <= len(result["recall_top5"]) <= 5 and 1 <= len(result["rerank_top5"]) <= 5
            and 1 <= len(result["suggestions"]) <= 3
            and set(result["latency_ms"]) == {"total", "recall", "rerank"}
            and all(value >= 0 for value in result["latency_ms"].values()), f"invalid prediction content for {mode}")
    require((result["matched_faq_id"] is None) == (result["decision"] == "reject_ood"),
            f"decision and matched FAQ disagree for {mode}")


def format_case(name, result):
    return (f"[PASS] {name}: {result['mode']} · {result['decision']} · "
            f"{result['matched_faq_id'] or '—'} · confidence={result['confidence']:.4f}")


def api_checks():
    from fastapi.testclient import TestClient

    from app.server import COMPARE, app
    from src.data.dataset_io import read_json
    from src.data.prepare_data import write_json
    from src.pipeline.qa_engine import CASCADE_MODES, DEFAULT_MODE, MODES

    cases = read_json(ROOT / "outputs" / "case_studies.json")
    expected_by_id = {row["id"]: row["expected_faq_id"] for row in cases["noise_hits"]}
    with TestClient(app, base_url="http://127.0.0.1") as client:
        page = client.get("/")
        require(page.status_code == 200 and "智购通" in page.text
                and "检索透视" in page.text and '<script src=' not in page.text, "invalid local HTML")
        meta = response_json(client.get("/api/meta"))
        model_ids = [row["id"] for row in meta["models"] if row["available"]]
        require(meta["status"] == "ready" and model_ids == list(MODES) and len(meta["categories"]) == 8
                and meta["knowledge_base"]["total"] >= 150 and meta["compare_modes"] == list(COMPARE),
                "metadata or real model preloading failed")
        print(f"[PASS] GET / and /api/meta; {len(model_ids)} warm modes", flush=True)
        knowledge = response_json(client.get("/api/kb"))
        category = meta["categories"][0]
        selected = response_json(client.get("/api/kb", params={"category": category, "q": "发货", "limit": 3}))
        require(knowledge["total"] == meta["knowledge_base"]["total"] and selected["items"]
                and all(row["category"] == category and "发货" in " ".join(
                    row["keywords"] + [row["answer"], row["standard_question"]]) for row in selected["items"]),
                "KB browsing or combined filters are invalid")
        print(f"[PASS] GET /api/kb; combined search matched {selected['total']} FAQs", flush=True)
        questions = {group["kind"]: group["items"][0] for group in meta["quick_questions"]["groups"]}
        by_mode, scenarios = {}, {}
        canonical_question = questions["standard"]["query"]
        for mode in MODES:
            response = response_json(client.post("/api/chat", json={"query": canonical_question, "mode": mode, "top_k": 5}))
            check_prediction(response, canonical_question, mode)
            by_mode[mode] = response
            print(format_case("标准问法", response), flush=True)
        scenarios["standard"] = by_mode[DEFAULT_MODE]
        require(scenarios["standard"]["matched_question"] == canonical_question, "standard query did not match")
        for kind in ("colloquial", "typo", "ood"):
            sample = questions[kind]
            reply = response_json(client.post("/api/chat", json={"query": sample["query"], "mode": DEFAULT_MODE}))
            check_prediction(reply, sample["query"], DEFAULT_MODE)
            if kind == "ood":
                require(reply["decision"] == "reject_ood", "held-out OOD question was not rejected")
            else:
                require(reply["matched_faq_id"] == expected_by_id[sample["case_id"]], f"{kind} missed the FAQ")
            scenarios[kind] = reply
            print(format_case(kind, reply), flush=True)

        ood_query = questions["ood"]["query"]
        ood_onnx = response_json(client.post("/api/chat", json={"query": ood_query, "mode": CASCADE_MODES[1]}))
        check_prediction(ood_onnx, ood_query, CASCADE_MODES[1])
        require(ood_onnx["decision"] == "reject_ood", "ONNX backend did not reject the OOD question")
        scenarios["ood_onnx"] = ood_onnx
        print(format_case("ood_onnx", ood_onnx), flush=True)
        question = questions["confusable"]["query"]
        compared = response_json(client.post("/api/compare", json={"query": question}))
        require([row["mode"] for row in compared["results"]] == list(COMPARE) and not compared["errors"],
                "compare did not return all three backends")
        for result in compared["results"]:
            check_prediction(result, question, result["mode"])
            print(format_case("并发对比", result), flush=True)
        invalid = client.post("/api/chat", json={"query": " ", "mode": DEFAULT_MODE})
        require(invalid.status_code == 422, "empty query validation failed")
    write_json(ROOT / "outputs" / "demo_smoke_samples.json", {
        "meta": meta, "kb_filtered": selected, "chat": scenarios, "modes": by_mode, "compare": compared,
    })


def main():
    try:
        require(sys.version_info >= (3, 10), f"expected Python 3.10+, found {sys.version.split()[0]}")
        figure_checks()
        api_checks()
        print("WP4 verification passed.", flush=True)
        return 0
    except Exception as error:
        print(f"[FAIL] {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

