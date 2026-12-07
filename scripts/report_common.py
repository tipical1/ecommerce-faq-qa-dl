"""Validated local student metadata and shared report destinations."""

import json
from pathlib import Path
import re
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
META_PATH = REPORT / "student_meta.json"
MARKDOWN = REPORT / "大作业报告.md"
PDF = REPORT / "大作业报告.pdf"
PREVIEWS = REPORT / "preview_pages"
PLACEHOLDERS = {
    "student_id": "请填写学号",
    "student_name": "请填写姓名",
    "git_url": "https://github.com/your-username/ecommerce-faq-qa-dl",
}
DEFAULT_META = {
    "student_id": PLACEHOLDERS["student_id"],
    "student_name": PLACEHOLDERS["student_name"],
    "course": "深度学习实践",
    "topic": "简易购物自动问答系统",
    "git_url": PLACEHOLDERS["git_url"],
    "date": "2026年12月7日",
}


def student_meta(create=False):
    if create:
        REPORT.mkdir(parents=True, exist_ok=True)
        try:
            with META_PATH.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(DEFAULT_META, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
        except FileExistsError:
            pass

    with META_PATH.open(encoding="utf-8") as stream:
        raw = json.load(stream)
    meta = {}
    for field in DEFAULT_META:
        value = raw.get(field)
        if not isinstance(value, str) or not value.strip() or len(value) > 300 or not value.isprintable():
            raise ValueError(f"invalid student_meta.json field: {field}")
        meta[field] = value.strip()
    for field in ("student_id", "student_name", "topic"):
        if re.search(r'[<>:"/\\|?*]', meta[field]) or meta[field].endswith("."):
            raise ValueError(f"{field} contains an invalid Windows filename character")
    if len("".join(meta[field] for field in ("student_id", "student_name", "topic"))) > 130:
        raise ValueError("submission filename is too long")
    address = urlsplit(meta["git_url"])
    if address.scheme not in {"https", "http"} or not address.hostname or address.username or address.password:
        raise ValueError("git_url must be an HTTP(S) repository URL without credentials")
    return meta


def submission_pdf(meta):
    name = "".join(meta[field] for field in ("student_id", "student_name", "topic"))
    return REPORT / f"{name}.pdf"

