"""Verify the WP5 report, rendered pages, repository links and Git asset limits."""

from collections import Counter
import hashlib
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

from PIL import Image
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.export_pdf import render_previews
from scripts.report_common import MARKDOWN, PDF, PLACEHOLDERS, PREVIEWS, student_meta, submission_pdf


FORBIDDEN = re.compile(r"\b(?:NaN|None)\b|□□|\ufffd|\{\{[^}]+\}\}|\$\{[^}]+\}|"
                       r"\{(?:student_id|student_name|git_url|topic|course|date)\}|\bTODO\b")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def nonempty(path):
    require(path.is_file() and path.stat().st_size > 0, f"missing or empty: {path}")
    return path


def digest(file):
    checksum = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            checksum.update(block)
    return checksum.hexdigest()


def verify_pdf(markdown, meta):
    target = nonempty(submission_pdf(meta))
    nonempty(PDF)
    require(digest(PDF) == digest(target), "the submission copy differs from the main PDF")
    expected_assets = sorted((ROOT / "figures").glob("fig[1-8]_*.png"))
    require(len(expected_assets) == 8 and {path.name[3] for path in expected_assets} == set("12345678"),
            "missing or ambiguous report figure")
    sizes = Counter()
    for path in expected_assets:
        require(f"../figures/{path.name}" in markdown, f"missing Markdown figure {path.name}")
        with Image.open(path) as img:
            sizes[img.size] += 1
    for label in ("摘要", "选题背景", "数据集", "模型结构", "实验设置", "消融实验", "误差分析", "部署", "参考文献"):
        require(label in markdown, f"missing report section {label}")
    missing = []
    for field, placeholder in PLACEHOLDERS.items():
        require(meta[field] in markdown, f"Markdown cover does not reflect {field}; rerun build_report.py")
        if meta[field] == placeholder:
            missing.append(field)

    with pymupdf.open(PDF) as document:
        require(document.page_count >= 10, f"report has only {document.page_count} pages")
        texts, images, font_xrefs = [], Counter(), set()
        cover_links = {link.get("uri") for link in document[0].get_links()}
        require(meta["git_url"] in cover_links, "missing clickable repository link on the cover")
        for page in document:
            text = page.get_text()
            texts.append(text)
            require(len(re.findall(r"[\u4e00-\u9fff]", text)) >= 25 or page.get_images(),
                    f"page {page.number + 1} looks empty")
            for image in page.get_image_info():
                bounds = pymupdf.Rect(image["bbox"])
                require(page.rect.contains(bounds), f"an image is clipped on page {page.number + 1}")
                images[(image["width"], image["height"])] += 1
            for (xref, *_) in page.get_fonts():
                if xref and xref not in font_xrefs and "yahei" in document.extract_font(xref)[0].lower():
                    require(document.extract_font(xref)[3], "Microsoft YaHei font is not embedded")
                    font_xrefs.add(xref)
        require(len(font_xrefs) >= 2, "expected embedded normal and bold Microsoft YaHei")
        require(images == sizes, f"the eight original-resolution figures were not embedded: {images}")
        text = "\n".join(texts)
        require(len(re.findall(r"[\u4e00-\u9fff]", text)) > 2000, "insufficient extractable Chinese text")
        require(not FORBIDDEN.search(text) and not FORBIDDEN.search(markdown), "text contains corruption or placeholders")
        for field in ("student_id", "student_name"):
            require(meta[field] in texts[0], f"incorrect {field} in PDF cover")
        for field, placeholder in PLACEHOLDERS.items():
            if field != "git_url":
                require(placeholder not in "\n".join(texts[1:]), f"student placeholder outside cover: {field}")
            else:
                require(not any("your-username" in page for page in texts[1:]), "Git placeholder outside PDF cover")
        count = document.page_count

    rendered = render_previews(PDF, PREVIEWS)
    require(rendered == count and len(list(PREVIEWS.glob("page-*.png"))) == count,
            "preview count does not match PDF pages")
    print(f"[PASS] Reports: {count} pages, 8 original-resolution figures, embedded fonts and extractable Chinese")
    print(f"[PASS] Matching submission copy and {count} rendered previews")
    for field in missing:
        print(f"[ACTION REQUIRED] report/student_meta.json: {field}")
    return count


def regular_large_files():
    def is_link(path):
        info = path.lstat()
        return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0)
                                                 & stat.FILE_ATTRIBUTE_REPARSE_POINT)

    files = []
    for directory, subdirs, names in os.walk(ROOT, followlinks=False):
        parent = Path(directory)
        subdirs[:] = [name for name in subdirs if name != ".git" and not is_link(parent / name)]
        for name in names:
            path = parent / name
            if not is_link(path) and path.stat().st_size > 50_000_000:
                files.append(path.relative_to(ROOT).as_posix())
    return sorted(files)


def git_output(args, input_bytes=None, accepted=(0,)):
    result = subprocess.run(["git", "-C", str(ROOT), *args], input=input_bytes, capture_output=True)
    require(result.returncode in accepted, result.stderr.decode("utf-8", errors="replace") or "Git check failed")
    return {item for item in result.stdout.decode("utf-8").split("\0") if item}


def verify_git():
    nonempty(ROOT / ".gitignore")
    files = regular_large_files()
    if files:
        request = ("\0".join(files) + "\0").encode("utf-8")
        ignored = git_output(["check-ignore", "--no-index", "--stdin", "-z"], request, (0, 1))
        tracked = git_output(["ls-files", "-z"])
        require(set(files) <= ignored, f"large files not ignored: {sorted(set(files) - ignored)}")
        require(not set(files) & tracked, f"large files already tracked: {sorted(set(files) & tracked)}")
    print(f"[PASS] {len(files)} files over 50 MB are Git-ignored and untracked")


def main():
    try:
        require(sys.version_info >= (3, 10), f"expected Python 3.10+, found {sys.version.split()[0]}")
        meta = student_meta()
        markdown = nonempty(MARKDOWN).read_text(encoding="utf-8")
        readme = nonempty(ROOT / "README.md").read_text(encoding="utf-8")
        require(all(token in readme for token in ("fig1_system_architecture.png", "## 最终结果",
                                                  "scripts/reproduce.ps1", "scripts/run_demo.ps1")),
                "README is missing the architecture, results or one-command entry points")
        verify_pdf(markdown, meta)
        verify_git()
        print("[PASS] README architecture, results and reproduction commands")
        print("WP5 verification passed.")
        return 0
    except Exception as error:
        print(f"[FAIL] {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

