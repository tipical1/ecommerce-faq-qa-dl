"""Render the generated Markdown as an A4 Chinese PDF and page thumbnails."""

from html import escape
from pathlib import Path
import re
import shutil
import sys

from PIL import Image as PillowImage
import pymupdf
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, LongTable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, TableStyle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report_common import MARKDOWN, PDF, PREVIEWS, REPORT, student_meta, submission_pdf


WIDTH, HEIGHT = A4
LEFT, RIGHT = 46, 46
BODY_WIDTH = WIDTH - LEFT - RIGHT - 12
DARK = "#152E43"
TEAL = "#16766D"
TEXT = "#233546"
MUTED = "#51697C"
LINE = "#CFDEE5"
SOFT = "#F2F7F8"
BOLD = "YaHei-Bold"
FONT = "YaHei"
COVER_END = "<!-- cover-end -->"
PAGEBREAK = "<!-- pagebreak -->"

TOKEN = re.compile(r"(\[[^\[\]\n]+\]\(https?://[^\s)]+\)|\*\*[^*\n]+\*\*|\x60[^\x60\n]+\x60)")
LINK = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
IMAGE = re.compile(r"!\[([^\]]+)\]\(([^)]+)\)")
LIST = re.compile(r"^(?:-\s+|\d+\.\s+)")


def font_styles():
    windows = Path("C:/Windows/Fonts")
    for name, file in ((FONT, "msyh.ttc"), (BOLD, "msyhbd.ttc")):
        pdfmetrics.registerFont(TTFont(name, str(windows / file), subfontIndex=0))
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=BOLD, italic=FONT, boldItalic=BOLD)
    body = ParagraphStyle("MainText", fontName=FONT, fontSize=10.1, leading=18.0, textColor=colors.HexColor(TEXT),
                          wordWrap="CJK", spaceAfter=7, allowWidows=0, allowOrphans=0)
    heading = ParagraphStyle("MainHeading", parent=body, fontName=BOLD, fontSize=17.3, leading=25,
                             textColor=colors.HexColor(DARK), spaceAfter=12, spaceBefore=4, keepWithNext=True)
    sub = ParagraphStyle("Subheading", parent=heading, fontSize=13.5, leading=20, spaceBefore=5,
                         textColor=colors.HexColor(TEAL), spaceAfter=8)
    bullet = ParagraphStyle("ListText", parent=body, leftIndent=13, firstLineIndent=-10, spaceAfter=5)
    cell = ParagraphStyle("Cell", parent=body, fontSize=9.0, leading=14.0, spaceAfter=0)
    headcell = ParagraphStyle("HeaderCell", parent=cell, fontName=BOLD, textColor=colors.white)
    caption = ParagraphStyle("Caption", parent=body, fontSize=8.6, leading=13.5, alignment=TA_CENTER,
                             textColor=colors.HexColor(MUTED), spaceBefore=6, spaceAfter=9)
    return dict(body=body, heading=heading, sub=sub, bullet=bullet, cell=cell, headcell=headcell, caption=caption)


def inline(text):
    text = text.translate(str.maketrans({"–": "-", "—": "-", "‑": "-"}))
    parts = []
    for index, part in enumerate(TOKEN.split(text)):
        if index % 2 == 0:
            parts.append(escape(part))
        elif part.startswith("**"):
            parts.append(f"<b>{escape(part[2:-2])}</b>")
        elif part.startswith(chr(96)):
            parts.append(f'<font color="{TEAL}">{escape(part[1:-1])}</font>')
        else:
            label, address = LINK.fullmatch(part).groups()
            parts.append(f'<link href="{escape(address, quote=True)}" color="{TEAL}">{escape(label)}</link>')
    return "".join(parts)


def draw_header(canvas, doc, meta):
    canvas.saveState()
    if doc.page == 1:
        canvas.setFillColor(colors.HexColor(DARK))
        canvas.rect(0, HEIGHT - 322, WIDTH, 322, stroke=0, fill=1)
        canvas.setFillColor(colors.HexColor("#2CA192"))
        canvas.rect(LEFT, HEIGHT - 146, 44, 3.5, stroke=0, fill=1)
        canvas.setFillColor(colors.HexColor("#CBE7E9"))
        canvas.setFont(FONT, 11)
        canvas.drawString(LEFT, HEIGHT - 101, f"{meta['course']}  /  课程项目报告")
        title_style = ParagraphStyle("CoverTitle", fontName=BOLD, fontSize=31, leading=44,
                                     textColor=colors.white, wordWrap="CJK")
        title = Paragraph(escape(meta["topic"]), title_style)
        _, th = title.wrap(BODY_WIDTH, 127)
        title.drawOn(canvas, LEFT, HEIGHT - 158 - th)
        canvas.setFont(FONT, 12)
        canvas.setFillColor(colors.HexColor("#CBE7E9"))
        canvas.drawString(LEFT, HEIGHT - 261, "两阶段 FAQ 检索  /  置信度校准  /  ONNX 推理")

        card_y = HEIGHT - 540
        canvas.setFillColor(colors.HexColor(SOFT))
        canvas.roundRect(LEFT, card_y, WIDTH - LEFT - RIGHT, 146, 12, fill=1, stroke=0)
        for y, label, value in (
            (card_y + 110, "姓名", meta["student_name"]), (card_y + 80, "学号", meta["student_id"]),
            (card_y + 50, "报告日期", meta["date"]),
        ):
            canvas.setFont(FONT, 10)
            canvas.setFillColor(colors.HexColor(MUTED))
            canvas.drawString(LEFT + 18, y, label)
            canvas.setFont(BOLD, 11)
            canvas.setFillColor(colors.HexColor(TEXT))
            canvas.drawString(LEFT + 98, y, value)
        canvas.setFont(FONT, 10)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawString(LEFT + 18, card_y + 20, "代码仓库")
        link_style = ParagraphStyle("CoverLink", fontName=FONT, fontSize=9.7, leading=12, wordWrap="CJK")
        url = meta["git_url"]
        link = Paragraph(f'<link href="{escape(url, quote=True)}" color="{TEAL}">{escape(url)}</link>', link_style)
        _, height = link.wrap(BODY_WIDTH - 105, 44)
        link.drawOn(canvas, LEFT + 98, card_y + 30 - height)
    else:
        canvas.setFont(FONT, 8.4)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawString(LEFT, HEIGHT - 34, meta["course"])
        canvas.drawRightString(WIDTH - RIGHT, HEIGHT - 34, meta["topic"])
        canvas.setStrokeColor(colors.HexColor(LINE))
        canvas.line(LEFT, HEIGHT - 42, WIDTH - RIGHT, HEIGHT - 42)
    canvas.setStrokeColor(colors.HexColor(LINE))
    canvas.line(LEFT, 42, WIDTH - RIGHT, 42)
    canvas.setFont(FONT, 8.5)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawString(LEFT, 27, "中文电商客服 FAQ  |  项目报告")
    canvas.drawRightString(WIDTH - RIGHT, 27, f"{doc.page:02d}")
    canvas.restoreState()


def make_table(lines, styles):
    rows = [[value.strip() for value in line.strip().strip("|").split("|")] for line in lines]
    headers = rows[0]
    if len(rows) < 2 or any(len(row) != len(headers) for row in rows):
        raise ValueError(f"malformed Markdown table: {headers}")
    cols = len(headers)
    if cols == 2:
        widths = [.29, .71]
    elif cols == 3:
        widths = [.46, .27, .27]
    elif cols == 4:
        widths = [.49, .17, .17, .17] if headers[0] == "后端与搜索范围" else [.145, .29, .275, .29]
    elif headers[0] == "训练模型":
        widths = [.105, .092, .12, .084, .103, .12, .20, .176]
    elif cols >= 6:
        widths = [.215] + [.785 / (cols - 1)] * (cols - 1)
    else:
        widths = [1 / cols] * cols
    cells = [[Paragraph(inline(value), styles["headcell"] if row_index == 0 else styles["cell"])
              for value in row] for row_index, row in enumerate([headers, *rows[2:]])]
    block = LongTable(cells, colWidths=[BODY_WIDTH * value for value in widths],
                      repeatRows=1, hAlign="LEFT", splitByRow=True, spaceBefore=3, spaceAfter=10)
    block.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(DARK)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(SOFT)]),
        ("LINEBELOW", (0, 1), (-1, -1), .35, colors.HexColor(LINE)),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return block


def make_image(relative):
    asset = (REPORT / relative).resolve()
    if asset.parent != (ROOT / "figures").resolve():
        raise ValueError(f"report image is outside figures/: {relative}")
    with PillowImage.open(asset) as image:
        w, h = image.size
    ratio = min(BODY_WIDTH / w, 338 / h)
    return Image(str(asset), w * ratio, h * ratio, hAlign="CENTER")


def render_blocks(body, styles):
    story = []
    sections = body.strip().split(PAGEBREAK)
    for section_number, section in enumerate(sections):
        if section_number:
            story.append(PageBreak())
        blocks = re.split(r"\n[ \t]*\n", section.strip())
        index = 0
        while index < len(blocks):
            block = blocks[index].strip()
            if block.startswith("### "):
                story.append(Paragraph(inline(block[4:]), styles["sub"]))
            elif block.startswith("## "):
                story.append(Paragraph(inline(block[3:]), styles["heading"]))
            elif block.startswith("|"):
                story.append(make_table(block.splitlines(), styles))
            elif IMAGE.fullmatch(block):
                title, file = IMAGE.fullmatch(block).groups()
                caption = title
                if index + 1 < len(blocks) and blocks[index + 1].startswith(title):
                    index += 1
                    caption = blocks[index]
                story.append(KeepTogether([Spacer(1, 2), make_image(file), Paragraph(inline(caption), styles["caption"])]))
            elif all(LIST.match(line) for line in block.splitlines()):
                for line in block.splitlines():
                    line = "• " + line[2:] if line.startswith("- ") else line
                    story.append(Paragraph(inline(line), styles["bullet"]))
            elif block:
                story.append(Paragraph(inline(" ".join(block.splitlines())), styles["body"]))
            index += 1
    return story


def render_pdf(meta):
    source = MARKDOWN.read_text(encoding="utf-8")
    if COVER_END not in source:
        raise ValueError("report Markdown is missing its cover boundary")
    _, body = source.split(COVER_END, 1)
    styles = font_styles()
    temporary = PDF.with_suffix(".pdf.tmp")
    pdf = SimpleDocTemplate(str(temporary), pagesize=A4, leftMargin=LEFT, rightMargin=RIGHT,
                            topMargin=56, bottomMargin=53, title=meta["topic"], author=meta["student_name"],
                            subject=meta["course"], pageCompression=1)

    def decorate(canvas, doc):
        draw_header(canvas, doc, meta)

    pdf.build([Spacer(1, 1), PageBreak(), *render_blocks(body, styles)], onFirstPage=decorate, onLaterPages=decorate)
    temporary.replace(PDF)


def render_previews(pdf, output):
    output.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf) as document:
        for page in document:
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(1.3, 1.3), alpha=False)
            pixmap.save(output / f"page-{page.number + 1:03d}.png")
        total = document.page_count
    for path in output.glob("page-*.png"):
        if re.fullmatch(r"page-\d{3}\.png", path.name) and int(path.stem[5:]) > total:
            path.unlink()
    return total


def main():
    meta = student_meta()
    render_pdf(meta)
    target = submission_pdf(meta)
    shutil.copyfile(PDF, target)
    total = render_previews(PDF, PREVIEWS)
    print(f"Exported {PDF.name} · {total} pages · submission copy {target.name} · previews {PREVIEWS.name}/")


if __name__ == "__main__":
    main()

