"""Build the one-page theory/practice comparison from the frozen ruMTEB snapshot."""

from collections import Counter
from datetime import datetime
from html import escape
import json
import os
from pathlib import Path
import re

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import landscape, A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data/embedding_theory_practice_comparison.json"
OUTPUT = ROOT / "output/pdf/embedding_theory_practice_comparison_v0_1.pdf"
FONT = "EmbeddingComparison"
INK = colors.HexColor("#233247")
MUTED = colors.HexColor("#63758a")
GRID = colors.HexColor("#b8c3ce")


def format_value(value):
    return "-" if value is None else f"{value:.5f}".replace(".", ",")


def build():
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    models = snapshot["models"]
    metrics = snapshot["quality_metrics"]
    assert len(models) == 10 and len(metrics) == 4
    assert [model["rank"] for model in models] == list(range(1, 11))
    assert len({model["model"] for model in models}) == 10
    assert snapshot["source"]["task_count"] == 23
    assert re.fullmatch(r"[0-9a-f]{64}", snapshot["source"]["response_sha256"])
    assert [(metric["task"], metric["main_score"]) for metric in metrics] == [
        ("MIRACLRetrievalHardNegatives.v2", "ndcg_at_10"),
        ("MIRACLReranking", "ndcg_at_10"),
        ("RuBQRetrieval", "ndcg_at_10"),
        ("RuBQReranking", "map_at_1000"),
    ]

    font_directory = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for suffix, filename in [("", "times.ttf"), ("Bold", "timesbd.ttf"),
                             ("Italic", "timesi.ttf"), ("BoldItalic", "timesbi.ttf")]:
        pdfmetrics.registerFont(TTFont(FONT + suffix, str(font_directory / filename)))
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=FONT + "Bold",
                                  italic=FONT + "Italic", boldItalic=FONT + "BoldItalic")
    cell = ParagraphStyle("cell", fontName=FONT, fontSize=12, leading=14.2,
                          textColor=INK, spaceAfter=0, splitLongWords=True)
    number = ParagraphStyle("number", parent=cell, alignment=TA_CENTER)
    header = ParagraphStyle("header", parent=number, fontName=FONT + "Bold",
                            fontSize=11, leading=12.8)
    title = ParagraphStyle("title", parent=cell, fontName=FONT + "Bold",
                           fontSize=20, leading=23, spaceAfter=5)
    meta = ParagraphStyle("meta", parent=cell, fontSize=10.5, leading=13,
                          textColor=MUTED, spaceAfter=8)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(OUTPUT), pagesize=landscape(A4),
        leftMargin=12 * mm, rightMargin=12 * mm, topMargin=11 * mm, bottomMargin=11 * mm,
        title=snapshot["title"], author="", subject="Предварительная сверка теории и практики ruMTEB",
        invariant=1, initialFontName=FONT)
    # SimpleDocTemplate's frame has six-point padding on both horizontal sides.
    table_width = document.width - 12
    rank_width = 7 * mm
    value_width = 20 * mm
    model_width = table_width - rank_width - value_width * 10

    def paragraph(text, style=cell):
        return Paragraph(text, style)

    date = datetime.fromisoformat(snapshot["source"]["snapshot_date_moscow"]).strftime("%d.%m.%Y")
    story = [paragraph(escape(snapshot["title"]), title),
             paragraph("Предварительная сверка · топ-10 MTEB(rus, v1.1) · версия " +
                       escape(snapshot["version"]) + " · " + date, meta)]

    group_titles = [
        "MIRACLRetrieval<br/>HardNegatives.v2<br/>nDCG@10",
        "MIRACLReranking<br/>nDCG@10",
        "RuBQRetrieval<br/>nDCG@10",
        "RuBQReranking<br/>MAP@1000",
        "Средняя задержка<br/>мс/эмбеддинг",
    ]
    first_header = [paragraph("№", header), paragraph("Модель", header)]
    second_header = ["", ""]
    for group in group_titles:
        first_header.extend([paragraph(group, header), ""])
        second_header.extend([paragraph("Теория", header), paragraph("Практика", header)])
    rows = [first_header, second_header]
    displayed_values = []
    quality_values = []
    model_urls = set()
    for model in models:
        url = model["url"]
        assert url == "https://huggingface.co/" + model["model"]
        model_urls.add(url)
        model_lines = [""]
        for part in re.findall(r"[^/-]+[/-]?", model["model"]):
            combined = model_lines[-1] + part
            if model_lines[-1] and pdfmetrics.stringWidth(combined, FONT, cell.fontSize) > model_width - 6:
                model_lines.append(part)
            else:
                model_lines[-1] = combined
        assert "".join(model_lines) == model["model"]
        model_label = "<br/>".join(escape(line) for line in model_lines)
        model_link = '<link color="#233247" href="' + escape(url, quote=True) + '">' + model_label + "</link>"
        row = [paragraph(str(model["rank"]), number), paragraph(model_link)]
        pairs = []
        for metric in metrics:
            pair = model["quality"][metric["task"]]
            assert pair["theory"] is None
            assert isinstance(pair["practice"], (int, float)) and 0 <= pair["practice"] <= 1
            quality_values.append(format_value(pair["practice"]))
            pairs.append(pair)
        assert model["mean_latency_ms"] == {"theory": None, "practice": None}
        pairs.append(model["mean_latency_ms"])
        for pair in pairs:
            values = [format_value(pair[key]) for key in ["theory", "practice"]]
            displayed_values.extend(values)
            row.extend(paragraph(value, number) for value in values)
        rows.append(row)
    assert displayed_values.count("-") == 60
    assert len(quality_values) == 40 and len(displayed_values) == 100

    table = Table(rows, colWidths=[rank_width, model_width] + [value_width] * 10, hAlign="LEFT")
    commands = [
        ("FONTNAME", (0, 0), (-1, -1), FONT),
        ("SPAN", (0, 0), (0, 1)), ("SPAN", (1, 0), (1, 1)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.45, GRID),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, 1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, 1), 4),
    ]
    commands.extend(("SPAN", (column, 0), (column + 1, 0)) for column in range(2, 12, 2))
    table.setStyle(TableStyle(commands))
    story.append(table)
    document.build(story)

    pdf = PdfReader(OUTPUT)
    assert len(pdf.pages) == 1, f"Expected one page, got {len(pdf.pages)}"
    page = pdf.pages[0]
    assert abs(float(page.mediabox.width) - landscape(A4)[0]) < 0.1
    assert abs(float(page.mediabox.height) - landscape(A4)[1]) < 0.1
    text = page.extract_text()
    compact_text = re.sub(r"\s+", "", text)
    assert all(model["model"] in compact_text for model in models)
    assert Counter(re.findall(r"\b[01],\d{5}\b", text)) == Counter(quality_values)
    for font_reference in page["/Resources"]["/Font"].values():
        font = font_reference.get_object()
        assert "TimesNewRoman" in font["/BaseFont"]
        assert "/FontFile2" in font["/FontDescriptor"].get_object()
    links = {annotation.get_object()["/A"]["/URI"] for annotation in page.get("/Annots", [])}
    assert model_urls == links
    print(OUTPUT)
    print("Validated one landscape A4 page, 10 models, 40 scores, 60 placeholders and embedded Times New Roman.")


if __name__ == "__main__":
    build()
