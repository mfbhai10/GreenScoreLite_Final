"""Export AI_LAB_REPORT.md to Word (.docx) with embedded figures before Discussion."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MD_PATH = PROJECT_ROOT / "docs" / "AI_LAB_REPORT.md"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
OUTPUT_PATH = PROJECT_ROOT / "docs" / "AI_LAB_REPORT.docx"

FIGURES_BEFORE_DISCUSSION = [
    ("model_comparison.png", "Figure 1: Model Comparison — Test R² across all pipelines"),
    ("mae_comparison.png", "Figure 2: MAE Comparison — Pipeline 1 (log scale) and Pipeline 2"),
    ("rmse_comparison.png", "Figure 3: RMSE Comparison — Pipeline 1 (log scale) and Pipeline 2"),
    ("r2_comparison.png", "Figure 4: R² Comparison — side-by-side for both pipelines"),
    (
        "feature_importance_pipeline1.png",
        "Figure 5: Pipeline 1 Feature Importance — RandomForest (algorithm and method)",
    ),
    (
        "feature_importance_pipeline2.png",
        "Figure 6: Pipeline 2 Feature Importance — ElasticNet coefficients",
    ),
    (
        "pipeline1_model_comparison.png",
        "Figure 7: Pipeline 1 Model Comparison — test metrics from training notebook",
    ),
]

DISCUSSION_MARKER = "## 10. Discussion"
FIGURES_SECTION_MARKER = "## 9A. Visual Results (Figures)"


def set_cell_shading(cell, fill: str = "E8EEF7") -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_formatted_paragraph(doc: Document, text: str, style: str | None = None) -> None:
    paragraph = doc.add_paragraph(style=style)
    parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Courier New"
            run.font.size = Pt(10)
        else:
            paragraph.add_run(part)


def parse_table_lines(lines: list[str]) -> tuple[list[str], list[str]] | None:
    if len(lines) < 2:
        return None
    if not all("|" in line for line in lines[:2]):
        return None
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    if not all(set(line.strip()) <= set("-|: ") for line in lines[1]):
        return None
    rows = []
    for line in lines[2:]:
        if "|" not in line:
            break
        rows.append([c.strip() for c in line.strip("|").split("|")])
    return header, rows


def add_table(doc: Document, header: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    hdr_cells = table.rows[0].cells
    for i, value in enumerate(header):
        hdr_cells[i].text = value
        set_cell_shading(hdr_cells[i])
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = value
    doc.add_paragraph()


def add_figures_section(doc: Document) -> None:
    doc.add_page_break()
    heading = doc.add_heading("9A. Visual Results (Figures)", level=1)
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER

    intro = doc.add_paragraph(
        "The following figures summarize model performance and feature importance "
        "across both pipelines. They are presented before the Discussion section."
    )
    intro.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for filename, caption in FIGURES_BEFORE_DISCUSSION:
        image_path = FIGURES_DIR / filename
        if not image_path.exists():
            doc.add_paragraph(f"[Missing figure: {filename}]")
            continue

        cap = doc.add_paragraph()
        cap_run = cap.add_run(caption)
        cap_run.bold = True
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

        doc.add_picture(str(image_path), width=Inches(6.0))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_paragraph()


def export_docx() -> Path:
    text = MD_PATH.read_text(encoding="utf-8")
    lines = text.splitlines()

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    title = doc.add_heading("AI Lab Report: GreenScoreLite", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    i = 0
    in_code = False
    code_lines: list[str] = []
    skip_figures_md_section = False

    while i < len(lines):
        line = lines[i]

        if line.strip() == FIGURES_SECTION_MARKER:
            skip_figures_md_section = True
            i += 1
            continue

        if skip_figures_md_section:
            if line.startswith("## ") and "9A." not in line:
                skip_figures_md_section = False
            else:
                i += 1
                continue

        if line.strip() == DISCUSSION_MARKER:
            add_figures_section(doc)
            doc.add_page_break()

        if line.strip().startswith("```"):
            if in_code:
                p = doc.add_paragraph("\n".join(code_lines))
                p.style = "Intense Quote"
                for run in p.runs:
                    run.font.name = "Courier New"
                    run.font.size = Pt(9)
                code_lines = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue

        if in_code:
            code_lines.append(line)
            i += 1
            continue

        if line.strip().startswith("|"):
            table_block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_block.append(lines[i])
                i += 1
            parsed = parse_table_lines(table_block)
            if parsed:
                add_table(doc, *parsed)
            continue

        if line.startswith("# ") and not line.startswith("## "):
            i += 1
            continue

        if line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=1)
            i += 1
            continue

        if line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=2)
            i += 1
            continue

        if line.strip() in {"---", "***", "___"}:
            i += 1
            continue

        if line.strip().startswith("!["):
            i += 1
            continue

        if line.strip().startswith(("- ", "* ", "1. ")):
            items = []
            while i < len(lines) and lines[i].strip().startswith(("- ", "* ", "1. ")):
                item = re.sub(r"^[-*]\s+|^\d+\.\s+", "", lines[i].strip())
                items.append(item)
                i += 1
            for item in items:
                add_formatted_paragraph(doc, item, style="List Bullet")
            continue

        if line.strip():
            add_formatted_paragraph(doc, line.strip())
        i += 1

    doc.save(OUTPUT_PATH)
    return OUTPUT_PATH


if __name__ == "__main__":
    path = export_docx()
    print(f"Saved Word document to {path}")
