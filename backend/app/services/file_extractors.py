from __future__ import annotations

from pathlib import Path
import csv
from html import escape
import io
import mimetypes

import fitz
from docx import Document
from openpyxl import load_workbook


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".tsv", ".json", ".xml", ".html", ".htm", ".yaml", ".yml"}


def guess_mime_type(path: Path) -> str:
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def is_pdf(path: Path) -> bool:
    return path.suffix.lower() == ".pdf"


def is_text_like(path: Path) -> bool:
    return path.suffix.lower() in TEXT_EXTENSIONS


def pdf_to_pngs(pdf_path: Path, output_dir: Path, dpi: int = 170) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    with fitz.open(pdf_path) as doc:
        for index, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            page_path = output_dir / f"{pdf_path.stem}_page_{index:03d}.png"
            pix.save(page_path)
            paths.append(page_path)
    return paths


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".json", ".xml", ".html", ".htm", ".yaml", ".yml"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        text = path.read_text(encoding="utf-8", errors="replace")
        rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
        return table_to_html(rows)
    if suffix == ".docx":
        return docx_to_text(path)
    if suffix in {".xlsx", ".xlsm"}:
        return workbook_to_html(path)
    raise ValueError(f"Unsupported file type: {suffix or 'unknown'}")


def docx_to_text(path: Path) -> str:
    document = Document(path)
    parts: list[str] = []
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text.strip())
    for table in document.tables:
        rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
        if rows:
            parts.append(table_to_html(rows))
    return "\n\n".join(parts)


def workbook_to_html(path: Path) -> str:
    workbook = load_workbook(path, read_only=True, data_only=True)
    parts: list[str] = []
    for sheet in workbook.worksheets:
        rows = []
        for row in sheet.iter_rows(values_only=True):
            values = ["" if value is None else str(value) for value in row]
            if any(value.strip() for value in values):
                rows.append(values)
        if rows:
            parts.append(f"<h2>{escape(sheet.title)}</h2>\n{table_to_html(rows)}")
    workbook.close()
    return "\n\n".join(parts)


def table_to_html(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    normalized = [row + [""] * (width - len(row)) for row in rows]
    header = normalized[0]
    body = normalized[1:]

    def cells(values: list[str], tag: str) -> str:
        return "".join(f"<{tag}>{escape(value)}</{tag}>" for value in values)

    head = f"<thead><tr>{cells(header, 'th')}</tr></thead>"
    body_html = "".join(f"<tr>{cells(row, 'td')}</tr>" for row in body)
    return f"<table>{head}<tbody>{body_html}</tbody></table>"
