"""Turns a DOCX into simple blocks that the web page can draw: text, colours, tables and pictures.

This is only for looking at. The downloaded Word file is made by document.py and keeps everything.
"""

import base64
import hashlib
import re
from collections import Counter

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.table import Table

BROWSER_PICTURES = {"image/png", "image/jpeg", "image/gif", "image/webp"}
LARGEST_PICTURE = 3_000_000  # bytes
ALIGN = {WD_ALIGN_PARAGRAPH.CENTER: "center", WD_ALIGN_PARAGRAPH.RIGHT: "right"}


def preview(path, pictures: dict) -> list[dict]:
    """The blocks of a document. Picture data is added to ``pictures``, so equal pictures are sent once."""
    doc = Document(path)
    section = doc.sections[0]
    width = (section.page_width or 0) - (section.left_margin or 0) - (section.right_margin or 0)
    sizes = Counter()
    for paragraph in doc.paragraphs:
        for run in paragraph.runs:
            if run.font.size:
                sizes[run.font.size.pt] += len(run.text)
    normal = sizes.most_common(1)[0][0] if sizes else None  # text sizes are shown relative to this

    blocks = []
    for item in doc.iter_inner_content():
        if isinstance(item, Table):
            blocks.append(
                {"kind": "table", "rows": [_cells(row, normal, width, pictures) for row in item.rows]}
            )
        else:
            block = _paragraph(item, normal, width, pictures)
            if block["runs"] or "pictures" in block:
                blocks.append(block)
    return blocks


def _cells(row, normal, width, pictures) -> list[dict]:
    cells = []
    previous = None
    for cell in row.cells:
        if cell._tc is previous:  # a merged cell is listed once for every column it covers
            cells[-1]["span"] = cells[-1].get("span", 1) + 1
            continue
        previous = cell._tc
        shown = {"paragraphs": [_paragraph(p, normal, width, pictures) for p in cell.paragraphs]}
        _add(shown, "fill", _colour(cell._tc.find(f"{qn('w:tcPr')}/{qn('w:shd')}"), "w:fill"))
        _add(shown, "bar", _border(cell._tc.find(f"{qn('w:tcPr')}/{qn('w:tcBorders')}/{qn('w:left')}")))
        cells.append(shown)
    return cells


def _paragraph(paragraph, normal, width, pictures) -> dict:
    style = (paragraph.style.name or "").lower()
    kind = "title" if style == "title" else "heading" if style.startswith("heading") else "text"
    block = {"kind": kind, "runs": [_run(r, paragraph, normal) for r in paragraph.runs if r.text]}
    _add(block, "align", ALIGN.get(paragraph.alignment))
    for properties in (paragraph._p.pPr, paragraph.style.element.pPr):  # its own format, then its style
        if properties is not None:
            line = _border(properties.find(f"{qn('w:pBdr')}/{qn('w:bottom')}"))
            block.setdefault("line", line)
            block.setdefault("fill", _colour(properties.find(qn("w:shd")), "w:fill"))
    if "bullet" in style:
        block["bullet"] = True
    found = [
        _picture(drawing, paragraph.part, width, pictures) for drawing in paragraph._p.iter(qn("w:drawing"))
    ]
    _add(block, "pictures", found)
    return {key: value for key, value in block.items() if value is not None}


def _run(run, paragraph, normal) -> dict:
    shown = {"text": run.text, "bold": bool(run.bold), "italic": bool(run.italic)}
    colour = run.font.color.rgb or paragraph.style.font.color.rgb
    _add(shown, "color", f"#{colour}" if colour else None)
    _add(shown, "underline", bool(run.underline))
    if normal and run.font.size and abs(run.font.size.pt / normal - 1) > 0.05:
        shown["size"] = round(min(2.2, max(0.75, run.font.size.pt / normal)), 2)
    return shown


def _picture(drawing, part, width, pictures) -> dict:
    """A picture, or a note for charts and drawings that a browser cannot show."""
    description = next((d.get("descr") or "" for d in drawing.iter(qn("wp:docPr"))), "")
    shown = {"alt": description}
    extent = next(drawing.iter(qn("wp:extent")), None)
    if extent is not None and width > 0:
        shown["width"] = min(100, round(100 * int(extent.get("cx")) / width))
    blip = next(drawing.iter(qn("a:blip")), None)
    image = part.related_parts.get(blip.get(qn("r:embed"))) if blip is not None else None
    if image is not None and image.content_type in BROWSER_PICTURES and len(image.blob) <= LARGEST_PICTURE:
        name = hashlib.sha256(image.blob).hexdigest()[:16]
        data = base64.b64encode(image.blob).decode()
        pictures.setdefault(name, f"data:{image.content_type};base64,{data}")
        shown["id"] = name
    return shown


def _add(target, key, value) -> None:
    if value:
        target[key] = value


def _colour(element, attribute) -> str | None:
    value = element.get(qn(attribute)) if element is not None else None
    return f"#{value}" if value and re.fullmatch(r"[0-9A-Fa-f]{6}", value) else None


def _border(element) -> str | None:
    if element is None or element.get(qn("w:val")) in ("nil", "none"):
        return None
    return _colour(element, "w:color") or "#000000"
