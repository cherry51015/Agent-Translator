"""Make the example on the website by running the real agents on a short article.

python scripts/make_example.py Spanish [model]
"""

import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import RGBColor
from dotenv import load_dotenv

from agent_translator.languages import resolve
from agent_translator.providers import ChatProvider
from agent_translator.translator import translate_file
from agent_translator.web import describe

FOLDER = Path(__file__).parent.parent / "src/agent_translator/site/example"
SOURCE = FOLDER / "bees.docx"


def write(paragraph, text):
    """**bold** and *italic*, the way Markdown does it."""
    for i, part in enumerate(text.split("**")):
        for j, piece in enumerate(part.split("*")):
            run = paragraph.add_run(piece)
            run.bold, run.italic = i % 2 == 1 or None, j % 2 == 1 or None


def make_source():
    doc = Document()
    for name in ("Title", "Heading 1"):
        style = doc.styles[name]
        style.font.color.rgb = RGBColor(0x1F, 0x3B, 0x2E)
        for border in style.element.xpath(".//w:pBdr"):
            border.getparent().remove(border)
    doc.add_paragraph("How Honey Bees Find Flowers", style="Title").alignment = WD_ALIGN_PARAGRAPH.CENTER
    write(
        doc.add_paragraph(),
        "A **honey bee** (*Apis mellifera*) does not see a garden the way we do. It cannot see red, but it "
        "can see **ultraviolet light**, which is invisible to people.",
    )
    doc.add_heading("Signs on the petals", 1)
    write(
        doc.add_paragraph(),
        "Many flowers carry patterns that show up only in ultraviolet light. These **nectar guides** work "
        "like the lights on a runway: they lead the bee *straight* to the nectar.",
    )
    doc.add_heading("A map made of movement", 1)
    write(
        doc.add_paragraph(),
        "A **forager** that finds good flowers flies back to the hive and performs the **waggle dance**. "
        "The other bees follow her in the dark and learn *where* to fly.",
    )
    table = doc.add_table(0, 2, style="Table Grid")
    for left, right in [
        ("Angle of the dance", "Direction of the flowers from the sun"),
        ("Length of the waggle", "Distance to the flowers"),
    ]:
        cells = table.add_row().cells
        write(cells[0].paragraphs[0], f"**{left}**")
        write(cells[1].paragraphs[0], right)
    write(
        doc.add_paragraph(),
        "The Austrian scientist Karl von Frisch worked out what the dance means. In "
        "**1973** he shared a **Nobel Prize** for his discoveries.",
    )
    doc.save(SOURCE)


if __name__ == "__main__":
    load_dotenv()
    FOLDER.mkdir(parents=True, exist_ok=True)
    if not SOURCE.exists():
        make_source()
    target = resolve(sys.argv[1])
    provider = ChatProvider("groq", sys.argv[2] if len(sys.argv) > 2 else None)
    output = FOLDER / f"bees_{target[1]}.docx"
    report = translate_file(SOURCE, output, provider, ("English", "en"), target, print)
    result = describe(report, SOURCE, output) | {"language": target[0], "model": provider.model}
    path = output.with_suffix(".json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("paused" if report.paused else "finished", report.tokens, "tokens", path)
