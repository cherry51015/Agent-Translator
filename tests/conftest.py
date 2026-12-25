import json

import pytest
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement


@pytest.fixture
def paper(tmp_path):
    """A small document with formatting, a table, a line break and a link."""
    doc = Document()
    doc.add_heading("Chapter 2", 1)
    p = doc.add_paragraph("The ")
    p.add_run("second").bold = True
    p.add_run(" vision has 92 verses.")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph("First line")
    p.runs[0].add_break()
    p.add_run("next line")
    table = doc.add_table(1, 2)
    table.cell(0, 0).text = "Source text"
    table.cell(0, 1).text = "42"
    p = doc.add_paragraph("See ")
    link = OxmlElement("w:hyperlink")
    run = p.add_run("this page")
    link.append(run._r)
    p._p.append(link)
    p.add_run(" for more.")
    doc.add_paragraph("Ṣ Ḥ Greek Κίαμ closes the document.")
    path = tmp_path / "paper.docx"
    doc.save(path)
    return path


class FakeChat:
    """Stands in for a hosted model, behind the real CrewAI crew.

    ``edit`` can damage a translation, ``answer`` plays the glossary, review and correct tasks.
    """

    name, model, keeps_markup, tokens = "fake", "fake-1", True, 0
    batch_characters = 3500

    def __init__(self, edit=None, answer=None):
        self.edit, self.answer, self.calls, self.glossaries = edit, answer, [], []

    def chat(self, messages):
        system, user = messages[0]["content"], messages[-1]["content"]
        data, _ = json.JSONDecoder().raw_decode(user.split("DATA: ", 1)[1])
        if "texts" in data:
            return json.dumps(self.translate(data["texts"], data["glossary"]))
        job = "glossary" if "Terminologist" in system else "review" if "reviewer of" in system else "correct"
        return json.dumps(self.answer(job, data) if self.answer else {})

    def translate(self, texts, glossary):
        self.glossaries.append(glossary)
        self.calls.append(dict(texts))
        out = {
            k: v.replace("Chapter", "Capítulo").replace("The ", "La ").replace(" the ", " el ") + " ñ"
            for k, v in texts.items()
        }
        return self.edit(len(self.calls), texts, out) if self.edit else out


@pytest.fixture
def fake_chat():
    return FakeChat
