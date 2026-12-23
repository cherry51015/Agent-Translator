import pytest
from docx import Document

from agent_translator.document import DocxFile, MarkupError, W, check_markup, structure, write_segment


def test_unchanged_document_survives_a_round_trip(paper, tmp_path):
    out = tmp_path / "out.docx"
    DocxFile(paper).save(out)
    assert structure(out) == structure(paper)
    assert [p.text for p in Document(out).paragraphs] == [p.text for p in Document(paper).paragraphs]


def test_only_the_marked_words_stay_bold(paper, tmp_path):
    file = DocxFile(paper)
    segment = next(s for s in file.segments if "second" in s.markup)
    assert segment.markup == "The <g1>second</g1> vision has 92 verses."
    write_segment(segment, "La visión <g1>segunda</g1> tiene 92 versos.")
    file.save(tmp_path / "out.docx")
    p = Document(tmp_path / "out.docx").paragraphs[1]
    assert [r.text for r in p.runs if r.bold] == ["segunda"]
    assert p.alignment is not None


def test_line_breaks_and_links_keep_their_place(paper, tmp_path):
    file = DocxFile(paper)
    broken = next(s for s in file.segments if "First" in s.markup)
    assert broken.markup == "First line<x1/>next line"
    linked = next(s for s in file.segments if "page" in s.markup)
    write_segment(linked, "Para más, <g1>esta página</g1>.")
    file.save(tmp_path / "out.docx")
    doc = Document(tmp_path / "out.docx")
    links = list(doc.element.body.iter(W + "hyperlink"))
    assert ["".join(t.text for t in x.iter(W + "t")) for x in links] == ["esta página"]


def test_table_cells_are_segments_but_bare_numbers_are_not(paper):
    texts = [s.plain for s in DocxFile(paper).segments]
    assert "Source text" in texts
    assert "42" not in texts


@pytest.mark.parametrize(
    "bad",
    ["one <g1>two</g1>", "one <g1>two<x1/>", "<g1>two</g1> <x1/><x1/>", "<g2>a</g2><x1/>"],
)
def test_damaged_tags_are_rejected(bad):
    with pytest.raises(MarkupError):
        check_markup("one <g1>two</g1><x1/>", bad)


def test_a_lost_format_is_counted():
    assert check_markup("one <g1>two</g1><x1/>", "uno dos<x1/>") == 1


def test_bold_comma_gets_no_tag_and_stays_outside_links(tmp_path):
    doc = Document()
    p = doc.add_paragraph("Wars, 1")
    p.add_run(",").bold = True
    p.add_run("33 and more words")
    doc.save(tmp_path / "a.docx")
    assert DocxFile(tmp_path / "a.docx").segments[0].markup == "Wars, 1,33 and more words"


def test_comparison_counts_the_untouched_original(tmp_path):
    doc = Document()
    p = doc.add_paragraph()
    p.add_run("Bold").bold = True
    p.add_run(", ")
    p.add_run("plain words follow")
    doc.save(tmp_path / "a.docx")
    assert structure(tmp_path / "a.docx")["bold characters"] == 4


def test_right_to_left_languages_are_marked(paper, tmp_path):
    file = DocxFile(paper)
    write_segment(file.segments[0], "الفصل 2", rtl=True)
    p = file.segments[0].paragraph
    assert p.find(f"{W}pPr/{W}bidi") is not None
    assert p.find(f"{W}r/{W}rPr/{W}rtl") is not None


def test_page_number_field_is_not_translated(tmp_path):
    from docx.oxml import OxmlElement

    doc = Document()
    p = doc.add_paragraph("Page ")
    for kind, text in (("begin", None), (None, " PAGE "), ("separate", None), ("t", "7"), ("end", None)):
        run = p.add_run()
        if kind in ("begin", "separate", "end"):
            node = OxmlElement("w:fldChar")
            node.set(W + "fldCharType", kind)
        else:
            node = OxmlElement("w:t" if kind == "t" else "w:instrText")
            node.text = text
        run._r.append(node)
    p.add_run(" of the book")
    doc.save(tmp_path / "a.docx")
    assert [s.markup for s in DocxFile(tmp_path / "a.docx").segments] == ["Page <x1/> of the book"]
