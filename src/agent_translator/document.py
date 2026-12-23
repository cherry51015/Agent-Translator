"""Read and write DOCX text in place, so everything that is not text survives.

Each paragraph becomes a Segment holding a small markup string:

    The <g1>second</g1> vision<x1/> begins.

* ``<gN>...</gN>`` is text whose formatting differs from most of the paragraph.
* ``<xN/>`` is something that must not be translated: a footnote mark, image,
  tab, line break, equation or page-number field.

A translation must carry every ``<x>`` exactly once, which lets us rebuild the
paragraph from its original pieces instead of creating a new document.
"""

from __future__ import annotations

import copy
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property

from docx import Document
from lxml import etree

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
TAG = re.compile(r"<(/?)([gx])(\d+)(/?)>")

TRANSPARENT = {W + t for t in ("ins", "moveTo", "smartTag", "customXml", "sdt", "sdtContent")}
DROPPED = {W + t for t in ("del", "moveFrom", "proofErr", "sdtPr", "sdtEndPr", "smartTagPr", "customXmlPr")}
PIN_START = {W + "bookmarkStart", W + "commentRangeStart", W + "permStart"}
PIN_END = {W + "bookmarkEnd", W + "commentRangeEnd", W + "permEnd"}
RUN_NOISE = {W + "lastRenderedPageBreak", W + "softHyphen"}
RTL_CODES = {"ar", "fa", "he", "ur"}


class MarkupError(ValueError):
    """The translated text lost, repeated or invented a tag."""


@dataclass
class Text:
    text: str
    fmt: int


@dataclass
class Fixed:
    """Runs that are kept exactly as they are."""

    runs: list
    container: object = None


@dataclass
class Segment:
    paragraph: object
    markup: str
    base_fmt: int
    formats: dict  # g number -> format index
    fixed: dict  # x number -> Fixed
    prefix: list = field(default_factory=list)
    suffix: list = field(default_factory=list)
    pins_start: list = field(default_factory=list)
    pins_end: list = field(default_factory=list)
    styles: list = field(default_factory=list)  # (rPr element or None, container or None)

    @property
    def plain(self) -> str:
        return TAG.sub("", self.markup)


def parse_markup(markup: str) -> list[tuple[str, str | int, int | None]]:
    """Split markup into ("t", text, g or None) and ("x", number, None) pieces."""
    pieces, current, pos = [], None, 0
    for m in TAG.finditer(markup):
        if m.start() > pos:
            pieces.append(("t", markup[pos : m.start()], current))
        pos = m.end()
        closing, kind, number = m.group(1), m.group(2), int(m.group(3))
        if kind == "x":
            if closing:
                raise MarkupError(f"unexpected {m.group(0)}")
            pieces.append(("x", number, None))
        elif closing:
            if current != number:
                raise MarkupError(f"unexpected {m.group(0)}")
            current = None
        else:
            if current is not None or m.group(4):
                raise MarkupError(f"unexpected {m.group(0)}")
            current = number
    if current is not None:
        raise MarkupError(f"<g{current}> is never closed")
    if pos < len(markup):
        pieces.append(("t", markup[pos:], None))
    return pieces


def check_markup(source: str, translated: str) -> int:
    """Return how many formats were lost. Raise MarkupError for any worse damage."""

    def tags(markup):
        pieces = parse_markup(markup)
        return (
            Counter(p[1] for p in pieces if p[0] == "x"),
            {p[2] for p in pieces if p[0] == "t" and p[2] is not None},
        )

    want, got = tags(source), tags(translated)
    if want[0] != got[0]:
        raise MarkupError("a footnote mark or other fixed element was lost or repeated")
    if got[1] - want[1]:
        raise MarkupError("the translation invented a formatting tag")
    return len(want[1] - got[1])


def _format_key(rpr, container) -> tuple:
    if rpr is None:
        return (id(container) if container is not None else None, b"")
    clean = copy.deepcopy(rpr)
    for child in list(clean):
        if child.tag in (W + "lang", W + "noProof"):
            clean.remove(child)
        elif child.tag == W + "rFonts":
            child.attrib.pop(W + "hint", None)
    body = b"".join(etree.tostring(c, method="c14n") for c in clean)
    return (id(container) if container is not None else None, body)


class _Reader:
    """Turns one paragraph into Text and Fixed atoms."""

    def __init__(self):
        self.atoms, self.styles, self.keys = [], [], {}
        self.pins_start, self.pins_end = [], []
        self.fields = []  # start positions of open fields

    def style(self, rpr, container) -> int:
        key = _format_key(rpr, container)
        if key not in self.keys:
            self.keys[key] = len(self.styles)
            self.styles.append((copy.deepcopy(rpr) if rpr is not None else None, container))
        return self.keys[key]

    def read(self, parent, container=None):
        for child in list(parent):
            tag = child.tag
            if tag == W + "pPr" or tag in DROPPED or not isinstance(tag, str):
                continue
            if tag == W + "r":
                self.read_run(child, container)
            elif tag in TRANSPARENT:
                self.read(child, container)
            elif tag == W + "hyperlink":
                self.read(child, child)
            elif tag in PIN_START:
                self.pins_start.append(child)
            elif tag in PIN_END:
                self.pins_end.append(child)
            else:
                self.atoms.append(Fixed([child], container))

    def read_run(self, run, container):
        rpr = run.find(W + "rPr")
        for child in list(run):
            if child is rpr or child.tag in RUN_NOISE:
                continue
            if child.tag == W + "t":
                if child.text:
                    self.atoms.append(Text(child.text, self.style(rpr, container)))
                continue
            if child.tag == W + "noBreakHyphen":
                self.atoms.append(Text("\u2011", self.style(rpr, container)))
                continue
            holder = etree.Element(W + "r", nsmap=run.nsmap)
            if rpr is not None:
                holder.append(copy.deepcopy(rpr))
            kind = child.get(W + "fldCharType") if child.tag == W + "fldChar" else None
            if kind == "begin":
                self.fields.append(len(self.atoms))
            holder.append(child)
            self.atoms.append(Fixed([holder], container))
            if kind == "end" and self.fields:
                self.close_field(self.fields.pop())

    def close_field(self, start):
        """Freeze a whole field (page number, cross-reference) unless it is a link."""
        code = "".join(
            t.text or ""
            for a in self.atoms[start:]
            if isinstance(a, Fixed)
            for r in a.runs
            for t in r.iter(W + "instrText")
        )
        if "HYPERLINK" in code or "TOC" in code:
            return
        runs = []
        for atom in self.atoms[start:]:
            runs += atom.runs if isinstance(atom, Fixed) else [self.make_run(atom)]
        self.atoms[start:] = [Fixed(runs, self.atoms[start].container)]

    def make_run(self, atom: Text):
        return _run(atom.text, self.styles[atom.fmt][0])


def _run(text, rpr, rtl=False):
    run = etree.Element(W + "r")
    if rpr is not None:
        rpr = copy.deepcopy(rpr)
        for lang in rpr.findall(W + "lang"):
            rpr.remove(lang)
        run.append(rpr)
    if rtl:
        if rpr is None:
            rpr = etree.SubElement(run, W + "rPr")
        if rpr.find(W + "rtl") is None:
            # Schema order: only these may follow w:rtl.
            later = {W + t for t in ("cs", "em", "lang", "eastAsianLayout", "specVanish", "oMath")}
            at = next((i for i, c in enumerate(rpr) if c.tag in later), len(rpr))
            rpr.insert(at, etree.Element(W + "rtl"))
    node = etree.SubElement(run, W + "t")
    node.text = text
    node.set(XML_SPACE, "preserve")
    return run


def _merge(atoms: list, styles: list) -> list:
    def joinable(a, b):
        return styles[a.fmt][1] is styles[b.fmt][1]  # never pull text into or out of a link

    def bare(atom):
        return not any(c.isalnum() for c in atom.text)

    out = []
    for atom in atoms:
        last = out[-1] if out else None
        if isinstance(atom, Text) and isinstance(last, Text):
            # Formatting on a lone space or comma is hardly visible, so it is not worth a tag.
            if atom.fmt == last.fmt or (bare(atom) and joinable(atom, last)):
                last.text += atom.text
                continue
            if bare(last) and joinable(atom, last):
                last.text, last.fmt = last.text + atom.text, atom.fmt
                continue
        elif isinstance(atom, Fixed) and isinstance(last, Fixed):
            if atom.container is last.container:
                last.runs += atom.runs
                continue
        out.append(copy.copy(atom) if isinstance(atom, Text) else Fixed(list(atom.runs), atom.container))
    return out


def _trim(atoms: list) -> tuple[list, list]:
    """Move untranslatable atoms and spaces off the front of the list."""
    taken = []
    while atoms and (isinstance(atoms[0], Fixed) or not atoms[0].text.strip()):
        taken.append(atoms.pop(0))
    if atoms:
        body = atoms[0].text.lstrip()
        if len(body) != len(atoms[0].text):
            taken.append(Text(atoms[0].text[: -len(body)], atoms[0].fmt))
            atoms[0] = Text(body, atoms[0].fmt)
    return taken, atoms


def read_segment(paragraph) -> Segment | None:
    """Return the paragraph's Segment, or None when it has no words."""
    reader = _Reader()
    # Reading detaches fixed elements from their runs, so work out first whether
    # there is anything to translate and leave the paragraph alone if not.
    own_text = "".join(
        t.text or "" for t in paragraph.iter(W + "t") if next(t.iterancestors(W + "p")) is paragraph
    )
    if not any(c.isalpha() for c in own_text):
        return None

    reader.read(paragraph)
    prefix, atoms = _trim(_merge(reader.atoms, reader.styles))
    atoms.reverse()
    suffix = []
    while atoms and (isinstance(atoms[0], Fixed) or not atoms[0].text.strip()):
        suffix.insert(0, atoms.pop(0))
    if atoms:
        body = atoms[0].text.rstrip()
        if len(body) != len(atoms[0].text):
            suffix.insert(0, Text(atoms[0].text[len(body) :], atoms[0].fmt))
            atoms[0] = Text(body, atoms[0].fmt)
    atoms.reverse()

    sizes = Counter()
    for atom in atoms:
        if isinstance(atom, Text):
            sizes[atom.fmt] += len(atom.text)
    base = sizes.most_common(1)[0][0] if sizes else 0

    parts, formats, fixed = [], {}, {}
    for atom in atoms:
        if isinstance(atom, Fixed):
            number = len(fixed) + 1
            fixed[number] = atom
            parts.append(f"<x{number}/>")
        elif atom.fmt == base:
            parts.append(atom.text)
        else:
            number = len(formats) + 1
            formats[number] = atom.fmt
            lead = atom.text[: len(atom.text) - len(atom.text.lstrip())]
            tail = atom.text[len(atom.text.rstrip()) :]
            parts.append(f"{lead}<g{number}>{atom.text.strip()}</g{number}>{tail}")
    segment = Segment(
        paragraph,
        "".join(parts),
        base,
        formats,
        fixed,
        prefix,
        suffix,
        reader.pins_start,
        reader.pins_end,
        reader.styles,
    )
    _write(segment, segment.markup)  # leave the document whole even if nobody translates it
    return segment


def write_segment(segment: Segment, translated: str, rtl: bool = False) -> None:
    check_markup(segment.markup, translated)
    _write(segment, translated, rtl)


def _write(segment: Segment, markup: str, rtl: bool = False) -> None:
    p = segment.paragraph
    for child in list(p):
        if child.tag != W + "pPr":
            p.remove(child)
    if rtl:
        _set_bidi(p)
    p.extend(segment.pins_start)

    links = {}

    def parent_for(container):
        if container is None:
            return p
        if len(p) and links.get(id(container)) is p[-1]:
            return p[-1]
        link = etree.SubElement(p, container.tag, dict(container.attrib))
        links[id(container)] = link
        return link

    def put(atom):
        if isinstance(atom, Fixed):
            parent_for(atom.container).extend(atom.runs)
        else:
            rpr, container = segment.styles[atom.fmt]
            parent_for(container).append(_run(atom.text, rpr, rtl))

    for atom in segment.prefix:
        put(atom)
    for kind, value, g in parse_markup(markup):
        if kind == "x":
            put(segment.fixed[value])
        else:
            put(Text(value, segment.formats[g] if g is not None else segment.base_fmt))
    for atom in segment.suffix:
        put(atom)
    p.extend(segment.pins_end)


def _set_bidi(p):
    ppr = p.find(W + "pPr")
    if ppr is None:
        ppr = etree.Element(W + "pPr")
        p.insert(0, ppr)
    if ppr.find(W + "bidi") is None:
        # Schema order: these must stay after w:bidi.
        later = {
            W + t
            for t in (
                "adjustRightInd snapToGrid spacing ind contextualSpacing mirrorIndents "
                "suppressOverlap jc textDirection textAlignment textboxTightWrap outlineLvl "
                "divId cnfStyle rPr sectPr pPrChange"
            ).split()
        }
        at = next((i for i, c in enumerate(ppr) if c.tag in later), len(ppr))
        ppr.insert(at, etree.Element(W + "bidi"))


class DocxFile:
    """A DOCX whose text can be replaced: body, tables, text boxes, notes, headers, footers."""

    def __init__(self, path):
        self.doc = Document(str(path))
        self._raw_parts = []
        self.roots = [self.doc.element.body]
        seen = set()
        for rel in self.doc.part.rels.values():
            if rel.is_external or id(rel.target_part) in seen:
                continue
            kind = rel.reltype.rsplit("/", 1)[-1]
            if kind not in ("footnotes", "endnotes", "header", "footer"):
                continue
            part = rel.target_part
            seen.add(id(part))
            if hasattr(part, "element"):
                self.roots.append(part.element)
            else:  # python-docx keeps notes as raw bytes
                root = etree.fromstring(part.blob)
                self._raw_parts.append((part, root))
                self.roots.append(root)

    @cached_property
    def segments(self) -> list[Segment]:
        """Reading tidies the runs of each paragraph, so count formatting before this."""
        paragraphs = [p for root in self.roots for p in root.iter(W + "p")]
        return [s for s in map(read_segment, paragraphs) if s is not None]

    def save(self, path) -> None:
        for part, root in self._raw_parts:
            part._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
        self.doc.save(str(path))


def structure(path) -> dict[str, int]:
    """Count the things a translation should not lose."""
    file = DocxFile(path)
    count = Counter()
    for root in file.roots:
        for name, tag in (
            ("tables", "tbl"),
            ("images", "drawing"),
            ("footnote marks", "footnoteReference"),
            ("endnote marks", "endnoteReference"),
            ("links", "hyperlink"),
        ):
            count[name] += sum(1 for _ in root.iter(W + tag))
        for p in root.iter(W + "p"):
            align = p.find(f"{W}pPr/{W}jc")
            count["aligned paragraphs"] += align is not None
        for run in root.iter(W + "r"):
            chars = sum(len(t.text or "") for t in run.findall(W + "t"))
            for name, tag in (("bold", "b"), ("italic", "i")):
                node = run.find(f"{W}rPr/{W}{tag}")
                if node is not None and node.get(W + "val") not in ("0", "false"):
                    count[f"{name} characters"] += chars
    count["paragraphs with text"] = len(file.segments)
    count["words"] = sum(len(s.plain.split()) for s in file.segments)
    return dict(count)
