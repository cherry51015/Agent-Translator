"""Carry formatting across a translator that only understands plain sentences.

Sentence-level models break tags, so we translate clean sentences and then put
the tags back: exactly when a tag covers a whole sentence or its words can be
found in the result, otherwise at the nearest matching position.
"""

from __future__ import annotations

import re

from .document import parse_markup

ABBREVIATION = re.compile(
    r"(?:\b(?:e\.g|i\.e|cf|etc|vs|pp?|vol|no|ch|fig|eds?|dr|mr|mrs|ms|prof|st|al)|\b[A-Z])\.$", re.I
)
ENDING = re.compile(r"[.!?…。]+[\"'”’)\]]*\s+")
LEAD_IN = re.compile(r"\s*[:–—]+\s+|\s-\s")
NUMBERING = re.compile(r"\(?\d+[.)]\s+")
MAX_WORDS = 60


def split_points(text: str, format_edges: set[int]) -> list[int]:
    """Positions where the text can be cut without hurting the translation."""
    points = []
    for m in ENDING.finditer(text):
        before = text[: m.start() + 1]
        following = text[m.end() : m.end() + 1]
        if m.group()[0] == "." and ABBREVIATION.search(before):
            continue
        if following and not following.islower():
            points.append(m.end())
    # "<bold>Set thy face</bold> – The seer..." is a heading followed by a sentence.
    for m in LEAD_IN.finditer(text):
        if any(m.start() - 1 <= edge <= m.end() for edge in format_edges):
            points.append(m.end())
    # Small models often copy "14. Some heading" unchanged, so set the number aside.
    if m := NUMBERING.match(text):
        points.append(m.end())
    points = sorted({0, len(text), *points})
    out = [0]
    for point in points[1:]:
        while len(text[out[-1] : point].split()) > MAX_WORDS:
            words = list(re.finditer(r"\S+\s*", text[out[-1] : point]))
            soft = [w.end() for w in words[MAX_WORDS // 3 : MAX_WORDS] if re.search(r"[,;:]\W*$", w.group())]
            out.append(out[-1] + (soft[-1] if soft else words[MAX_WORDS - 1].end()))
        out.append(point)
    return out


def plan(markup: str):
    """Return (sentences, state) where sentences need translating."""
    text, spans, marks = "", [], []
    for kind, value, g in parse_markup(markup):
        if kind == "x":
            marks.append((len(text), value))
        else:
            if g is not None:
                spans.append((len(text), len(text) + len(value), g))
            text += value
    edges = {p for start, end, _ in spans for p in (start, end)}
    points = split_points(text, edges)
    jobs = []
    for i, (start, end) in enumerate(zip(points, points[1:])):
        sentence = text[start:end]
        last = i == len(points) - 2
        local_spans = [
            (max(s, start) - start, min(e, end) - start, g)
            for s, e, g in spans
            if s < end and e > start and text[max(s, start) : min(e, end)].strip()
        ]
        local_marks = [(p - start, x) for p, x in marks if start <= p < end or (last and p == end)]
        jobs.append((sentence, local_spans, local_marks))
    needed = []
    for sentence, local_spans, _ in jobs:
        needed.append(sentence.strip())
        size = len(sentence.strip())
        needed += [sentence[s:e].strip() for s, e, _ in local_spans if e - s < size]
    return [n for n in needed if any(c.isalpha() for c in n)], jobs


def assemble(jobs, translated: dict[str, str]) -> tuple[str, int]:
    """Rebuild the markup. Also returns how many tags had to be placed by estimate."""
    out, guesses = [], 0
    for sentence, spans, marks in jobs:
        core = sentence.strip()
        lead = sentence[: len(sentence) - len(sentence.lstrip())]
        tail = sentence[len(sentence.rstrip()) :] if core else ""
        result = translated.get(core, core)
        inserts = []  # (position, order, tag)
        taken = []
        for start, end, g in spans:
            words = sentence[start:end].strip()
            if len(words) >= len(core):
                found = (0, len(result))
            else:
                found = _find(result, [translated.get(words, words), words], start / len(sentence), taken)
            if found is None:
                guesses += 1
                found = _estimate_span(result, start / len(sentence), end / len(sentence), taken)
            if found:
                taken.append(found)
                inserts += [(found[0], 2, f"<g{g}>"), (found[1], 0, f"</g{g}>")]
        for position, x in marks:
            spot, sure = _mark_position(sentence, position, result)
            guesses += not sure
            for a, b in taken:  # never split a formatted phrase
                if a < spot < b:
                    spot = b
            inserts.append((spot, 1, f"<x{x}/>"))
        text = result
        for spot, _, tag in sorted(inserts, key=lambda i: (i[0], i[1]), reverse=True):
            text = text[:spot] + tag + text[spot:]
        out.append(lead + text + tail)
    return "".join(out), guesses


def _find(text, candidates, where, taken):
    best = None
    for candidate in candidates:
        candidate = candidate.strip(" .,;:")
        if not candidate:
            continue
        for m in re.finditer(re.escape(candidate), text, re.I):
            if any(m.start() < b and m.end() > a for a, b in taken):
                continue
            distance = abs(m.start() / max(1, len(text)) - where)
            if best is None or distance < best[0]:
                best = (distance, m.span())
        if best:
            return best[1]
    return None


def _estimate_span(text, start, end, taken):
    words = [m.span() for m in re.finditer(r"\S+", text)]
    size = max(1, len(text))
    inside = [w for w in words if start <= (w[0] + w[1]) / 2 / size <= end]
    if not inside and words:
        inside = [min(words, key=lambda w: abs((w[0] + w[1]) / 2 / size - (start + end) / 2))]
    inside = [w for w in inside if not any(w[0] < b and w[1] > a for a, b in taken)]
    return (inside[0][0], inside[-1][1]) if inside else None


def _mark_position(sentence, position, result):
    before, after = sentence[:position].rstrip(), sentence[position:].strip()
    if not after:
        return len(result), True
    if not before:
        return 0, True
    if not any(c.isalnum() for c in after):  # only closing punctuation follows
        return max(0, len(result.rstrip()) - len(after)), True
    word = re.search(r"\w[\w:.-]*\W*$", before)
    if word:
        anchor = word.group().rstrip(" ")
        hits = [m.end() for m in re.finditer(re.escape(anchor), result)]
        if len(hits) == 1:
            return hits[0], True
    target = position / len(sentence) * len(result)
    ends = [m.end() for m in re.finditer(r"\S+", result)]
    # A mark after punctuation most likely follows punctuation in the translation too.
    if before[-1] in ",;:.":
        near = [e for e in ends if result[e - 1] in ",;:." and abs(e - target) < len(result) * 0.15]
        ends = near or ends
    return min(ends, key=lambda e: abs(e - target), default=0), False
