"""Translate a document: batching, checking, saving progress and reporting."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import offline
from .document import RTL_CODES, DocxFile, MarkupError, check_markup, structure, write_segment
from .providers import BadReply, TooLong

BATCH_CHARACTERS = 3500
SINGLE_ATTEMPTS = 3


@dataclass
class Report:
    output: str
    segments: int
    failed: list[str] = field(default_factory=list)  # left in the source language
    review: list[tuple[str, str]] = field(default_factory=list)  # (reason, text)
    estimated_tags: int = 0
    lost_formats: int = 0
    tokens: int = 0
    before: dict = field(default_factory=dict)
    after: dict = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return not self.failed


class Progress:
    """Finished translations, saved after every batch so nothing is paid for twice."""

    def __init__(self, path: Path, identity: dict):
        self.path, self.identity = path, identity
        self.done: dict[str, str] = {}
        self.resumed = False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["identity"] == identity:
                self.done = data["done"]
                self.resumed = bool(self.done)
        except (OSError, ValueError, KeyError, TypeError):
            pass  # missing, damaged or for another job: start fresh

    def save(self) -> None:
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(
            json.dumps({"identity": self.identity, "done": self.done}, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporary, self.path)  # a crash can never leave half a file

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)


def problem_with(source: str, translated: str) -> str | None:
    """Reject replies that are empty, cut short, padded or not translated."""
    if not translated.strip():
        return "empty"
    try:
        check_markup(source, translated)
    except MarkupError as e:
        return str(e)
    ratio = len(translated) / len(source)
    if len(source) > 80 and not 0.25 < ratio < 4:
        return "suspicious length"
    if translated.strip() == source.strip() and len(source.split()) > 3 and not is_reference(source):
        return "not translated"
    return None


def is_reference(text: str) -> bool:
    """Citations and names are mostly capitalised words, and rightly stay as they are."""
    words = re.findall(r"[^\W\d_]{3,}", re.sub(r"</?[gx]\d+/?>", " ", text))
    return sum(w.islower() for w in words) < len(words) / 2


def missing_numbers(source: str, translated: str) -> list[str]:
    def numbers(text):
        text = re.sub(r"</?[gx]\d+/?>", " ", text)
        # Python reads digits of every script, so normalise them for the comparison.
        return Counter(str(int(n)) for n in re.findall(r"\d+", text))

    return sorted((numbers(source) - numbers(translated)).elements())


def translate_file(
    input_path, output_path, provider, source, target, on_progress=lambda done, total: None
) -> Report:
    """Translate ``input_path`` into ``output_path``. Raises Paused if a quota stops it."""
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("The output would overwrite the original document.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document = DocxFile(input_path)
    progress = Progress(
        output_path.with_name(output_path.name + ".progress.json"),
        {
            "document": hashlib.sha256(input_path.read_bytes()).hexdigest(),
            "source": source[0],
            "target": target[0],
            "provider": provider.name,
            "model": provider.model,
        },
    )
    # Identical paragraphs are translated once.
    wanted = list(dict.fromkeys(s.markup for s in document.segments))
    todo = [m for m in wanted if m not in progress.done]
    report = Report(str(output_path), len(document.segments))
    on_progress(len(wanted) - len(todo), len(wanted))

    for batch in _batches(todo):
        if provider.keeps_markup:
            _translate_chat(batch, provider, source, target, progress.done)
        else:
            report.estimated_tags += _translate_offline(batch, provider, progress.done)
        progress.save()
        on_progress(sum(m in progress.done for m in wanted), len(wanted))

    rtl = target[1] in RTL_CODES
    for segment in document.segments:
        translated = progress.done.get(segment.markup)
        if translated is None:
            report.failed.append(segment.plain)
            continue
        write_segment(segment, translated, rtl)
        report.lost_formats += check_markup(segment.markup, translated)
        if translated == segment.markup and len(segment.plain.split()) > 3:
            report.review.append(("kept as is, looks like a reference", segment.plain))
        lost = missing_numbers(segment.markup, translated)
        if lost:
            report.review.append((f"numbers changed or missing: {', '.join(lost)}", segment.plain))
    document.save(output_path)
    if report.complete:
        progress.clear()
    report.tokens = provider.tokens
    report.before, report.after = structure(input_path), structure(output_path)
    return report


def _batches(items: list[str]):
    batch, size = [], 0
    for item in items:
        if batch and size + len(item) > BATCH_CHARACTERS:
            yield batch
            batch, size = [], 0
        batch.append(item)
        size += len(item)
    if batch:
        yield batch


def _translate_chat(batch, provider, source, target, done) -> None:
    """Fill ``done``. Paragraphs that never pass the checks are left out."""
    try:
        reply = provider.translate({str(i): m for i, m in enumerate(batch, 1)}, source[0], target[0])
    except TooLong:
        if len(batch) == 1:
            return
        middle = len(batch) // 2
        _translate_chat(batch[:middle], provider, source, target, done)
        _translate_chat(batch[middle:], provider, source, target, done)
        return
    except BadReply:
        reply = {}
    for i, markup in enumerate(batch, 1):
        answer = reply.get(str(i), "")
        for attempt in range(SINGLE_ATTEMPTS + 1):
            if problem_with(markup, answer) is None:
                # Good words with a lost bold beat no translation, but ask again for both.
                done[markup] = answer.strip()
                if check_markup(markup, answer) == 0:
                    break
            if attempt == SINGLE_ATTEMPTS:
                break
            try:
                answer = provider.translate({"1": markup}, source[0], target[0]).get("1", "")
            except (TooLong, BadReply):
                answer = ""


def _translate_offline(batch, provider, done) -> int:
    plans = [(markup, *offline.plan(markup)) for markup in batch]
    sentences = list(dict.fromkeys(s for _, needed, _ in plans for s in needed))
    translated = dict(zip(sentences, provider.translate_plain(sentences))) if sentences else {}
    # Small models sometimes copy a capitalised heading; in lower case they translate it.
    copied = [s for s, r in translated.items() if s == r and " " in s and not is_reference(s)]
    if copied:
        for s, r in zip(copied, provider.translate_plain([s[0].lower() + s[1:] for s in copied])):
            translated[s] = s if r.lower() == s.lower() else r[:1].upper() + r[1:]
    for sentence, result in translated.items():
        # Small models garble citations; an untouched citation is better than a wrong one.
        if is_reference(sentence) and missing_numbers(sentence, result):
            translated[sentence] = sentence
    guesses = 0
    for markup, _, jobs in plans:
        answer, estimated = offline.assemble(jobs, translated)
        if problem_with(markup, answer) is None:
            done[markup] = answer
            guesses += estimated
    return guesses
