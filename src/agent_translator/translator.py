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
from .providers import BadReply, Paused, TooLong
from .terms import plain

SINGLE_ATTEMPTS = 3
REVIEW_ROUNDS = 2
COPIED_WORDS = 6
NOT_REVIEWED = "could not be reviewed"


@dataclass
class Report:
    output: str
    segments: int
    failed: list[str] = field(default_factory=list)  # left in the source language
    review: list[tuple[str, str]] = field(default_factory=list)  # (reason, text)
    estimated_tags: int = 0
    lost_formats: int = 0
    glossary: dict[str, str] = field(default_factory=dict)
    corrected: int = 0  # paragraphs improved after review
    corrections: list[dict] = field(default_factory=list)  # source, draft, final, problem
    paused: str = ""  # why the review stopped early, if it did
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
        self.glossary: dict[str, str] | None = None
        self.reviewed: dict[str, str] = {}  # source to the remaining problem, or ""
        self.corrected: list[str] = []
        self.drafts: dict[str, list[str]] = {}  # source to [first draft, what was wrong]
        self.estimated = 0
        self.resumed = False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["identity"] == identity:
                self.done = data["done"]
                self.glossary = data["glossary"]
                self.reviewed = data["reviewed"]
                self.corrected = data["corrected"]
                self.drafts = data.get("drafts", {})
                self.estimated = data["estimated"]
                self.resumed = bool(self.done)
        except (OSError, ValueError, KeyError, TypeError):
            pass  # missing, damaged or for another job: start fresh

    def save(self) -> None:
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "identity": self.identity,
                    "done": self.done,
                    "glossary": self.glossary,
                    "reviewed": self.reviewed,
                    "corrected": self.corrected,
                    "drafts": self.drafts,
                    "estimated": self.estimated,
                },
                ensure_ascii=False,
            ),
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


def untranslated_part(source: str, translated: str) -> str:
    """The first long phrase copied from the source, or "" if there is none.

    A model sometimes translates the start of a paragraph and copies the rest.
    """
    words, output = plain(source).split(), f" {' '.join(plain(translated).split())} "
    for i in range(len(words) - COPIED_WORDS + 1):
        phrase = " ".join(words[i : i + COPIED_WORDS])
        # Titles, names and page numbers may stay, so ask for ordinary lower-case words.
        ordinary = [w for w in re.findall(r"[^\W\d_]{3,}", phrase) if w.islower()]
        if len(ordinary) >= 4 and f" {phrase} " in output:
            return phrase
    return ""


def leftover_words(source: str, translated: str, names: tuple) -> list[str]:
    """Short pieces that were copied instead of translated: labels in capitals, "Figure 2", single words."""
    language, target, glossary = names
    # <x1/> can be a line break, so it separates words.
    before, after = (plain(re.sub(r"<x\d+/>", " ", text)) for text in (source, translated))
    # Two or more words in capitals are a label. One alone is usually an abbreviation such as KPI.
    found = [
        label
        for label in re.findall(r"\b[A-Z]{3,}(?: (?:& )?[A-Z]{3,})+\b", after)
        if label in before and max(map(len, label.split())) >= 5
    ]
    if language == "English":
        same = {"French": ("Figure", "Section")}.get(target, ())
        captions = re.findall(r"\b(Figure|Table|Chapter|Section|Appendix)\b(?= [\dA-Z]\b)", after)
        found += [word for word in captions if word not in same]
    letters = [c for c in after if c.isalpha()]
    foreign = [c for c in letters if ord(c) > 0x24F and c not in before]
    other_script = len(foreign) > len(letters) / 10
    if other_script and not is_reference(source):  # copied words stand out
        copied = set(re.findall(r"(?<![\w./@-])[a-z]{4,}(?![\w/@-]|\.\w)", after))
        found += sorted(copied & set(re.findall(r"[a-z]{4,}", before)))
    kept = " ".join(term for term, word in glossary.items() if term.lower() == word.lower()).lower()
    return [word for word in dict.fromkeys(found) if word.lower() not in kept]


def english_words(translated: str) -> list[str]:
    """Common English words in a translation. They may belong to a title, so this is only a hint."""
    return sorted(set(re.findall(r"\b(?:the|and|with|which|of)\b", plain(translated).lower())))


def missing_numbers(source: str, translated: str) -> list[str]:
    def numbers(text):
        text = re.sub(r"</?[gx]\d+/?>", " ", text)
        # Python reads digits of every script, so normalise them for the comparison.
        return Counter(str(int(n)) for n in re.findall(r"\d+", text))

    missing = numbers(source) - numbers(translated)
    # Many languages write centuries in Roman numerals: "20th century" is "siglo XX".
    return sorted(n for n in missing.elements() if not re.search(rf"\b{roman(int(n))}\b", translated))


def roman(number: int) -> str:
    """Roman numeral up to 39, enough for centuries. Larger numbers never match."""
    if not 0 < number < 40:
        return "(?!)"
    ones = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"]
    return "X" * (number // 10) + ones[number % 10]


def translate_file(
    input_path,
    output_path,
    provider,
    source,
    target,
    on_progress=lambda stage, done, total: None,
    agents=True,
    reviewer=None,
    glossary=None,
) -> Report:
    """Translate ``input_path`` into ``output_path``.

    With a chat provider and ``agents``, a glossary is built first and every paragraph is
    reviewed. ``reviewer`` may be another provider; ``glossary`` holds terms you insist on.
    Raises Paused if a quota stops the translation. If only the review is stopped, the
    translation is written and ``report.paused`` says why.
    """
    agents = agents and provider.keeps_markup
    glossary = glossary or {}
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
            "agents": agents,
            "glossary": glossary,
        },
    )
    # Identical paragraphs are translated once.
    wanted = list(dict.fromkeys(s.markup for s in document.segments))
    todo = [m for m in wanted if m not in progress.done]
    report = Report(str(output_path), len(document.segments))

    crew = None
    if provider.keeps_markup:
        from . import crew as crewai_steps  # only here, because offline runs do not need CrewAI

        crew = crewai_steps.TranslationCrew(provider, reviewer)

    if progress.glossary is None:
        progress.glossary = dict(glossary)
        if agents:
            for _ in range(2):  # a second try if the answer could not be read
                try:
                    found = crewai_steps.make_glossary(crew, wanted, source[0], target[0])
                    progress.glossary = {**found, **glossary}
                    break
                except (BadReply, TooLong):
                    pass  # a glossary helps, but the work can go on without one
        progress.save()
    report.glossary = progress.glossary
    on_progress("translated", len(wanted) - len(todo), len(wanted))

    place = {markup: i for i, markup in enumerate(wanted)}
    for batch in _batches(todo, provider.batch_characters):
        if provider.keeps_markup:
            first = place[batch[0]]
            before = plain(wanted[first - 1])[-400:] if agents and first else ""
            extras = {"glossary": progress.glossary, "before": before}
            _translate_chat(batch, crew, source, target, progress.done, extras)
        else:
            progress.estimated += _translate_offline(batch, provider, progress.done)
        progress.save()
        on_progress("translated", sum(m in progress.done for m in wanted), len(wanted))

    if agents:
        try:
            most = (reviewer or provider).batch_characters
            _review(wanted, crew, source, target, progress, on_progress, most)
        except Paused as e:
            report.paused = str(e)
            progress.save()
    report.corrected = len(progress.corrected)
    report.corrections = [
        {
            "source": plain(m),
            "draft": plain(draft),
            "final": plain(progress.done[m]),
            "problem": plain(problem),
        }
        for m, (draft, problem) in progress.drafts.items()
    ]
    report.estimated_tags = progress.estimated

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
        if progress.reviewed.get(segment.markup):
            report.review.append((progress.reviewed[segment.markup], segment.plain))
        elif translated != segment.markup:
            copied = untranslated_part(segment.markup, translated)
            if copied:
                report.review.append((f'partly untranslated, from "{copied}"', segment.plain))
            left = leftover_words(segment.markup, translated, (source[0], target[0], progress.glossary))
            if left:
                report.review.append((f"still in {source[0]}: {', '.join(left)}", segment.plain))
        lost = missing_numbers(segment.markup, translated)
        if lost:
            report.review.append((f"numbers changed or missing: {', '.join(lost)}", segment.plain))
    document.save(output_path)
    if report.complete and not report.paused:
        progress.clear()
    report.tokens = provider.tokens + (reviewer.tokens if reviewer else 0)
    report.before, report.after = structure(input_path), structure(output_path)
    return report


def _batches(items: list[str], most: int):
    batch, size = [], 0
    for item in items:
        if batch and size + len(item) > most:
            yield batch
            batch, size = [], 0
        batch.append(item)
        size += len(item)
    if batch:
        yield batch


def _translate_chat(batch, crew, source, target, done, extras) -> None:
    """Fill ``done``. Paragraphs that never pass the checks are left out."""
    from .crew import translate

    try:
        reply = translate(crew, {str(i): m for i, m in enumerate(batch, 1)}, source[0], target[0], **extras)
    except TooLong:
        if len(batch) == 1:
            return
        middle = len(batch) // 2
        _translate_chat(batch[:middle], crew, source, target, done, extras)
        _translate_chat(batch[middle:], crew, source, target, done, extras)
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
                answer = translate(crew, {"1": markup}, source[0], target[0], **extras).get("1", "")
            except (TooLong, BadReply):
                answer = ""


def _review(wanted, crew, source, target, progress, on_progress, most) -> None:
    """Review every translation, and let the translator correct what the reviewer rejects."""
    done, reviewed = progress.done, progress.reviewed
    todo = [m for m in wanted if m in done and m not in reviewed]
    total = sum(m in done for m in wanted)
    names = (source[0], target[0], progress.glossary)
    for batch in _batches(todo, most):
        open_items = _find_problems(batch, crew, done, names)
        verdicts = dict.fromkeys(batch, "")
        changed = set()
        for _ in range(REVIEW_ROUNDS):
            verdicts.update(open_items)
            fixable = [m for m, problem in open_items.items() if problem != NOT_REVIEWED]
            if not fixable:
                break
            before = {m: done[m] for m in fixable}
            revised = _revise(fixable, open_items, crew, done, names)
            for m in revised:
                progress.drafts.setdefault(m, [before[m], open_items[m]])
            if not revised:
                break
            changed.update(revised)
            verdicts.update(dict.fromkeys(revised, ""))
            open_items = _find_problems(revised, crew, done, names)
        else:
            verdicts.update(open_items)
        for markup, problem in verdicts.items():
            reviewed[markup] = problem if problem in ("", NOT_REVIEWED) else f"reviewer: {problem}"
        progress.corrected += [m for m in batch if m in changed]
        progress.save()
        on_progress("reviewed", sum(m in reviewed for m in wanted), total)


def _find_problems(batch, crew, done, names, last_try=False) -> dict[str, str]:
    from .crew import review

    items = {str(i): {"source": m, "translation": done[m]} for i, m in enumerate(batch, 1)}
    for i, markup in enumerate(batch, 1):
        lost = missing_numbers(markup, done[markup])
        left = english_words(done[markup]) if names[0] == "English" else []
        hints = [f"these numbers may be missing: {', '.join(lost)}"] if lost else []
        hints += [f"these English words are still there: {', '.join(left)}"] if left else []
        if hints:
            items[str(i)]["check"] = "; ".join(hints)
    try:
        problems = review(crew, items, *names)
    except (BadReply, TooLong):
        if len(batch) == 1:
            return {batch[0]: NOT_REVIEWED} if last_try else _find_problems(batch, crew, done, names, True)
        middle = len(batch) // 2
        return {
            **_find_problems(batch[:middle], crew, done, names),
            **_find_problems(batch[middle:], crew, done, names),
        }
    found = {batch[int(k) - 1]: problem for k, problem in problems.items()}
    for markup in batch:
        copied = untranslated_part(markup, done[markup])
        if copied:  # certain enough not to leave it to the reviewer
            found[markup] = f'part of the text is not translated, starting at "{copied}"'
            continue
        left = leftover_words(markup, done[markup], names)
        if left:
            problem = f"still in {names[0]}, translate it: {', '.join(left)}"
            found[markup] = f"{found[markup]} Also {problem}" if markup in found else problem
    return found


def _revise(batch, problems, crew, done, names) -> list[str]:
    """Apply corrections that pass the checks and do not lose anything the draft had."""
    from .crew import correct

    items = {
        str(i): {"source": m, "translation": done[m], "problem": problems[m]} for i, m in enumerate(batch, 1)
    }
    try:
        answers = correct(crew, items, *names)
    except (BadReply, TooLong):
        return []
    accepted = []
    for key, answer in answers.items():
        markup = batch[int(key) - 1]
        draft = done[markup]
        if (
            answer != draft
            and problem_with(markup, answer) is None
            and check_markup(markup, answer) <= check_markup(markup, draft)
            and len(missing_numbers(markup, answer)) <= len(missing_numbers(markup, draft))
        ):
            done[markup] = answer
            accepted.append(markup)
    return accepted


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
