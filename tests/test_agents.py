import json

import pytest
from docx import Document

from agent_translator.crew import TranslationCrew, make_glossary, translate
from agent_translator.providers import BadReply, Paused
from agent_translator.terms import frequent_phrases, terms_in
from agent_translator.translator import missing_numbers, translate_file, untranslated_part

EN, ES = ("English", "en"), ("Spanish", "es")


def run(paper, out, provider, **options):
    return translate_file(paper, out, provider, EN, ES, **options)


def test_frequent_phrases_skip_words_that_only_start_sentences():
    texts = [
        "The Words of Gad say so. Thus it ends.",
        "Thus we read the Words of Gad near Qumran.",
        "At Qumran.",
    ]
    found = frequent_phrases(texts)
    assert "Qumran" in found and "Thus" not in found
    assert any("Words of Gad" in f for f in found)


def test_only_needed_terms_are_sent():
    glossary = {"seer": "vidente", "seed": "simiente"}
    assert terms_in(glossary, ["The <g1>Seer</g1> spoke"]) == {"seer": "vidente"}
    assert terms_in(glossary, ["The overseers spoke"]) == {}


def test_glossary_drops_invented_and_malformed_terms(fake_chat):
    reply = {"vision": "visión", "dragon": "dragón", "verses": 7, "The": "", "has": "tiene", "the": "la"}
    crew = TranslationCrew(fake_chat(answer=lambda job, data: reply))
    assert make_glossary(crew, ["The vision verses"], "English", "Spanish") == {"vision": "visión"}


def test_translator_receives_the_glossary_and_your_terms_win(paper, tmp_path, fake_chat):
    provider = fake_chat(answer=lambda job, data: {"vision": "visión"} if job == "glossary" else {})
    report = run(paper, tmp_path / "o.docx", provider, glossary={"vision": "aparición"})
    assert report.glossary == {"vision": "aparición"}
    assert {"vision": "aparición"} in provider.glossaries


def reviewer_that_rejects(times, correction):
    seen = {"reviews": 0}

    def answer(job, data):
        if job == "glossary":
            return {}
        hits = [k for k, i in data["items"].items() if "second" in i["source"]]
        if job == "correct":
            return {k: correction for k in hits}
        if hits and seen["reviews"] < times:
            seen["reviews"] += 1
            return {hits[0]: "wrong word"}
        return {}

    return answer


GOOD = "La <g1>segunda</g1> visión tiene 92 versos."


def test_rejected_paragraph_is_corrected(paper, tmp_path, fake_chat):
    report = run(paper, tmp_path / "o.docx", fake_chat(answer=reviewer_that_rejects(1, GOOD)))
    assert report.corrected == 1 and not report.review
    assert Document(tmp_path / "o.docx").paragraphs[1].text == "La segunda visión tiene 92 versos."


def test_correction_that_loses_a_number_is_refused(paper, tmp_path, fake_chat):
    worse = "La <g1>segunda</g1> visión tiene versos."
    report = run(paper, tmp_path / "o.docx", fake_chat(answer=reviewer_that_rejects(9, worse)))
    assert report.corrected == 0
    assert [r for r, _ in report.review] == ["reviewer: wrong word"]
    assert "92" in Document(tmp_path / "o.docx").paragraphs[1].text


def test_endless_disagreement_stops_and_is_reported(paper, tmp_path, fake_chat):
    calls = []

    def stubborn(job, data):
        calls.append(job)
        if job == "glossary":
            return {}
        if job == "correct":
            return {k: i["translation"] + "!" for k, i in data["items"].items()}
        return {k: "still wrong" for k in data["items"]}

    report = run(paper, tmp_path / "o.docx", fake_chat(answer=stubborn))
    assert calls.count("correct") == 2
    assert {r for r, _ in report.review} == {"reviewer: still wrong"}


def test_unreadable_review_is_reported_not_treated_as_approval(paper, tmp_path, fake_chat):
    def nonsense(job, data):
        raise BadReply("no JSON")

    report = run(paper, tmp_path / "o.docx", fake_chat(answer=nonsense))
    assert report.complete
    assert {r for r, _ in report.review} == {"could not be reviewed"}


def test_pause_during_review_keeps_a_usable_file_and_resumes(paper, tmp_path, fake_chat):
    def limit(job, data):
        if job == "review":
            raise Paused("daily limit")
        return {}

    out = tmp_path / "o.docx"
    first = run(paper, out, fake_chat(answer=limit))
    assert first.complete and first.paused == "daily limit" and out.exists()
    saved = json.loads((tmp_path / "o.docx.progress.json").read_text(encoding="utf-8"))
    assert saved["reviewed"] == {}
    second = fake_chat()
    assert not run(paper, out, second).paused
    assert second.calls == []  # nothing is translated twice


def test_single_pass_uses_no_agents(paper, tmp_path, fake_chat):
    def forbidden(job, data):
        raise AssertionError(job)

    assert run(paper, tmp_path / "o.docx", fake_chat(answer=forbidden), agents=False).complete


def test_a_second_provider_can_review(paper, tmp_path, fake_chat):
    jobs = []
    reviewer = fake_chat(answer=lambda job, data: jobs.append(job) or {})
    run(paper, tmp_path / "o.docx", fake_chat(), reviewer=reviewer)
    assert set(jobs) == {"review"}


def test_every_task_has_the_right_agent(fake_chat):
    crew = TranslationCrew(fake_chat())
    tasks = [crew.glossary_task(), crew.translate_task(), crew.review_task(), crew.correct_task()]
    assert [t.agent for t in tasks] == [
        crew.glossary_agent(), crew.translator_agent(), crew.reviewer_agent(), crew.translator_agent()
    ]  # fmt: skip


def test_document_text_with_braces_reaches_the_model_unchanged(fake_chat):
    provider = fake_chat()
    text = 'Set {source} and {data} to {x: "1"}'
    translate(TranslationCrew(provider), {"1": text}, "English", "Spanish")
    assert provider.calls == [{"1": text}]


def test_one_task_sends_nothing_from_the_task_before(fake_chat):
    seen = []

    class Recorder(fake_chat):
        def chat(self, messages):
            seen.append(str(messages))
            return super().chat(messages)

    crew = TranslationCrew(Recorder())
    translate(crew, {"1": "alpha"}, "English", "Spanish")
    translate(crew, {"1": "beta"}, "English", "Hindi")
    assert len(seen) == 2
    assert "alpha" not in seen[1] and "Spanish" not in seen[1]


def test_a_limit_is_not_retried_by_crewai(paper, tmp_path, fake_chat):
    calls = []

    class Limited(fake_chat):
        def chat(self, messages):
            calls.append(1)
            raise Paused("rate limit: 429, free-models-per-day")

    with pytest.raises(Paused, match="per-day"):
        run(paper, tmp_path / "o.docx", Limited())
    assert len(calls) == 1


HALF = "La <g1>segunda</g1> vision has 92 verses and many of them speak about the end."


def half_translated(calls, texts, out):
    return {k: HALF if "second" in v else out[k] for k, v in texts.items()}


def add_long_sentence(paper):
    doc = Document(paper)
    doc.paragraphs[1].runs[-1].text = " vision has 92 verses and many of them speak about the end."
    doc.save(paper)


def test_untranslated_part_ignores_titles_and_finds_copied_text():
    assert untranslated_part("Alpha – the seer calls upon them", "Alfa – the seer calls upon them")
    assert not untranslated_part("See 1, 45, 57, 60, 61, 93, 94", "Véase 1, 45, 57, 60, 61, 93, 94")
    title = "See Emanuel Tov, The Text Critical Use of the Septuagint, p. 4"
    assert not untranslated_part(title, title.replace("See", "Véase"))


def test_half_translated_paragraph_is_corrected_even_if_the_reviewer_misses_it(paper, tmp_path, fake_chat):
    add_long_sentence(paper)
    good = "La <g1>segunda</g1> visión tiene 92 versos y muchos hablan del fin."

    def answer(job, data):
        return {k: good for k in data["items"]} if job == "correct" else {}

    report = run(paper, tmp_path / "o.docx", fake_chat(edit=half_translated, answer=answer))
    assert report.corrected == 1 and not report.review


def test_half_translated_paragraph_is_reported_without_a_review(paper, tmp_path, fake_chat):
    add_long_sentence(paper)
    report = run(paper, tmp_path / "o.docx", fake_chat(edit=half_translated), agents=False)
    assert [r.split(",")[0] for r, _ in report.review] == ["partly untranslated"]


def test_a_century_in_roman_numerals_is_not_a_missing_number():
    assert missing_numbers("in the 20th century", "en el siglo XX") == []
    assert missing_numbers("in the 20th century", "en el siglo XIX") == ["20"]
    assert missing_numbers("92 verses", "versos") == ["92"]


def test_reviewer_is_told_about_leftover_english_words(paper, tmp_path, fake_chat):
    hints = []

    def answer(job, data):
        if job == "review":
            hints.extend(i.get("check", "") for i in data["items"].values())
        return {}

    def with_leftover(calls, texts, out):
        return {k: v + " which" for k, v in out.items()}

    run(paper, tmp_path / "o.docx", fake_chat(edit=with_leftover, answer=answer))
    assert any("English words are still there" in h for h in hints)


def test_one_unreadable_review_gets_a_second_try(paper, tmp_path, fake_chat):
    replies = []

    def answer(job, data):
        if job == "review" and len(data["items"]) == 1 and not replies:
            replies.append(1)
            raise BadReply("no JSON")
        if job == "review" and len(data["items"]) > 1:
            raise BadReply("no JSON")
        return {}

    assert not run(paper, tmp_path / "o.docx", fake_chat(answer=answer)).review
    assert replies


def test_objections_that_change_nothing_are_ignored():
    from agent_translator.crew import objection

    text = "En 1973 compartió un premio"
    assert objection({"wrong": "En 1973", "right": "En 1973", "why": "Wait, let me check."}, text) == ""
    assert objection({"wrong": "En 1937", "right": "En 1973", "why": "Wrong year."}, text) == ""
    real = objection({"wrong": "premio", "right": "Premio Nobel", "why": "The name is missing."}, text)
    assert real == '"premio" should be "Premio Nobel": The name is missing.'
    rambling = objection({"wrong": "premio", "right": "Premio Nobel", "why": "Let me see. " * 30}, text)
    assert rambling == '"premio" should be "Premio Nobel"'
    assert (
        objection({"wrong": "", "right": "", "why": "A sentence is missing."}, text)
        == "A sentence is missing."
    )


def test_an_unreadable_glossary_gets_a_second_try(paper, tmp_path, fake_chat):
    asked = []

    def answer(job, data):
        if job == "glossary":
            asked.append(1)
            if len(asked) == 1:
                raise BadReply("no JSON")
        return {}

    run(paper, tmp_path / "o.docx", fake_chat(answer=answer))
    assert len(asked) == 2


def test_short_leftovers_are_found():
    from agent_translator.translator import leftover_words

    hindi, spanish = ("English", "Hindi", {}), ("English", "Spanish", {})
    source = "EXECUTIVE SNAPSHOT Modern cities use swales, see Figure 1 and KPI data."
    assert leftover_words(
        source, "EXECUTIVE SNAPSHOT आधुनिक शहर swales का उपयोग करते हैं, Figure 1 और KPI", hindi
    ) == [
        "EXECUTIVE SNAPSHOT",
        "Figure",
        "swales",
    ]
    marked = "<g1>EXECUTIVE SNAPSHOT</g1><x1/>Modern cities"
    assert leftover_words(marked, "<g1>EXECUTIVE SNAPSHOT</g1><x1/>आधुनिक शहर", hindi) == [
        "EXECUTIVE SNAPSHOT"
    ]
    assert leftover_words(source, "RESUMEN Las ciudades, véase Figure 1 y KPI", spanish) == ["Figure"]
    assert leftover_words(source, "SYNTHÈSE Les villes, voir Figure 1", ("English", "French", {})) == []
    assert leftover_words(source, "सारांश: आधुनिक शहर, चित्र 1 और KPI डेटा", hindi) == []


def test_kept_names_and_links_are_not_leftovers():
    from agent_translator.translator import leftover_words

    source = "The bee Apis mellifera is described at www.example.com/bees by Karl von Frisch."
    names = ("English", "Hindi", {"Apis mellifera": "Apis mellifera"})
    assert leftover_words(source, "मधुमक्खी Apis mellifera का वर्णन www.example.com/bees पर है।", names) == []


def test_a_leftover_label_is_sent_back(paper, tmp_path, fake_chat):
    seen = []

    def edit(call, texts, out):
        return {k: v + " EXECUTIVE SNAPSHOT" if "EXECUTIVE" in texts[k] else v for k, v in out.items()}

    def answer(job, data):
        if job == "correct":
            seen.extend(i["problem"] for i in data["items"].values())
        return {}

    doc = Document()
    doc.add_paragraph("EXECUTIVE SNAPSHOT The city is green.")
    doc.save(tmp_path / "label.docx")
    report = run(tmp_path / "label.docx", tmp_path / "o.docx", fake_chat(edit=edit, answer=answer))
    assert seen and "EXECUTIVE SNAPSHOT" in seen[0]
    assert report.review and "EXECUTIVE SNAPSHOT" in report.review[0][0]
