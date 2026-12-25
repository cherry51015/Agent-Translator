import json

import pytest
from docx import Document

from agent_translator.providers import Paused, TooLong
from agent_translator.translator import missing_numbers, problem_with, translate_file

EN, HI = ("English", "en"), ("Hindi", "hi")


def run(paper, out, provider, target=HI):
    return translate_file(paper, out, provider, EN, target)


def test_complete_translation(paper, tmp_path, fake_chat):
    out = tmp_path / "out.docx"
    report = run(paper, out, fake_chat())
    assert report.complete and not report.review
    assert report.before["tables"] == report.after["tables"] == 1
    assert Document(out).tables[0].cell(0, 0).text.endswith("ñ")
    assert not list(tmp_path.glob("*.progress.json*"))


def test_quota_pause_then_resume_does_not_repeat_work(paper, tmp_path, fake_chat, monkeypatch):
    monkeypatch.setattr(fake_chat, "batch_characters", 30)

    def stop(call, texts, out):
        if call == 3:
            raise Paused("daily limit")
        return out

    first, out = fake_chat(stop), tmp_path / "out.docx"
    with pytest.raises(Paused):
        run(paper, out, first)
    assert not out.exists()
    saved = json.loads((tmp_path / "out.docx.progress.json").read_text(encoding="utf-8"))["done"]
    second = fake_chat()
    assert run(paper, out, second).complete
    assert not set(saved) & {t for call in second.calls for t in call.values()}


def test_progress_is_not_reused_for_another_language(paper, tmp_path, fake_chat):
    out = tmp_path / "out.docx"
    partial = {"identity": {"target": "French"}, "done": {"Chapter 2": "Chapitre 2"}}
    (tmp_path / "out.docx.progress.json").write_text(json.dumps(partial), encoding="utf-8")
    run(paper, out, fake_chat())
    assert "Chapitre" not in Document(out).paragraphs[0].text


def test_damaged_progress_file_is_ignored(paper, tmp_path, fake_chat):
    (tmp_path / "out.docx.progress.json").write_text('{"identity": ', encoding="utf-8")
    assert run(paper, tmp_path / "out.docx", fake_chat()).complete


def test_untranslated_text_is_reported_not_hidden(paper, tmp_path, fake_chat):
    def broken(call, texts, out):
        return {k: "" if "Chapter" in v else out[k] for k, v in texts.items()}

    report = run(paper, tmp_path / "out.docx", fake_chat(broken))
    assert report.failed == ["Chapter 2"]
    assert not report.complete
    assert (tmp_path / "out.docx.progress.json").exists()


def test_one_bad_paragraph_is_retried_alone(paper, tmp_path, fake_chat):
    def drop_tag(call, texts, out):
        return {k: v.replace("<g1>", "").replace("</g1>", "") for k, v in out.items()} if call == 1 else out

    provider = fake_chat(drop_tag)
    assert run(paper, tmp_path / "out.docx", provider).complete
    assert all(len(call) == 1 for call in provider.calls[1:])


def test_cut_off_reply_is_split_not_accepted(paper, tmp_path, fake_chat):
    def limit(call, texts, out):
        if len(texts) > 1:
            raise TooLong("cut off")
        return out

    assert run(paper, tmp_path / "out.docx", fake_chat(limit)).complete


def test_lost_bold_keeps_the_translation(paper, tmp_path, fake_chat):
    def never_bold(call, texts, out):
        return {k: v.replace("<g1>", "").replace("</g1>", "") for k, v in out.items()}

    report = run(paper, tmp_path / "out.docx", fake_chat(never_bold))
    assert report.complete
    assert report.lost_formats == 2


def test_unchanged_prose_fails_but_a_citation_is_allowed():
    prose = "The seer turns his face towards the audience."
    citation = "Oded Irshai, Dating the Eschaton, Leiden: Brill, 2000, pp. 113-153."
    assert problem_with(prose, prose) == "not translated"
    assert problem_with(citation, citation) is None


def test_offline_model_that_copies_headings_is_asked_again(paper, tmp_path):
    class Offline:
        name, model, keeps_markup, tokens = "argos", "en-es", False, 0
        batch_characters = 3500

        def translate_plain(self, texts):
            return [t if t[0].isupper() else "minúscula " + t for t in texts]

    report = run(paper, tmp_path / "out.docx", Offline())
    assert "Minúscula source text" not in report.failed
    assert Document(tmp_path / "out.docx").paragraphs[1].text.startswith("Minúscula")


def test_estimates_are_counted_across_a_resume(paper, tmp_path):
    class Offline:
        name, model, keeps_markup, tokens = "argos", "en-hi", False, 0
        batch_characters = 30
        calls, stop_at = 0, 3

        def translate_plain(self, texts):
            self.calls += 1
            if self.calls == self.stop_at:
                raise KeyboardInterrupt
            return [f"zz {len(t)} 92 zz" for t in texts]

    whole = run(paper, tmp_path / "a.docx", type("Steady", (Offline,), {"stop_at": 0})()).estimated_tags
    with pytest.raises(KeyboardInterrupt):
        run(paper, tmp_path / "b.docx", Offline())
    assert (
        run(paper, tmp_path / "b.docx", type("Steady", (Offline,), {"stop_at": 0})()).estimated_tags
        == whole
        > 0
    )


def test_original_is_never_overwritten(paper, fake_chat):
    with pytest.raises(ValueError):
        run(paper, paper, fake_chat())


def test_missing_numbers():
    assert missing_numbers("In 1948<x1/>, 12 men", "En 1948, hombres<x1/>") == ["12"]
    assert missing_numbers("verse 64", "पद ६४") == []
