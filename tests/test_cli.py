from click.testing import CliRunner

from agent_translator import cli as cli_module
from agent_translator.providers import Paused


def invoke(monkeypatch, provider, *args):
    monkeypatch.setattr(cli_module, "make_provider", lambda *a, **k: provider)
    return CliRunner().invoke(cli_module.cli, [str(a) for a in args])


def test_success_and_comparison(paper, tmp_path, fake_chat, monkeypatch):
    out = tmp_path / "o.docx"
    result = invoke(monkeypatch, fake_chat(), "translate", paper, "-t", "hi", "-o", out)
    assert result.exit_code == 0 and "Done" in result.output
    assert "English to Hindi" in result.output


def test_failures_have_their_own_exit_codes(paper, tmp_path, fake_chat, monkeypatch):
    def pause(call, texts, out):
        raise Paused("daily limit")

    args = ("translate", paper, "-t", "Hindi", "-o", tmp_path / "o.docx")
    assert invoke(monkeypatch, fake_chat(pause), *args).exit_code == 3
    assert invoke(monkeypatch, fake_chat(lambda c, t, o: {}), *args).exit_code == 2


def test_other_file_types_are_refused(tmp_path, fake_chat, monkeypatch):
    pdf = tmp_path / "a.pdf"
    pdf.write_text("x")
    result = invoke(monkeypatch, fake_chat(), "translate", pdf, "-t", "Hindi")
    assert result.exit_code == 1 and "Only .docx" in result.output
