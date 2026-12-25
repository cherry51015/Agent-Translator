import base64
import io
import os
import re
import time
import zipfile

import pytest
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import RGBColor
from fastapi.testclient import TestClient

from agent_translator import web
from agent_translator.preview import preview
from agent_translator.providers import Paused, ProviderError

WORD = "application/octet-stream"


@pytest.fixture
def site(monkeypatch, fake_chat):
    """The website with a fake model. ``site.fail`` can hold an error for each model."""
    web.jobs.clear()
    web.used_today.update(day="", visitors={})
    monkeypatch.setattr(web, "OWNER_MODE", False)
    client = TestClient(web.app)
    client.keys, client.fail = [], {}

    def provider(name, model=None, key=None):
        client.keys.append(key)
        if model in client.fail:
            raise client.fail[model]
        return fake_chat()

    monkeypatch.setattr(web, "ChatProvider", provider)
    return client


def send(site, data, target="Spanish", **form):
    return site.post(
        "/api/jobs", files={"file": ("my paper.docx", data, WORD)}, data={"target": target, **form}
    )


def finish(site, response):
    assert response.status_code == 202, response.text
    url = f"/api/jobs/{response.json()['id']}"
    for _ in range(200):
        status = site.get(url).json()
        if status["state"] in ("done", "failed"):
            return url, status
        time.sleep(0.05)
    raise AssertionError("the job never finished")


def docx_with(paragraphs):
    doc = Document()
    for text in paragraphs:
        doc.add_paragraph(text)
    data = io.BytesIO()
    doc.save(data)
    return data.getvalue()


def test_upload_translate_and_download(site, paper):
    url, status = finish(site, send(site, paper.read_bytes()))
    assert status["state"] == "done" and status["engine"] == "agents"
    bold = [r["text"] for b in status["result"]["translated"] for r in b.get("runs", []) if r["bold"]]
    assert bold == ["second"]
    reply = site.get(url + "/file")
    assert "my%20paper_spanish.docx" in reply.headers["content-disposition"]
    assert "La " in Document(io.BytesIO(reply.content)).paragraphs[1].text


@pytest.mark.parametrize("data", [b"hello", b"PK\x03\x04broken"])
def test_files_that_are_not_word_documents_are_refused(site, data):
    assert send(site, data).status_code == 400


def test_a_zip_that_unpacks_to_something_huge_is_refused(site, monkeypatch):
    monkeypatch.setattr(web, "MAX_UNPACKED", 1000)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", "a" * 5000)
    assert send(site, data.getvalue()).status_code == 413


def test_long_documents_need_your_own_key(site):
    data = docx_with(f"Paragraph number {i}" for i in range(web.FREE_PARAGRAPHS + 1))
    refused = send(site, data)
    assert refused.status_code == 413 and "free Groq key" in refused.json()["detail"]
    assert not web.jobs
    url, status = finish(site, send(site, data, key="gsk_visitor"))
    assert status["state"] == "done" and site.keys == ["gsk_visitor"]


def test_a_visitors_key_is_forgotten_and_never_shown(site, paper):
    url, _ = finish(site, send(site, paper.read_bytes(), key="gsk_visitor"))
    job = next(iter(web.jobs.values()))
    assert job.key == "" and "gsk_visitor" not in repr(job) + site.get(url).text


def test_free_use_is_limited_per_visitor(site, paper):
    for _ in range(web.FREE_PER_VISITOR):
        finish(site, send(site, paper.read_bytes()))
    assert send(site, paper.read_bytes()).status_code == 429


def test_smaller_model_takes_over_when_the_first_is_used_up(site, paper):
    site.fail[web.MODELS[0]] = Paused("daily limit")
    assert finish(site, send(site, paper.read_bytes()))[1]["engine"] == "agents"


def test_offline_model_takes_over_when_all_limits_are_used_up(site, paper, monkeypatch):
    class Offline:
        name, model, keeps_markup, tokens = "argos", "en-es", False, 0
        batch_characters = 3500

        def __init__(self, *args, **kwargs):
            pass

        def translate_plain(self, texts):
            return ["es: " + t for t in texts]

    monkeypatch.setattr(web, "ArgosProvider", Offline)
    site.fail = {m: Paused("daily limit") for m in web.MODELS}
    status = finish(site, send(site, paper.read_bytes()))[1]
    assert status["state"] == "done" and status["engine"] == "offline"


def test_a_bad_visitor_key_is_explained_without_details(site, paper):
    site.fail[web.MODELS[0]] = ProviderError("groq refused (401): secret detail")
    status = finish(site, send(site, paper.read_bytes(), key="gsk_wrong"))[1]
    assert status["state"] == "failed" and status["error"] == "Groq did not accept that key."


def test_unknown_jobs_and_languages(site, paper):
    assert site.get("/api/jobs/nope").status_code == 404
    assert send(site, paper.read_bytes(), target="Klingon").status_code == 400


def test_old_files_are_deleted(site, paper):
    finish(site, send(site, paper.read_bytes()))
    job = next(iter(web.jobs.values()))
    job.created -= web.KEEP_SECONDS + 1
    web.remove_old_jobs()
    assert not web.jobs and not job.folder.exists()


def test_the_owner_has_no_demo_limits(site, monkeypatch):
    monkeypatch.setattr(web, "OWNER_MODE", True)
    data = docx_with(f"Paragraph number {i}" for i in range(40))
    for _ in range(web.FREE_PER_VISITOR + 1):
        assert finish(site, send(site, data))[1]["state"] == "done"
    assert site.get("/api/info").json()["limited"] is False


def test_very_long_paragraphs_skip_the_model_with_short_replies(site):
    site.fail["qwen/qwen3.8-27b"] = ProviderError("should not be asked")
    data = docx_with(["The garden is quiet. " * 100])
    assert finish(site, send(site, data))[1]["engine"] == "agents"


def test_files_left_by_a_restart_are_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(web.tempfile, "gettempdir", lambda: str(tmp_path))
    names = ["agent-translator-old", "agent-translator-new", "something-else"]
    for name in names:
        (tmp_path / name).mkdir()
    for name in ("agent-translator-old", "something-else"):
        os.utime(tmp_path / name, (0, 0))
    web.remove_old_jobs()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["agent-translator-new", "something-else"]


def test_hindi_starts_with_the_model_that_does_it_best(site):
    site.fail[web.FIRST_FOR["Hindi"]] = ProviderError("asked first")
    data = docx_with(["The garden."])
    assert finish(site, send(site, data, target="Hindi", key="my-key"))[1]["state"] == "failed"
    assert finish(site, send(site, data, target="French", key="my-key"))[1]["state"] == "done"


def test_the_preview_shows_pictures_colours_and_lines(tmp_path):
    doc = Document()
    heading = doc.add_paragraph()
    heading.add_run("Green heading").font.color.rgb = RGBColor(0x1B, 0x43, 0x32)
    borders = OxmlElement("w:pBdr")
    line = OxmlElement("w:bottom")
    line.set(qn("w:val"), "single")
    line.set(qn("w:color"), "B7E4C7")
    borders.append(line)
    heading._p.get_or_add_pPr().append(borders)
    pixel = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    doc.add_picture(io.BytesIO(base64.b64decode(pixel)))
    cell = doc.add_table(1, 1).cell(0, 0)
    cell.text = "White on green"
    shade = OxmlElement("w:shd")
    shade.set(qn("w:fill"), "1B4332")
    cell._tc.get_or_add_tcPr().append(shade)
    doc.save(tmp_path / "a.docx")

    pictures = {}
    first, picture, table = preview(tmp_path / "a.docx", pictures)
    assert first["runs"][0]["color"] == "#1B4332" and first["line"] == "#B7E4C7"
    assert pictures[picture["pictures"][0]["id"]] == f"data:image/png;base64,{pixel}"
    assert table["rows"][0][0]["fill"] == "#1B4332"


def test_browsers_always_check_for_a_newer_page(site):
    for path in ("/", "/app.js", "/style.css"):
        reply = site.get(path)
        assert reply.status_code == 200 and reply.headers["cache-control"] == "no-cache"


def test_every_sample_on_the_page_fits_the_free_limits(site):
    names = re.findall(r'data-sample="([^"]+)"', site.get("/").text)
    assert len(names) == 3
    for name in names:
        reply = site.get(f"/samples/{name}")
        assert finish(site, send(site, reply.content))[1]["state"] == "done", name
