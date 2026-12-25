"""The demo website: upload a DOCX, watch the progress, download the translation.

Start it with:  uvicorn agent_translator.web:app
"""

from __future__ import annotations

import io
import logging
import os
import shutil
import tempfile
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .document import DocxFile
from .languages import resolve
from .preview import preview
from .providers import ArgosProvider, ChatProvider, Paused, ProviderError
from .translator import translate_file

load_dotenv(find_dotenv(usecwd=True))
log = logging.getLogger("agent_translator.web")

# Tried in this order. Qwen translates best, but its replies are too short for very long paragraphs.
MODELS = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"]
FIRST_FOR = {"Hindi": "openai/gpt-oss-120b"}  # here Qwen confused words such as ultraviolet and infrared
LONGEST_FOR_QWEN = 1500  # characters in one paragraph
LANGUAGES = ["Spanish", "French", "Hindi", "German", "Italian", "Portuguese"]
MAX_BYTES = 5_000_000
MAX_UNPACKED = 60_000_000  # a DOCX is a zip file, and a small one can hide gigabytes
FREE_PARAGRAPHS, FREE_CHARACTERS = 60, 6_000  # with the site's own key
OWN_KEY_CHARACTERS = 80_000  # with the visitor's key
FREE_PER_DAY = int(os.getenv("FREE_PER_DAY", "15"))  # for all visitors together
FREE_PER_VISITOR = 3
# For your own computer only: on a public site, visitors could use up your Groq limit.
OWNER_MODE = os.getenv("OWNER_MODE", "").lower() in ("1", "true", "yes")
MAX_WAITING = 5
KEEP_SECONDS = 3600
PREFIX = "agent-translator-"  # of the folders for uploaded files


@dataclass
class Job:
    folder: Path
    name: str
    target: tuple
    key: str = field(repr=False)  # the visitor's key, held in memory until the job ends
    longest: int = 0  # characters in the longest paragraph
    created: float = field(default_factory=time.time)
    state: str = "waiting"  # waiting, working, done or failed
    stage: str = ""
    done: int = 0
    total: int = 0
    engine: str = ""
    error: str = ""
    result: dict | None = None


jobs: dict[str, Job] = {}
used_today: dict = {"day": "", "visitors": {}}
worker = ThreadPoolExecutor(max_workers=1)  # one at a time keeps memory and rate limits calm
app = FastAPI(title="Agent Translator", docs_url=None, redoc_url=None)


def describe(report, source_path, output_path) -> dict:
    """What the page needs to show a result."""
    pictures = {}
    return {
        "original": preview(source_path, pictures),
        "translated": preview(output_path, pictures),
        "pictures": pictures,
        "glossary": report.glossary,
        "corrections": report.corrections,
        "untranslated": report.failed,
        "check": [{"reason": reason, "text": text[:160]} for reason, text in report.review],
        "review_stopped": bool(report.paused),
        "before": report.before,
        "after": report.after,
    }


def run(job: Job) -> None:
    source, output = job.folder / "in.docx", job.folder / "out.docx"

    def show(stage, done, total):
        job.stage, job.done, job.total = stage, done, total

    def translate(provider):
        job.engine = "offline" if provider.name == "argos" else "agents"
        return translate_file(source, output, provider, resolve("English"), job.target, show)

    job.state, own_key = "working", bool(job.key)
    try:
        report = None
        first = FIRST_FOR.get(job.target[0])
        for model in sorted(MODELS, key=lambda m: m != first):  # the others keep their order
            if "qwen" in model and job.longest > LONGEST_FOR_QWEN:
                continue
            try:
                report = translate(ChatProvider("groq", model, key=job.key or None))
                break
            except Paused:
                continue  # each model has its own daily limit
            except ProviderError:
                if own_key:
                    raise
                break
        if report is None:
            if own_key:
                raise Paused
            # The shared free limits are used up, so the small offline model takes over.
            report = translate(ArgosProvider("en", job.target[1], say=log.info))
        job.result = describe(report, source, output)
        job.state = "done"
    except Paused:
        job.state, job.error = "failed", "Your Groq key has reached its limit. Try again later."
    except ProviderError:
        job.state = "failed"
        job.error = (
            "Groq did not accept that key." if own_key else "The translator is not available right now."
        )
    except Exception:
        log.exception("job failed")
        job.state, job.error = "failed", "This document could not be translated."
    finally:
        job.key = ""


def check_document(data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if sum(i.file_size for i in z.infolist()) > MAX_UNPACKED:
                raise HTTPException(413, "This document is too large.")
            if "word/document.xml" not in z.namelist():
                raise HTTPException(400, "This is not a Word document (.docx).")
    except zipfile.BadZipFile:
        raise HTTPException(400, "This is not a Word document (.docx).") from None


def count_free_use(visitor: str) -> None:
    today = time.strftime("%Y-%m-%d")
    if used_today["day"] != today:
        used_today.update(day=today, visitors={})
    visitors = used_today["visitors"]
    if visitors.get(visitor, 0) >= FREE_PER_VISITOR or sum(visitors.values()) >= FREE_PER_DAY:
        raise HTTPException(
            429, "Today's free translations are used up. Paste your own free Groq key to continue."
        )
    visitors[visitor] = visitors.get(visitor, 0) + 1


def remove_old_jobs() -> None:
    for job_id, job in list(jobs.items()):
        if job.state in ("done", "failed") and time.time() - job.created > KEEP_SECONDS:
            shutil.rmtree(job.folder, ignore_errors=True)
            del jobs[job_id]
    # Files from before a restart have no job any more.
    in_use = {job.folder for job in jobs.values()}
    for folder in Path(tempfile.gettempdir()).glob(PREFIX + "*"):
        if folder not in in_use and time.time() - folder.stat().st_mtime > KEEP_SECONDS:
            shutil.rmtree(folder, ignore_errors=True)


@app.middleware("http")
async def always_check_for_updates(request: Request, call_next):
    """Browsers may keep a copy of the page, but must ask whether it is still the newest."""
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/api/info")
def info():
    remove_old_jobs()
    return {
        "languages": LANGUAGES,
        "limited": not OWNER_MODE,
        "free_paragraphs": FREE_PARAGRAPHS,
        "free_characters": FREE_CHARACTERS,
    }


@app.post("/api/jobs", status_code=202)
def create_job(request: Request, file: UploadFile, target: str = Form(), key: str = Form("")):
    remove_old_jobs()
    key = key.strip()
    if target not in LANGUAGES:
        raise HTTPException(400, "Choose one of the listed languages.")
    if len(key) > 200 or not key.isascii() or any(c.isspace() for c in key):
        raise HTTPException(400, "That does not look like a Groq key.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 5 MB.")
    check_document(data)
    if sum(j.state in ("waiting", "working") for j in jobs.values()) >= MAX_WAITING:
        raise HTTPException(503, "Several documents are waiting. Try again in a few minutes.")

    folder = Path(tempfile.mkdtemp(prefix=PREFIX))
    try:
        (folder / "in.docx").write_bytes(data)
        try:
            texts = [s.plain for s in DocxFile(folder / "in.docx").segments]
        except Exception:
            raise HTTPException(400, "This Word document could not be read.") from None
        size = sum(map(len, texts))
        if not texts:
            raise HTTPException(400, "There is no text in this document.")
        if (key or OWNER_MODE) and size > OWN_KEY_CHARACTERS:
            raise HTTPException(413, f"Documents can have up to {OWN_KEY_CHARACTERS:,} characters here.")
        if not key and not OWNER_MODE:
            if len(texts) > FREE_PARAGRAPHS or size > FREE_CHARACTERS:
                raise HTTPException(
                    413,
                    f"This document has {len(texts)} paragraphs and {size:,} characters. The free demo takes "
                    f"up to {FREE_PARAGRAPHS} paragraphs and {FREE_CHARACTERS:,} characters. "
                    "For longer documents, paste a free Groq key into the box under the Translate button.",
                )
            count_free_use(request.client.host if request.client else "")
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True)
        raise

    job_id = uuid.uuid4().hex
    name = Path(file.filename or "document.docx").stem[:80]
    longest = max(map(len, texts))
    jobs[job_id] = Job(folder, name, resolve(target), key, longest)
    worker.submit(run, jobs[job_id])
    return {"id": job_id}


def find_job(job_id: str) -> Job:
    if job_id not in jobs:
        raise HTTPException(404, "This translation is no longer available.")
    return jobs[job_id]


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = find_job(job_id)
    names = ("state", "stage", "done", "total", "engine", "error", "result")
    return {name: getattr(job, name) for name in names}


@app.get("/api/jobs/{job_id}/file")
def job_file(job_id: str):
    job = find_job(job_id)
    if job.state != "done":
        raise HTTPException(409, "The translation is not ready.")
    return FileResponse(job.folder / "out.docx", filename=f"{job.name}_{job.target[0].lower()}.docx")


app.mount("/", StaticFiles(directory=Path(__file__).parent / "site", html=True, check_dir=False))
