"""Free ways to translate text.

``argos`` runs small open-source models on this computer: no key, no account,
no limits. The others are chat models reached through one OpenAI-style API.
"""

from __future__ import annotations

import json
import os
import re
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests

ARGOS_INDEX = "https://raw.githubusercontent.com/argosopentech/argospm-index/main/index.json"
QWEN_REPLY = 900  # tokens; Groq allows Qwen 1,000 a minute and refuses requests that could need more
LONGEST_WAIT = 90  # seconds; a longer wait means a daily limit, so pause instead


class ProviderError(Exception):
    """The provider cannot be used as configured. Retrying will not help."""


class Paused(Exception):
    """A quota or outage stopped the work. Progress is saved; run again later."""


class TooLong(Exception):
    """The request or the reply did not fit. Send less text."""


class BadReply(Exception):
    """The model answered with something that is not the requested JSON."""


@dataclass(frozen=True)
class Service:
    url: str
    model: str
    key_name: str | None
    signup: str


SERVICES = {
    "groq": Service(
        "https://api.groq.com/openai/v1",
        "openai/gpt-oss-120b",
        "GROQ_API_KEY",
        "https://console.groq.com/keys",
    ),
    "openrouter": Service(
        "https://openrouter.ai/api/v1",
        "openrouter/free",
        "OPENROUTER_API_KEY",
        "https://openrouter.ai/keys",
    ),
    "gemini": Service(
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "gemini-flash-latest",
        "GEMINI_API_KEY",
        "https://aistudio.google.com/apikey",
    ),
    "ollama": Service("http://localhost:11434/v1", "qwen3:4b", None, "https://ollama.com/download"),
}


class ChatProvider:
    """Any OpenAI-compatible chat endpoint."""

    keeps_markup = True
    batch_characters = 3500

    def __init__(self, name, model=None, url=None, session=None, sleep=time.sleep, key=None):
        service = SERVICES[name]
        self.name = name
        self.model = model or service.model
        self.url = (url or service.url).rstrip("/")
        self.key = key or (os.getenv(service.key_name, "") if service.key_name else "")
        self.session = session or requests.Session()
        self.sleep = sleep
        self.tokens = 0
        self.small_replies = name == "groq" and "qwen" in self.model
        if self.small_replies:
            self.batch_characters = 1200
        if service.key_name and not self.key:
            raise ProviderError(
                f"{service.key_name} is not set. Get a free key at {service.signup} "
                "and put it in a .env file, or use --provider argos, which needs no key."
            )

    def chat(self, messages: list[dict], attempts: int = 4) -> str:
        """Send a conversation to the model and return its answer."""
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        body = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
        }
        if self.name == "groq" and "gpt-oss" in self.model:
            # Its hidden thinking counts as part of the reply. With the default settings it can
            # use up the whole reply and leave no room for the translation.
            body["reasoning_effort"] = "low"
            body["max_completion_tokens"] = 5000
        if self.small_replies:
            body["max_completion_tokens"] = QWEN_REPLY
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        problem = ""
        for attempt in range(attempts):
            wait = 2**attempt * 2
            try:
                r = self.session.post(f"{self.url}/chat/completions", json=body, headers=headers, timeout=180)
            except requests.ConnectionError as e:
                if self.name == "ollama":
                    raise ProviderError(
                        "Ollama is not running. Install it from https://ollama.com/download, "
                        f"then run: ollama pull {self.model}"
                    ) from e
                problem = "no connection"
            except requests.Timeout:
                problem = "timed out"
            else:
                detail = r.text[:300]
                if r.status_code == 200:
                    data = r.json()
                    if "choices" in data:
                        self.tokens += (data.get("usage") or {}).get("total_tokens", 0)
                        choice = data["choices"][0]
                        if choice.get("finish_reason") == "length":
                            raise TooLong("the reply was cut off")
                        answer = choice["message"].get("content")
                        if not answer:
                            raise BadReply("the reply was empty")
                        return answer
                    problem = f"no answer: {detail}"
                elif r.status_code == 413:
                    raise TooLong(detail)
                elif r.status_code == 429:
                    if "request too large" in detail.lower():
                        raise TooLong(detail)
                    problem = f"rate limit: {detail}"
                    wait = _retry_after(r, wait)
                    if wait > LONGEST_WAIT or re.search(r"per[ -]?day|daily|\b[TR]PD\b", detail, re.I):
                        raise Paused(problem)
                elif r.status_code >= 500 or r.status_code == 408:
                    problem = f"server error {r.status_code}"
                else:
                    raise ProviderError(f"{self.name} refused the request ({r.status_code}): {detail}")
            if attempt < attempts - 1:
                self.sleep(wait)
        raise Paused(f"{self.name}: {problem}")


def _retry_after(response, default: float) -> float:
    try:
        return float(response.headers.get("retry-after", "")) + 1
    except ValueError:
        return default


def parse_reply(reply: str) -> dict:
    """Read the JSON object out of a reply, ignoring reasoning and code fences."""
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
    start, end = reply.find("{"), reply.rfind("}")
    try:
        data = json.loads(reply[start : end + 1], strict=False)
    except ValueError as e:
        raise BadReply("the reply was not valid JSON") from e
    if not isinstance(data, dict):
        raise BadReply("the reply was not a JSON object")
    return data


class ArgosProvider:
    """Offline open-source models from the Argos Translate project."""

    name = "argos"
    keeps_markup = False
    batch_characters = 3500
    tokens = 0

    def __init__(self, source_code: str | None, target_code: str | None, cache=None, say=print):
        if not source_code or not target_code:
            raise ProviderError("The offline translator does not know that language.")
        self.model = f"{source_code}-{target_code}"
        root = Path(cache or os.getenv("AGENT_TRANSLATOR_CACHE") or Path.home() / ".cache/agent-translator")
        folder = root / "argos" / self.model
        if not (folder / "ready").exists():
            self._download(folder, source_code, target_code, say)

        import ctranslate2
        import sentencepiece

        model = next(folder.rglob("model.bin")).parent
        tokenizer = next(folder.rglob("sentencepiece.model"), None)
        if tokenizer is None:
            raise ProviderError(f"The offline model {self.model} uses an unsupported format.")
        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer))
        self.engine = ctranslate2.Translator(
            str(model), device="cpu", compute_type="int8", intra_threads=min(4, os.cpu_count() or 1)
        )

    @staticmethod
    def _download(folder: Path, source: str, target: str, say) -> None:
        try:
            index = requests.get(ARGOS_INDEX, timeout=30)
            index.raise_for_status()
            found = [p for p in index.json() if (p["from_code"], p["to_code"]) == (source, target)]
            if not found:
                raise ProviderError(
                    f"There is no offline model for {source} to {target}. "
                    "Use a hosted provider such as --provider groq."
                )
            say(f"Downloading the offline {source}-{target} model (once)...")
            folder.mkdir(parents=True, exist_ok=True)
            archive = folder / "model.zip"
            with requests.get(found[-1]["links"][0], stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(archive, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
        except requests.RequestException as e:
            raise ProviderError(f"Could not download the offline model: {e}") from e
        with zipfile.ZipFile(archive) as z:
            # The sentence-splitting data in the package is not needed.
            z.extractall(folder, [n for n in z.namelist() if "/stanza/" not in n])
        archive.unlink()
        (folder / "ready").touch()

    def translate_plain(self, texts: list[str]) -> list[str]:
        tokens = [self.tokenizer.encode(t, out_type=str) for t in texts]
        results = self.engine.translate_batch(
            tokens, beam_size=4, max_batch_size=1024, batch_type="tokens",
            replace_unknowns=True, max_decoding_length=512, repetition_penalty=1.1,
        )  # fmt: skip
        # Joining pieces by hand keeps words the model copied from the source.
        return ["".join(r.hypotheses[0]).replace("\u2581", " ").strip() for r in results]


def make_provider(name, source, target, model=None, url=None, say=print):
    """Build a provider. ``auto`` uses a hosted key if you set one, otherwise works offline."""
    if name == "auto":
        name = next((n for n, s in SERVICES.items() if s.key_name and os.getenv(s.key_name)), "argos")
    if name == "argos":
        return ArgosProvider(source[1], target[1], say=say)
    return ChatProvider(name, model, url)
