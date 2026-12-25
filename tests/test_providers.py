import pytest
import requests

from agent_translator.providers import (
    BadReply,
    ChatProvider,
    Paused,
    ProviderError,
    TooLong,
    make_provider,
    parse_reply,
)


class Reply:
    def __init__(self, status=200, content="{}", finish="stop", headers=None, text=""):
        self.status_code, self.headers, self.text = status, headers or {}, text
        self.body = {
            "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"total_tokens": 5},
        }

    def json(self):
        return self.body


class Session:
    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def post(self, url, **kwargs):
        self.sent.append((url, kwargs))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def build(*replies):
        waits = []
        provider = ChatProvider("groq", session=Session(*replies), sleep=waits.append)
        provider.waits = waits
        return provider

    return build


def ask(provider):
    return provider.chat([{"role": "user", "content": "Hello"}])


def test_successful_request(groq):
    provider = groq(Reply(content="नमस्ते"))
    assert ask(provider) == "नमस्ते"
    url, sent = provider.session.sent[0]
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert sent["json"]["messages"] == [{"role": "user", "content": "Hello"}]
    assert provider.tokens == 5


def test_groq_reasoning_leaves_room_for_the_translation(groq):
    provider = groq(Reply(content="a"))
    ask(provider)
    body = provider.session.sent[0][1]["json"]
    assert body["reasoning_effort"] == "low" and body["max_completion_tokens"] == 5000


def test_short_rate_limit_waits_as_told(groq):
    provider = groq(Reply(429, headers={"retry-after": "7"}), Reply(content="a"))
    assert ask(provider) == "a"
    assert provider.waits == [8]


@pytest.mark.parametrize(
    "reply",
    [Reply(429, headers={"retry-after": "4000"}), Reply(429, text="Limit reached: free-models-per-day")],
)
def test_daily_limit_pauses_without_retrying(groq, reply):
    provider = groq(reply)
    with pytest.raises(Paused):
        ask(provider)
    assert len(provider.session.sent) == 1


def test_outage_pauses_after_retries(groq):
    provider = groq(Reply(503), requests.Timeout(), Reply(500), Reply(503))
    with pytest.raises(Paused):
        ask(provider)
    assert len(provider.session.sent) == 4


def test_bad_key_stops_at_once(groq):
    with pytest.raises(ProviderError):
        ask(groq(Reply(401, text="invalid key")))


def test_cut_off_and_oversized_requests(groq):
    for reply in (Reply(finish="length"), Reply(413)):
        with pytest.raises(TooLong):
            ask(groq(reply))


def test_empty_reply_is_not_an_answer(groq):
    with pytest.raises(BadReply):
        ask(groq(Reply(content="")))


def test_missing_key_explains_the_free_options(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="argos"):
        ChatProvider("groq")


def test_auto_prefers_a_key_that_is_set(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    assert make_provider("auto", ("English", "en"), ("Hindi", "hi")).name == "openrouter"


def test_replies_with_reasoning_or_nonsense():
    assert parse_reply('```json\n<think>{"1": "no"}</think>{"1": "yes"}') == {"1": "yes"}
    with pytest.raises(BadReply):
        parse_reply("Sorry, I cannot do that.")


def test_qwen_on_groq_asks_for_short_replies(groq):
    provider = groq(Reply(content="a"))
    small = ChatProvider("groq", "qwen/qwen3.8-27b", session=provider.session)
    ask(small)
    assert provider.session.sent[0][1]["json"]["max_completion_tokens"] <= 1000
    assert small.batch_characters < provider.batch_characters


def test_a_request_that_is_too_large_is_split_instead_of_pausing(groq):
    with pytest.raises(TooLong):
        ask(groq(Reply(429, text="Request too large for model: output tokens per minute")))
