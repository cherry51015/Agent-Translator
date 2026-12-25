"""The CrewAI part of the project: three agents and their four tasks.

How CrewAI works, in five words:

    LLM    the AI model that does the thinking
    Agent  a worker with a role, a goal and a backstory   (config/agents.yaml)
    Task   one job for one agent                          (config/tasks.yaml)
    Crew   agents and tasks put together
    kickoff()  starts the crew and returns the answer

This file has the same order: the LLM, the agents, the tasks, then running them.
"""

import json
import logging
import os

# CrewAI reads these when it is imported, so they come first.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")  # send no usage data
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")  # upload no run details

from crewai import Agent, BaseLLM, Crew, Process, Task
from crewai.events.listeners.tracing.utils import set_suppress_tracing_messages
from crewai.project import CrewBase, agent, task

from .providers import parse_reply
from .terms import frequent_phrases, is_term, plain, terms_in

MAX_TERMS = 40
logging.getLogger("crewai").setLevel(logging.CRITICAL)  # we report problems ourselves


# ---------- 1. The LLM ----------


class FreeLLM(BaseLLM):
    """Lets CrewAI use our free providers (Groq, OpenRouter, Gemini, Ollama).

    CrewAI only needs one method, call(). It gives us the messages and we return the answer.
    """

    provider: object
    error: object = None

    def call(self, messages, *args, **kwargs):
        try:
            return self.provider.chat(messages)
        except Exception as error:
            self.error = error  # kept, so that run_task() can raise the real reason
        # CrewAI repeats a request when the error mentions a rate limit. That would waste
        # free requests, and our provider has already retried, so we raise a neutral error.
        raise RuntimeError("The model gave no answer.")


# ---------- 2. The agents and tasks ----------


@CrewBase
class TranslationCrew:
    """@CrewBase loads the two YAML files into self.agents_config and self.tasks_config."""

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def __init__(self, provider, review_provider=None):
        review_provider = review_provider or provider
        self.llm = FreeLLM(model=provider.model, provider=provider)
        self.review_llm = FreeLLM(model=review_provider.model, provider=review_provider)

    @agent
    def glossary_agent(self) -> Agent:
        return Agent(config=self.agents_config["glossary_agent"], llm=self.llm, max_retry_limit=0)

    @agent
    def translator_agent(self) -> Agent:
        return Agent(config=self.agents_config["translator_agent"], llm=self.llm, max_retry_limit=0)

    @agent
    def reviewer_agent(self) -> Agent:
        return Agent(config=self.agents_config["reviewer_agent"], llm=self.review_llm, max_retry_limit=0)

    @task
    def glossary_task(self) -> Task:
        return Task(config=self.tasks_config["glossary_task"])

    @task
    def translate_task(self) -> Task:
        return Task(config=self.tasks_config["translate_task"])

    @task
    def review_task(self) -> Task:
        return Task(config=self.tasks_config["review_task"])

    @task
    def correct_task(self) -> Task:
        return Task(config=self.tasks_config["correct_task"])


# ---------- 3. Running the tasks ----------


def run_task(task, data, **inputs) -> dict:
    """Give one task to its agent and return the JSON answer as a dictionary."""
    crew = Crew(agents=[task.agent], tasks=[task], process=Process.sequential)
    set_suppress_tracing_messages(True)  # or CrewAI asks about uploading traces on the first run

    inputs["data"] = json.dumps(data, ensure_ascii=False)
    llm = task.agent.llm
    llm.error = None
    try:
        result = crew.kickoff(inputs=inputs)  # fills in {source}, {target} and {data}
    except Exception:
        if llm.error:
            raise llm.error from None
        raise
    return parse_reply(result.raw)


def only_text(answer, keys) -> dict:
    """Keep the answers we asked for, and only if they are text."""
    return {k: v.strip() for k, v in answer.items() if k in keys and isinstance(v, str) and v.strip()}


def make_glossary(crew, paragraphs, source, target) -> dict:
    texts = [plain(p) for p in paragraphs]
    data = {"frequent": frequent_phrases(texts), "opening": "\n".join(texts)[:4000]}
    answer = run_task(crew.glossary_task(), data, source=source, target=target, limit=MAX_TERMS)

    terms = {term.strip(): word for term, word in only_text(answer, answer).items() if len(word) < 100}
    terms = terms_in(terms, texts)  # a term that is not in the document was invented
    terms = {term: word for term, word in terms.items() if is_term(term)}
    return dict(list(terms.items())[:MAX_TERMS])


def translate(crew, texts, source, target, glossary=None, before="") -> dict:
    """texts is {"1": "first paragraph", "2": "second paragraph", ...}."""
    data = {"glossary": terms_in(glossary or {}, list(texts.values())), "before": before, "texts": texts}
    return only_text(run_task(crew.translate_task(), data, source=source, target=target), texts)


def review(crew, items, source, target, glossary) -> dict:
    """items is {"1": {"source": ..., "translation": ...}, ...}. Returns the problems found."""
    data = {"glossary": terms_in(glossary, [i["source"] for i in items.values()]), "items": items}
    answer = run_task(crew.review_task(), data, source=source, target=target)
    problems = {
        k: objection(answer[k], plain(item["translation"])) for k, item in items.items() if k in answer
    }
    return {k: problem for k, problem in problems.items() if problem}


def objection(found, translation) -> str:
    """The reviewer's objection as one sentence, or "" if it would not change anything."""
    if not isinstance(found, dict):
        return found.strip() if isinstance(found, str) else ""
    wrong, right, why = (plain(str(found.get(k) or "")).strip() for k in ("wrong", "right", "why"))
    if wrong == right or (right and right in translation and wrong not in translation):
        return why if not wrong and not right else ""
    if len(why.split()) > 40:
        why = ""  # it was thinking aloud
    change = f'"{wrong}" should be "{right}"' if wrong and right else f'check "{wrong or right}"'
    return f"{change}: {why}" if why else change


def correct(crew, items, source, target, glossary) -> dict:
    """Like review(), but each item also has the "problem" to fix. Returns new translations."""
    data = {"glossary": terms_in(glossary, [i["source"] for i in items.values()]), "items": items}
    return only_text(run_task(crew.correct_task(), data, source=source, target=target), items)
