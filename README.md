# Agent Translator

**I built this to translate Word documents without breaking them.**

Most translators give you back plain text. The tables move, the bold words disappear, the footnotes
are gone, and you spend an hour repairing the file. Agent Translator changes the words inside a copy
of your document and leaves everything else where it was.

It uses three AI agents, runs on free models, and can also work offline with no account at all.

### ▶ [Try it live: agent-translator.onrender.com](https://agent-translator.onrender.com)

No sign-up and no key needed. Pick a sample document, choose a language and press **Translate**.
The first visit can take about a minute, because the free server sleeps when nobody is using it.

[![The home page of Agent Translator](docs/home.jpg)](https://agent-translator.onrender.com)

**Jump to:** [What it does](#what-it-does) · [Meet the agents](#meet-the-three-agents) ·
[Try it](#try-it-in-five-minutes) · [The website](#the-website) ·
[How the code works](#how-the-code-works) · [What it can't do](#what-it-cant-do-yet)

## What it does

- **Keeps your layout.** Tables, pictures, colours, links, headers, footnotes, bold and italics stay in place.
- **Keeps your terms consistent.** Names and key terms are decided once, before translation starts.
- **Checks its own work.** A second agent compares every paragraph with the original and sends mistakes back.
- **Tells the truth.** If a paragraph is untranslated, half translated or has a changed number, it is
  listed for you. The program never says "done" when it isn't.
- **Remembers where it stopped.** If a free limit runs out, run the same command later and it continues.
- **Costs nothing.** It works with free models from Groq, OpenRouter, Gemini or Ollama, or fully offline.

Here is one of my test articles. The Spanish side is real output that I did not edit:

![An English article next to its Spanish translation](docs/example.jpg)

## Meet the three agents

One AI doing everything tends to forget names and miss its own mistakes. So I split the job, the way
a small translation office would.

![The three agents: glossary, translator and reviewer](docs/agents.jpg)

| Agent | Its job |
|---|---|
| **Glossary** | Reads the document first and decides how names and key terms are translated. |
| **Translator** | Translates each part, using those terms. |
| **Reviewer** | Compares the translation with the original and points out real mistakes. |

When the reviewer finds a mistake, the translator fixes it. They get two rounds. Anything they still
disagree on is listed for a person to check.

```mermaid
flowchart LR
    A[Your .docx] --> B[Glossary agent]
    B --> C[Translator agent]
    C --> D{Python checks}
    D -- something is missing --> C
    D -- fine --> E[Reviewer agent]
    E -- mistake found --> C
    E -- fine --> F[Translated .docx<br>and a report]
```

The box in the middle matters. I don't ask an AI to check things that ordinary code can check
exactly. Python makes sure that every tag and footnote survived, and looks for changed numbers and
English that was left behind.

## Try it in five minutes

You need Python 3.10 or newer.

**1. Get the code**

```
git clone https://github.com/cherry51015/Agent-Translator.git
cd Agent-Translator
```

**2. Make a virtual environment**

```
python -m venv .venv
.venv\Scripts\activate
```

On Linux or Mac, the second line is `source .venv/bin/activate`.

**3. Install it**

```
pip install -e .[web]
```

**4. Translate the sample paper**

```
agent-translator translate samples/academic_paper.docx --to Spanish
```

This works with no key. The first run downloads a small open model (about 65 to 110 MB), and after
that it works offline.

### Turn on the agents

The offline model is too small to run the agents. For the better translation, use a free key:

1. Get a free key at [console.groq.com/keys](https://console.groq.com/keys).
2. Copy `.env.example` and name the copy `.env`.
3. Paste your key after `GROQ_API_KEY=`.
4. Run the same command again.

Never commit your `.env` file. Git already ignores it in this project.

## The website

I also made a website, so you can use the translator without the command line. It is live at
[agent-translator.onrender.com](https://agent-translator.onrender.com). To run it on your own computer:

```
uvicorn agent_translator.web:app
```

Then open http://localhost:8000. On the website you can:

- **Explore an example.** Point at a paragraph to find its partner, or at a term to see it on both pages.
- **Click a flower.** A honey bee flies to it, it blooms, and you see what that agent really did.
- **Pick a sample document.** Choose one of three and watch the agents translate it live.
- **Translate your own file.** A daisy gains petals as the work gets done. Then you download the Word file.

The website runs on my free key, so I set limits: 60 paragraphs and 6,000 characters per document,
3 documents per visitor and 15 per day. Visitors can use their own free key for longer documents. If the limits run out, the
offline model takes over. On your own computer, put `OWNER_MODE=1` in `.env` to turn the limits off.
Uploaded files are deleted after about an hour, the next time someone opens the page.

It is hosted on [Render](https://render.com), and `render.yaml` has the settings. Every push to `main`
updates the live site.

## Choose a model

| `--provider` | Needs a key? | Where it runs | Good to know |
|---|---|---|---|
| `argos` | No | Your computer | Private and unlimited. About 47 languages. Simpler wording, no agents. |
| `ollama` | No | Your computer | Private. Needs several GB of free memory. |
| `groq` | Free key | Online | What I use most. Fast, with limits per minute and per day. |
| `openrouter` | Free key | Online | Picks a free model for you. |
| `gemini` | Free key | Online | Free tier, but not an open model. |

If you choose nothing, it uses the key it finds, or works offline if there is none.

**Is your document private?** Online models receive its text. Use `argos` or `ollama` instead.

<details>
<summary><b>More commands</b></summary>

Use your own terms. The glossary is saved next to the result, so you can edit it and pass it back:

```
agent-translator translate paper.docx --to Spanish --glossary paper_spanish.glossary.json
```

Compare the structure of two documents:

```
agent-translator compare original.docx translated.docx
```

Other options:

- `--model` picks another model.
- `--review-model` lets a different model do the review.
- `--single-pass` skips the glossary and the review, and uses about half the requests.

| Exit code | Meaning |
|---|---|
| 0 | Everything was translated |
| 1 | A setting, key or file is wrong |
| 2 | Some paragraphs could not be translated; they are listed |
| 3 | Paused by a limit; run the same command again |

</details>

## How the code works

The agents are built with [CrewAI](https://docs.crewai.com). If you are new to it, read three files in
this order:

1. **`config/agents.yaml`** says *who* works: a role, a goal and a backstory for each agent.
2. **`config/tasks.yaml`** says *what* they do: the instructions and the expected answer.
3. **`crew.py`** turns those files into Python objects and runs them.

To change how an agent behaves, edit the YAML. You don't need to touch the Python.

<details>
<summary><b>The CrewAI words I use, explained</b></summary>

| Code | What it means |
|---|---|
| `class FreeLLM(BaseLLM)` | Connects CrewAI to the free models. |
| `@CrewBase` | Loads the two YAML files. |
| `@agent` | Marks a method that creates an agent. |
| `@task` | Marks a method that creates a task. |
| `Crew(agents=[...], tasks=[...])` | Puts agents and tasks together. |
| `Process.sequential` | Runs the tasks in order. |
| `crew.kickoff(inputs={...})` | Fills in the blanks in the YAML and starts the crew. |
| `result.raw` | The answer, as text. |

Each step is its own small `kickoff()`. Python checks and saves the work in between, and that is what
makes it possible to pause and continue.

</details>

```
Agent-Translator/
├── src/agent_translator/
│   ├── config/         who the agents are and what they do (YAML)
│   ├── crew.py         the CrewAI agents and tasks
│   ├── translator.py   the main loop: batches, checks, saved progress, report
│   ├── document.py     reads and writes the text inside a Word file
│   ├── providers.py    the free models, online and offline
│   ├── offline.py      keeps formatting when the offline model is used
│   ├── terms.py        helpers for the glossary
│   ├── cli.py          the commands
│   ├── web.py          the website: uploads, limits, progress
│   ├── preview.py      what the website shows of a document
│   └── site/           the page, the flowers and the bee
├── tests/              automated tests, no key needed
├── samples/            a paper to try it on
├── scripts/            makes the example on the website
└── legacy/             my first version, kept for reference
```

To run the tests:

```
pip install -e .[dev]
pytest
```

## How it keeps the layout

A Word file is really a folder of XML. My first version read the text out and built a new document,
and that is where the formatting got lost.

Now the program works on a copy of the original file. It marks the formatting inside each paragraph
with small tags, like this:

```
A <g1>honey bee</g1> cannot see red.
Una <g1>abeja melífera</g1> no puede ver el rojo.
```

The model translates the words and keeps the tags. Python checks that every tag came back, then puts
the new words into the same places. Pictures, colours and tables are never touched.

## What it can't do yet

- It only reads `.docx` files, not PDF.
- Words inside pictures, charts, SmartArt and equations stay in the original language.
- Tracked changes are accepted in the paragraphs it translates.
- Free limits make long documents slow. A 24-page paper can take two days.
- Quality depends on the language. In my tests, Spanish and French read well and Hindi was weaker.
- The checks find missing text and changed numbers. They can't promise beautiful writing, so ask a
  speaker of the language to read anything important.

## What's next

- Translate the words inside pictures and charts.
- Measure translation quality against a single plain prompt, with real scores.
