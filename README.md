# Agent-Translator

Translates Word documents (`.docx`) with free models and keeps the formatting.

It edits a copy of your document in place, so tables, images, footnotes, links, headers,
alignment and bold or italic words stay where they were. Only the words change.

## Install

Needs Python 3.10 or newer.

```
git clone https://github.com/cherry51015/Agent-Translator.git
cd Agent-Translator
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -e .
```

## Use

```
agent-translator translate samples/academic_paper.docx --to Spanish
```

This works with no key and no account. The first run for a language downloads an
open-source model of about 65-110 MB; after that it works offline.

If a run stops, repeat the same command and it continues where it left off.

Compare any two documents:

```
agent-translator compare original.docx translated.docx
```

## Free providers

| `--provider` | Key | Runs | Notes |
|---|---|---|---|
| `argos` | none | on your computer | About 47 languages from English. Private and unlimited. Plainer wording. |
| `groq` | `GROQ_API_KEY` | hosted | Open-weight `gpt-oss-120b`. Free tier with rate limits. |
| `openrouter` | `OPENROUTER_API_KEY` | hosted | Picks a free model. 50 requests a day on a free account. |
| `gemini` | `GEMINI_API_KEY` | hosted | Free tier, but not an open model. |
| `ollama` | none | on your computer | Any Ollama model. Needs several GB of free memory. |

To use a hosted provider, copy `.env.example` to `.env` and add one key. The default,
`auto`, uses a hosted key if it finds one and otherwise works offline. Change the model with
`--model`.

Hosted providers receive the text of your document. Use `argos` or `ollama` for private files.

## When something goes wrong

The program never reports success for text it did not translate.

| Exit code | Meaning |
|---|---|
| 0 | Everything was translated |
| 1 | Wrong setting, key or file |
| 2 | Some paragraphs stayed in the original language; they are listed |
| 3 | Paused by a quota or outage; run the same command again |

It also lists paragraphs whose numbers changed, and says how many formatting or footnote
positions it had to estimate. Estimates only happen with `argos`, which translates one
sentence at a time and cannot see formatting.

## Limits

- Only `.docx`. No PDF or TXT.
- Text inside images, charts, SmartArt and equations is not translated.
- Tracked changes are accepted in translated paragraphs.
- The checks catch missing text, not poor wording. Have a speaker review important documents.

## Code

```
src/agent_translator/
  document.py     reads and writes DOCX text in place
  translator.py   batching, checks, saved progress, report
  providers.py    offline and hosted models
  offline.py      carries formatting across sentence-level models
  cli.py          commands
legacy/           the first version, kept for reference; it does not run
```

Tests: `pip install -e .[dev]`, then `pytest`.
