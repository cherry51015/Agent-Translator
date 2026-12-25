"""Command line interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from dotenv import find_dotenv, load_dotenv

from . import __version__
from .document import structure
from .languages import resolve
from .providers import SERVICES, ChatProvider, Paused, ProviderError, make_provider
from .translator import translate_file


@click.group()
@click.version_option(__version__)
def cli():
    """Translate DOCX files with free models, keeping the formatting."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv(find_dotenv(usecwd=True))


@cli.command()
@click.argument("document", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-t", "--to", "target", required=True, help="Target language, such as Hindi.")
@click.option("-f", "--from", "source", default="English", show_default=True)
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path))
@click.option(
    "-p",
    "--provider",
    type=click.Choice(["auto", "argos", *SERVICES]),
    default="auto",
    show_default=True,
    help="auto uses a hosted key if one is set, otherwise works offline.",
)
@click.option("-m", "--model", help="Use another model from a hosted provider.")
@click.option("--url", help="Use another OpenAI-compatible address.")
@click.option("--review-model", help="Let a different model do the review.")
@click.option(
    "--glossary",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help='JSON file of terms you insist on: {"seer": "vidente"}.',
)
@click.option("--single-pass", is_flag=True, help="Skip the glossary and review. Uses fewer requests.")
def translate(document, target, source, output, provider, model, url, review_model, glossary, single_pass):
    """Translate DOCUMENT. Run the same command again to resume."""
    if document.suffix.lower() != ".docx":
        raise click.ClickException("Only .docx files are supported.")
    source, target = resolve(source), resolve(target)
    output = output or Path("output") / f"{document.stem}_{target[0].lower().replace(' ', '_')}.docx"

    def show(stage, done, total):
        click.echo(f"  {done}/{total} paragraphs {stage}")

    try:
        engine = make_provider(provider, source, target, model, url, say=click.echo)
        where = "on this computer" if engine.name in ("argos", "ollama") else "text is sent to this service"
        click.echo(f"{source[0]} to {target[0]} with {engine.name} ({engine.model}; {where})")
        reviewer = None
        if engine.keeps_markup and not single_pass:
            click.echo("Agents: glossary, translator, reviewer")
            if review_model:
                reviewer = ChatProvider(engine.name, review_model, url)
        elif review_model or glossary:
            raise click.ClickException(
                "--glossary and --review-model need a hosted or Ollama model and no --single-pass."
            )
        report = translate_file(
            document,
            output,
            engine,
            source,
            target,
            show,
            agents=not single_pass,
            reviewer=reviewer,
            glossary=read_glossary(glossary),
        )
    except Paused as e:
        click.echo(f"Paused: {e}\nProgress is saved. Run the same command later to continue.", err=True)
        sys.exit(3)
    except (ProviderError, ValueError, OSError) as e:
        raise click.ClickException(str(e)) from e

    show_comparison(report.before, report.after)
    if report.glossary:
        saved = output.with_name(output.stem + ".glossary.json")
        saved.write_text(json.dumps(report.glossary, ensure_ascii=False, indent=2), encoding="utf-8")
        click.echo(
            f"\nGlossary: {len(report.glossary)} terms in {saved}. Edit it and pass it with --glossary."
        )
    if report.corrected:
        click.echo(f"The reviewer had {report.corrected} paragraphs corrected.")
    if report.estimated_tags:
        click.echo(f"{report.estimated_tags} formatting or footnote positions were estimated.")
    if report.lost_formats:
        click.echo(f"{report.lost_formats} bold, italic or similar phrases lost their formatting.")
    if report.review:
        click.echo(f"\nCheck these {len(report.review)} paragraphs:")
        for reason, text in report.review:
            click.echo(f"  - {reason} | {text[:80]}")
    if not report.complete:
        click.echo(f"\n{len(report.failed)} paragraphs could NOT be translated and are unchanged:", err=True)
        for text in report.failed:
            click.echo(f"  - {text[:80]}", err=True)
        click.echo(f"Incomplete file: {output}. Run again to retry only those.", err=True)
        sys.exit(2)
    if report.paused:
        click.echo(
            f"\nTranslated, but the review paused: {report.paused}\n"
            f"Usable file: {output}. Run the same command later to finish the review.",
            err=True,
        )
        sys.exit(3)
    click.echo(f"\nDone: {output}")


def read_glossary(path) -> dict[str, str]:
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as e:
        raise ValueError(f"{path} is not valid JSON: {e}") from e
    if not isinstance(data, dict) or not all(isinstance(v, str) for v in data.values()):
        raise ValueError(f"{path} must map each term to its translation.")
    return data


@cli.command()
@click.argument("original", type=click.Path(exists=True, dir_okay=False))
@click.argument("translated", type=click.Path(exists=True, dir_okay=False))
def compare(original, translated):
    """Show what a translated DOCX kept and lost."""
    show_comparison(structure(original), structure(translated))


def show_comparison(before, after):
    click.echo(f"\n{'':24}{'original':>10}{'translated':>12}")
    for name in before:
        if before[name] or after.get(name):
            click.echo(f"{name:24}{before[name]:>10}{after.get(name, 0):>12}")


if __name__ == "__main__":
    cli()
