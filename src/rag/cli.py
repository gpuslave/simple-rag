from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

from rag.application.ask import AnswerQuestion, AnswerValidationError
from rag.application.doctor import LocalDiagnosticError, run_doctor
from rag.application.sync import SyncCorpus, SyncExecutionError
from rag.config import AppConfig, ConfigurationError, load_config
from rag.domain import AnswerResult, AnswerStatus, SyncReport
from rag.infrastructure.chunking import LangChainPageChunker
from rag.infrastructure.embeddings import RouterAIEmbeddings
from rag.infrastructure.filesystem import LocalCorpusSource
from rag.infrastructure.generation import RouterAIAnswerGenerator
from rag.infrastructure.pdf import PyMuPdfExtractor
from rag.infrastructure.qdrant import QdrantChunkIndex
from rag.infrastructure.retrieval import QdrantDenseRetriever
from rag.infrastructure.routerai import GatewayDiagnosticError, RouterAIDiagnostics
from rag.ports import AnswerGenerationError, RetrievalError

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Local PDF RAG with validated page-level citations.",
)


@app.callback()
def root() -> None:
    """Run a RAG operation."""


@app.command()
def doctor(
    config_path: Annotated[
        Path,
        typer.Option("--config", help="Path to the TOML configuration file."),
    ] = Path("rag.toml"),
) -> None:
    """Verify local paths, credentials, and configured model capabilities."""
    try:
        config = load_config(config_path)
        with RouterAIDiagnostics(config) as gateway:
            report = run_doctor(config, gateway)
    except (ConfigurationError, LocalDiagnosticError, GatewayDiagnosticError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo("ready")
    typer.echo(f"corpus: {report.corpus_path}")
    typer.echo(f"state: {report.state_path}")
    typer.echo(
        f"generation model: {report.generation_model} (strict structured output)"
    )
    typer.echo(
        "generation parameters: "
        f"reasoning={report.reasoning_effort}, "
        f"temperature={report.temperature}, "
        f"max tokens={report.max_tokens}"
    )
    typer.echo(
        f"embedding model: {report.embedding_model} ({report.vector_dimension} dimensions)"
    )


def _build_synchronizer(config: AppConfig) -> SyncCorpus:
    return SyncCorpus(
        source=LocalCorpusSource(config.corpus_path),
        extractor=PyMuPdfExtractor(),
        chunker=LangChainPageChunker(
            chunk_size=config.chunking.size,
            chunk_overlap=config.chunking.overlap,
        ),
        embeddings=RouterAIEmbeddings(config),
        index=QdrantChunkIndex(config.state_path),
    )


def _build_answerer(config: AppConfig) -> AnswerQuestion:
    embeddings = RouterAIEmbeddings(config)
    retrieval = config.retrieval
    return AnswerQuestion(
        retriever=QdrantDenseRetriever(config.state_path, embeddings),
        generator=RouterAIAnswerGenerator(config),
        candidate_limit=retrieval.candidate_limit,
        max_chunks_per_page=retrieval.max_chunks_per_page,
        evidence_limit=retrieval.evidence_limit,
    )


def _render_sync_report(report: SyncReport) -> None:
    typer.echo(f"mode: {'dry-run' if report.dry_run else 'apply'}")
    typer.echo(f"indexed documents: {report.indexed_documents}")
    typer.echo(f"unchanged documents: {report.unchanged_documents}")
    typer.echo(f"indexed pages: {report.indexed_pages}")
    typer.echo(f"indexed chunks: {report.indexed_chunks}")
    typer.echo(f"skipped pages: {len(report.skipped_pages)}")
    typer.echo(f"failures: {len(report.failures)}")
    for change in report.changes:
        typer.echo(f"{change.outcome}: {change.action}: {change.source_path}")
    for warning in report.warnings:
        typer.echo(f"warning: {warning}", err=True)
    for failure in report.failures:
        typer.echo(
            f"error: {failure.source_path}: {failure.stage}: {failure.message}",
            err=True,
        )


@app.command("sync")
def sync_command(
    config_path: Annotated[
        Path,
        typer.Option("--config", help="Path to the TOML configuration file."),
    ] = Path("rag.toml"),
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the synchronization report as JSON."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Preview changes without modifying Qdrant."),
    ] = False,
    allow_empty_corpus: Annotated[
        bool,
        typer.Option(
            "--allow-empty-corpus",
            help="Let a corpus without PDFs remove every indexed document.",
        ),
    ] = False,
) -> None:
    """Synchronize PDFs from the authoritative corpus into local Qdrant."""
    try:
        config = load_config(config_path)
        report = _build_synchronizer(config).synchronize(
            dry_run=dry_run, allow_empty_corpus=allow_empty_corpus
        )
    except (ConfigurationError, SyncExecutionError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None

    if json_output:
        typer.echo(json.dumps(report.model_dump(mode="json"), ensure_ascii=False))
    else:
        _render_sync_report(report)
    if report.failures:
        raise typer.Exit(code=1)


INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Недостаточно данных в проиндексированных документах для ответа."
)


def _citation_name(source_path: Path, filename: str, corpus_path: Path) -> str:
    # Two PDFs with one name in different folders need their folder to tell apart.
    try:
        return source_path.relative_to(corpus_path.resolve()).as_posix()
    except ValueError:
        return filename


def _render_answer(result: AnswerResult, corpus_path: Path) -> None:
    if result.status is AnswerStatus.INSUFFICIENT_EVIDENCE:
        typer.echo(INSUFFICIENT_EVIDENCE_MESSAGE)
        return

    for claim in result.claims:
        rendered: list[str] = []
        for reference in claim.page_references:
            label = (
                f", label {reference.page_label}"
                if reference.page_label is not None
                else ""
            )
            name = _citation_name(
                reference.source_path, reference.filename, corpus_path
            )
            rendered.append(f"[{name}, PDF p. {reference.viewer_page}{label}]")
        typer.echo(f"{claim.text} {' '.join(rendered)}")


def _answer_json(result: AnswerResult, config: AppConfig) -> str:
    payload = result.model_dump(mode="json")
    payload["models"] = {
        "generation": config.generation_model,
        "embedding": config.embedding_model,
    }
    return json.dumps(payload, ensure_ascii=False)


_ANSWER_ERRORS = (RetrievalError, AnswerGenerationError, AnswerValidationError)


def _emit_answer(result: AnswerResult, config: AppConfig, json_output: bool) -> None:
    if json_output:
        typer.echo(_answer_json(result, config))
    else:
        _render_answer(result, config.corpus_path)


@app.command("ask")
def ask_command(
    question: Annotated[str, typer.Argument(help="Independent question to answer.")],
    config_path: Annotated[
        Path,
        typer.Option("--config", help="Path to the TOML configuration file."),
    ] = Path("rag.toml"),
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit the validated answer as JSON."),
    ] = False,
) -> None:
    """Answer one question using only indexed PDF evidence."""
    try:
        config = load_config(config_path)
        result = _build_answerer(config).answer(question)
    except (ConfigurationError, *_ANSWER_ERRORS) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None

    _emit_answer(result, config, json_output)


@app.command("chat")
def chat_command(
    config_path: Annotated[
        Path,
        typer.Option("--config", help="Path to the TOML configuration file."),
    ] = Path("rag.toml"),
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit one validated answer as JSON per line."),
    ] = False,
) -> None:
    """Answer questions one after another; each is independent, as with `ask`.

    Reads one question per line. End with /exit, Ctrl-D or Ctrl-C. The
    configuration is read once, so restart after changing it.
    """
    try:
        config = load_config(config_path)
        answerer = _build_answerer(config)
    except ConfigurationError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None

    interactive = sys.stdin.isatty()
    try:
        while True:
            if interactive:
                typer.echo("> ", nl=False, err=True)
            try:
                question = input().strip()
            except EOFError:
                if interactive:
                    typer.echo(err=True)
                break
            if question == "/exit":
                break
            if not question:
                continue
            try:
                result = answerer.answer(question)
            except _ANSWER_ERRORS as exc:
                typer.echo(f"error: {exc}", err=True)
                continue
            _emit_answer(result, config, json_output)
    except KeyboardInterrupt:
        if interactive:
            typer.echo(err=True)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
