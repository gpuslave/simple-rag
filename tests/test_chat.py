from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag.application.ask import AnswerValidationError
from rag.cli import app
from rag.config import AppConfig, load_config
from rag.domain import (
    AnswerResult,
    AnswerStatus,
    PageReference,
    ValidatedClaim,
)
from rag.ports import AnswerGenerationError, RetrievalError

ENV = {"ROUTERAI_API_KEY": "secret"}
runner = CliRunner()


def answered(text: str) -> AnswerResult:
    return AnswerResult(
        status=AnswerStatus.ANSWERED,
        claims=(
            ValidatedClaim(
                text=text,
                source_ids=("S1",),
                page_references=(
                    PageReference(
                        source_path=Path("/corpus/lesson.pdf"),
                        filename="lesson.pdf",
                        viewer_page=1,
                        source_ids=("S1",),
                    ),
                ),
            ),
        ),
    )


class ScriptedAnswerer:
    """Answers `answer-<question>` and fails the questions that start with `bad`."""

    def __init__(self) -> None:
        self.questions: list[str] = []

    def answer(self, question: str) -> AnswerResult:
        self.questions.append(question)
        if question.startswith("bad"):
            raise AnswerGenerationError(f"model failed on {question}")
        return answered(f"answer-{question}")


class Session:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.config = tmp_path / "rag.toml"
        self.config.write_text(
            '[corpus]\npath = "."\n[models]\ngeneration = "a/b"\n'
            'embedding = "c/d"\n[generation]\nreasoning_effort = "low"\n'
            "temperature = 0.2\nmax_tokens = 8192\n",
            encoding="utf-8",
        )
        self.answerer = ScriptedAnswerer()
        self.builds = 0
        self.config_reads = 0

        def build(config: AppConfig) -> ScriptedAnswerer:
            self.builds += 1
            return self.answerer

        def read(path: Path) -> AppConfig:
            self.config_reads += 1
            return load_config(path, ENV)

        monkeypatch.setattr("rag.cli._build_answerer", build)
        monkeypatch.setattr("rag.cli.load_config", read)

    def chat(self, text: str, *args: str) -> tuple[int, str, str]:
        result = runner.invoke(
            app, ["chat", "--config", str(self.config), *args], input=text
        )
        return result.exit_code, result.stdout, result.stderr


@pytest.fixture
def session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Session:
    return Session(tmp_path, monkeypatch)


def test_questions_are_answered_in_order_with_one_build_and_one_config_read(
    session: Session,
) -> None:
    code, stdout, stderr = session.chat("first\n\n   \nsecond\n")

    assert code == 0
    assert stdout == (
        "answer-first [lesson.pdf, PDF p. 1]\nanswer-second [lesson.pdf, PDF p. 1]\n"
    )
    assert stderr == ""
    assert session.answerer.questions == ["first", "second"]
    assert session.builds == 1
    assert session.config_reads == 1


def test_exit_command_ends_the_session_before_later_questions(
    session: Session,
) -> None:
    code, stdout, _ = session.chat("first\n/exit\nsecond\n")

    assert code == 0
    assert session.answerer.questions == ["first"]
    assert "answer-second" not in stdout


def test_end_of_input_without_a_final_newline_still_answers_and_exits_zero(
    session: Session,
) -> None:
    code, stdout, _ = session.chat("only")

    assert code == 0
    assert stdout == "answer-only [lesson.pdf, PDF p. 1]\n"


def test_empty_input_exits_zero_without_building_an_answer(session: Session) -> None:
    code, stdout, stderr = session.chat("")

    assert (code, stdout, stderr) == (0, "", "")
    assert session.answerer.questions == []


@pytest.mark.parametrize(
    "error",
    [
        RetrievalError("the local index is missing"),
        AnswerGenerationError("generation failed"),
        AnswerValidationError("unknown evidence source"),
    ],
)
def test_failing_question_prints_an_error_and_the_session_continues(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception
) -> None:
    session = Session(tmp_path, monkeypatch)

    def answer(question: str) -> AnswerResult:
        if question == "bad":
            raise error
        return answered(f"answer-{question}")

    session.answerer.answer = answer  # type: ignore[method-assign]

    code, stdout, stderr = session.chat("first\nbad\nsecond\n")

    assert code == 0
    assert stderr == f"error: {error}\n"
    assert stdout == (
        "answer-first [lesson.pdf, PDF p. 1]\nanswer-second [lesson.pdf, PDF p. 1]\n"
    )


def test_json_output_is_one_object_per_line(session: Session) -> None:
    code, stdout, stderr = session.chat("first\nbad\nsecond\n", "--json")

    lines = stdout.splitlines()
    assert code == 0
    assert [json.loads(line)["claims"][0]["text"] for line in lines] == [
        "answer-first",
        "answer-second",
    ]
    assert json.loads(lines[0])["models"] == {"generation": "a/b", "embedding": "c/d"}
    assert stderr == "error: model failed on bad\n"


def test_insufficient_evidence_is_rendered_like_ask(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    refusal = AnswerResult(status=AnswerStatus.INSUFFICIENT_EVIDENCE)
    session.answerer.answer = lambda question: refusal  # type: ignore[method-assign]

    _, stdout, _ = session.chat("anything\n")

    assert stdout == "Недостаточно данных в проиндексированных документах для ответа.\n"


def test_ctrl_c_at_the_prompt_exits_zero(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = iter(["first"])

    def read_line() -> str:
        try:
            return next(lines)
        except StopIteration:
            raise KeyboardInterrupt from None

    monkeypatch.setattr("builtins.input", read_line)

    code, stdout, _ = session.chat("")

    assert code == 0
    assert stdout == "answer-first [lesson.pdf, PDF p. 1]\n"


def test_ctrl_c_during_an_answer_exits_zero(session: Session) -> None:
    def interrupted(question: str) -> AnswerResult:
        raise KeyboardInterrupt

    session.answerer.answer = interrupted  # type: ignore[method-assign]

    code, stdout, _ = session.chat("first\nsecond\n")

    assert (code, stdout) == (0, "")


def test_configuration_error_exits_one_before_building_anything(
    session: Session,
) -> None:
    session.config.write_text("[corpus]\n", encoding="utf-8")

    code, stdout, stderr = session.chat("first\n")

    assert code == 1
    assert stdout == ""
    assert stderr.startswith("error: invalid setting")
    assert session.builds == 0


def run_under_pty(
    script: str, config: Path, keystrokes: Callable[[int], None]
) -> tuple[int, str, str]:
    import pty

    master, slave = pty.openpty()
    try:
        process = subprocess.Popen(
            [sys.executable, "-c", script, str(config)],
            stdin=slave,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, **ENV},
            text=True,
        )
        os.close(slave)
        keystrokes(master)
        stdout, stderr = process.communicate(timeout=30)
    finally:
        os.close(master)
    return process.returncode, stdout, stderr


CHAT_WITH_STUB_ANSWERER = """
import sys
import rag.cli as cli
from rag.domain import AnswerResult, AnswerStatus

class Answerer:
    def answer(self, question):
        return AnswerResult(status=AnswerStatus.INSUFFICIENT_EVIDENCE)

cli._build_answerer = lambda config: Answerer()
sys.argv = ["rag", "chat", "--config", sys.argv[1]]
cli.main()
"""


@pytest.mark.skipif(sys.platform == "win32", reason="needs a pseudo-terminal")
def test_prompt_is_written_to_stderr_when_stdin_is_a_terminal(
    session: Session,
) -> None:
    def type_two_questions_then_ctrl_d(master: int) -> None:
        os.write(master, b"first\nsecond\n\x04")

    code, stdout, stderr = run_under_pty(
        CHAT_WITH_STUB_ANSWERER, session.config, type_two_questions_then_ctrl_d
    )

    assert code == 0
    assert stderr == "> " * 3 + "\n"
    assert (
        stdout
        == "Недостаточно данных в проиндексированных документах для ответа.\n" * 2
    )
