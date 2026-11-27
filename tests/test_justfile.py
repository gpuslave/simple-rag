import os
import shutil
import subprocess
from pathlib import Path

import pytest

PROJECT = Path(__file__).parents[1]

pytestmark = pytest.mark.skipif(shutil.which("just") is None, reason="just not found")


def recipe_arguments(tmp_path: Path, *just_args: str) -> list[str]:
    """Run a recipe with a stand-in `uv` and return the arguments it received."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    uv.chmod(0o755)
    result = subprocess.run(
        ["just", *just_args],
        cwd=PROJECT,
        env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.splitlines()


def test_ask_passes_the_question_to_rag_verbatim(tmp_path: Path) -> None:
    marker = tmp_path / "executed"
    question = f'say "hi" $(touch {marker}) `touch {marker}` $HOME'

    arguments = recipe_arguments(tmp_path, "ask", question, "config with space.toml")

    assert arguments == [
        "run",
        "--locked",
        "rag",
        "ask",
        question,
        "--config",
        "config with space.toml",
    ]
    assert not marker.exists()


def test_chat_passes_the_config_to_rag_verbatim(tmp_path: Path) -> None:
    marker = tmp_path / "executed"

    arguments = recipe_arguments(tmp_path, "chat", f"$(touch {marker}).toml", "--json")

    assert arguments == [
        "run",
        "--locked",
        "rag",
        "chat",
        "--config",
        f"$(touch {marker}).toml",
        "--json",
    ]
    assert not marker.exists()
