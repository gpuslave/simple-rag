from pathlib import Path

import pytest

from rag.config import DEFAULT_GATEWAY_URL, ConfigurationError, load_config


def write_config(path: Path, extra: str = "") -> None:
    path.write_text(
        """
[corpus]
path = "documents"
[models]
generation = "vendor/generation"
embedding = "vendor/embedding"
[generation]
reasoning_effort = "low"
temperature = 0.2
max_tokens = 8192
"""
        + extra,
        encoding="utf-8",
    )


def test_loads_required_settings_and_defaults(tmp_path: Path) -> None:
    path = tmp_path / "rag.toml"
    write_config(path)

    config = load_config(path, {"ROUTERAI_API_KEY": "secret"})

    assert config.corpus_path == Path("documents")
    assert config.gateway_base_url == DEFAULT_GATEWAY_URL
    assert config.api_key == "secret"
    assert config.generation.reasoning_effort == "low"
    assert config.generation.temperature == 0.2
    assert config.generation.max_tokens == 8192
    assert config.generation.provider is None
    assert config.chunking.size == 800
    assert config.chunking.overlap == 100
    assert config.retrieval.candidate_limit == 30
    assert config.retrieval.max_chunks_per_page == 3
    assert config.retrieval.evidence_limit == 15


def test_loads_optional_provider_routing(tmp_path: Path) -> None:
    path = tmp_path / "rag.toml"
    write_config(
        path,
        """
[generation.provider]
only = ["provider-a"]
allow_fallbacks = false
country = "ru"
""",
    )

    config = load_config(path, {"ROUTERAI_API_KEY": "secret"})

    assert config.generation.provider is not None
    assert config.generation.provider.only == ("provider-a",)
    assert config.generation.provider.allow_fallbacks is False


def test_missing_secret_is_actionable_and_never_prints_other_environment(
    tmp_path: Path,
) -> None:
    path = tmp_path / "rag.toml"
    write_config(path)

    with pytest.raises(
        ConfigurationError, match="ROUTERAI_API_KEY is required"
    ) as error:
        load_config(path, {"UNRELATED_SECRET": "must-not-leak"})

    assert "must-not-leak" not in str(error.value)


def test_missing_model_is_actionable(tmp_path: Path) -> None:
    path = tmp_path / "rag.toml"
    path.write_text('[corpus]\npath = "documents"\n', encoding="utf-8")

    with pytest.raises(ConfigurationError, match="models"):
        load_config(path, {"ROUTERAI_API_KEY": "secret"})


@pytest.mark.parametrize(
    ("generation", "missing"),
    [
        ("temperature = 0.2\nmax_tokens = 8192", "reasoning_effort"),
        ('reasoning_effort = "low"\nmax_tokens = 8192', "temperature"),
        ('reasoning_effort = "low"\ntemperature = 0.2', "max_tokens"),
    ],
)
def test_requires_explicit_generation_settings(
    tmp_path: Path, generation: str, missing: str
) -> None:
    path = tmp_path / "rag.toml"
    path.write_text(
        '[corpus]\npath = "documents"\n[models]\ngeneration = "a/b"\n'
        f'embedding = "c/d"\n[generation]\n{generation}\n',
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match=missing):
        load_config(path, {"ROUTERAI_API_KEY": "secret"})


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            'reasoning_effort = "medium"\ntemperature = 0.2\nmax_tokens = 8192',
            "reasoning_effort",
        ),
        (
            'reasoning_effort = "low"\ntemperature = 2.1\nmax_tokens = 8192',
            "temperature",
        ),
        ('reasoning_effort = "low"\ntemperature = 0.2\nmax_tokens = 0', "max_tokens"),
    ],
)
def test_rejects_invalid_generation_settings(
    tmp_path: Path, settings: str, message: str
) -> None:
    path = tmp_path / "rag.toml"
    path.write_text(
        '[corpus]\npath = "documents"\n[models]\ngeneration = "a/b"\n'
        f'embedding = "c/d"\n[generation]\n{settings}\n',
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match=message):
        load_config(path, {"ROUTERAI_API_KEY": "secret"})


def test_loads_chunking_settings(tmp_path: Path) -> None:
    path = tmp_path / "rag.toml"
    write_config(path, "\n[chunking]\nsize = 40\noverlap = 5\n")

    config = load_config(path, {"ROUTERAI_API_KEY": "secret"})

    assert config.chunking.size == 40
    assert config.chunking.overlap == 5


def test_rejects_chunk_overlap_equal_to_size(tmp_path: Path) -> None:
    path = tmp_path / "rag.toml"
    write_config(path, "\n[chunking]\nsize = 10\noverlap = 10\n")

    with pytest.raises(ConfigurationError, match="overlap must be smaller"):
        load_config(path, {"ROUTERAI_API_KEY": "secret"})


def test_loads_retrieval_settings(tmp_path: Path) -> None:
    path = tmp_path / "rag.toml"
    write_config(
        path,
        "\n[retrieval]\ncandidate_limit = 20\nmax_chunks_per_page = 2\n"
        "evidence_limit = 10\n",
    )

    config = load_config(path, {"ROUTERAI_API_KEY": "secret"})

    assert config.retrieval.candidate_limit == 20
    assert config.retrieval.max_chunks_per_page == 2
    assert config.retrieval.evidence_limit == 10


@pytest.mark.parametrize(
    "settings",
    [
        "candidate_limit = 2\nevidence_limit = 3",
        "max_chunks_per_page = 4\nevidence_limit = 3",
    ],
)
def test_rejects_inconsistent_retrieval_limits(tmp_path: Path, settings: str) -> None:
    path = tmp_path / "rag.toml"
    write_config(path, f"\n[retrieval]\n{settings}\n")

    with pytest.raises(ConfigurationError, match="cannot exceed"):
        load_config(path, {"ROUTERAI_API_KEY": "secret"})


def test_rejects_unknown_top_level_table(tmp_path: Path) -> None:
    path = tmp_path / "rag.toml"
    write_config(path, "\n[chunkng]\nsize = 5\n")

    with pytest.raises(ConfigurationError, match=r"invalid setting chunkng:"):
        load_config(path, {"ROUTERAI_API_KEY": "secret"})


@pytest.mark.parametrize(
    ("section", "line", "key"),
    [
        ("corpus", 'athp = "x"', "corpus.athp"),
        ("models", 'generaton = "x"', "models.generaton"),
        ("gateway", 'base_ulr = "https://x"', "gateway.base_ulr"),
        ("state", 'pth = "x"', "state.pth"),
    ],
)
def test_misspelled_key_in_a_table_is_named_with_its_file_key(
    tmp_path: Path, section: str, line: str, key: str
) -> None:
    path = tmp_path / "rag.toml"
    tables = {
        "corpus": 'path = "documents"',
        "models": 'generation = "a/b"\nembedding = "c/d"',
        "gateway": "",
        "state": "",
    }
    tables[section] += f"\n{line}"
    body = "".join(f"[{name}]\n{text}\n" for name, text in tables.items())
    path.write_text(
        body + '[generation]\nreasoning_effort = "low"\ntemperature = 0.2\n'
        "max_tokens = 8192\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match=rf"invalid setting {key}:"):
        load_config(path, {"ROUTERAI_API_KEY": "secret"})


def test_missing_model_names_the_file_key(tmp_path: Path) -> None:
    path = tmp_path / "rag.toml"
    write_config(path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            'generation = "vendor/generation"\n', ""
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigurationError, match=r"invalid setting models\.generation"):
        load_config(path, {"ROUTERAI_API_KEY": "secret"})


def test_gateway_url_is_validated_and_normalized(tmp_path: Path) -> None:
    path = tmp_path / "rag.toml"
    write_config(path, '\n[gateway]\nbase_url = "https://gateway.test/v1/"\n')
    assert (
        load_config(path, {"ROUTERAI_API_KEY": "secret"}).gateway_base_url
        == "https://gateway.test/v1"
    )

    write_config(path, '\n[gateway]\nbase_url = "ftp://gateway.test"\n')
    with pytest.raises(ConfigurationError, match=r"gateway\.base_url"):
        load_config(path, {"ROUTERAI_API_KEY": "secret"})


def test_directory_in_place_of_the_file_is_a_configuration_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(ConfigurationError, match="cannot read configuration file"):
        load_config(tmp_path, {"ROUTERAI_API_KEY": "secret"})


def test_non_utf8_file_is_a_configuration_error(tmp_path: Path) -> None:
    path = tmp_path / "rag.toml"
    path.write_bytes(b'[corpus]\npath = "\xff\xfe"\n')

    with pytest.raises(ConfigurationError, match="not valid UTF-8"):
        load_config(path, {"ROUTERAI_API_KEY": "secret"})
