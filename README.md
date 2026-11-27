# Page-cited RAG CLI

<div align="center">

[![CI](https://github.com/gpuslave/simple-rag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/gpuslave/simple-rag/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![Nix Flake](https://img.shields.io/badge/Nix-Flake-5277C3?logo=nixos&logoColor=white)](flake.nix)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

A Python CLI that answers questions from a PDF corpus and attaches validated PDF-page references to every factual claim.

## Features

- Synchronizes a directory of PDFs into a local vector index.
- Answers questions using only retrieved document evidence.
- Returns readable PDF-page references with every supported claim.
- Refuses to answer when the indexed documents do not provide enough evidence.
- Provides human-readable and JSON output for interactive and automated use.

## Prerequisites

- Nix with flakes enabled
- A RouterAI API key
- Docker with Compose v2 when using the container workflow

PDF text is sent to the configured external embedding service during synchronization. When you ask a question, the question and retrieved excerpts are sent to the configured generation model. Do not index documents that you are not permitted to share with those services.

## Development setup

Enter the development environment and install the locked dependencies:

```bash
nix develop
just setup
```

Create a local configuration and an environment file for your API key:

```bash
cp rag.toml.example rag.toml
cp .env.example .env
```

Set `ROUTERAI_API_KEY` in `.env`, which git ignores. `just` and Docker Compose read this file; a variable already exported in your shell takes precedence.

Edit `rag.toml` so that `[corpus].path` points to the directory containing your PDFs, then verify the complete setup:

```bash
just doctor rag.toml
```

## Usage

Preview corpus changes without modifying the index:

```bash
just sync rag.toml --dry-run
```

Synchronize the corpus:

```bash
just sync rag.toml
```

Ask a question:

```bash
just ask "Чем знания отличаются от данных?" rag.toml
```

Example output:

```text
Данные представляют конкретные факты, полученные в результате наблюдений или измерений, а знания отражают связи и закономерности, сформированные на основе опыта. [lesson02.pdf, PDF p. 1]
```

Use JSON output when integrating the CLI with another program:

```bash
just ask "Чем знания отличаются от данных?" rag.toml --json
just sync rag.toml --json
```

Ask several questions without restarting the program:

```bash
just chat rag.toml
```

`chat` prints a `> ` prompt on stderr when it runs in a terminal and reads one question per line. Every question is answered exactly like `rag ask`, with no memory of the earlier ones: source IDs restart at `S1` and a follow-up such as "and what about the second one?" has no context. A blank line is skipped, and a failing question prints `error: ...` and the session continues. End it with `/exit`, Ctrl-D, or Ctrl-C; all three exit with code 0. With `--json` each answer is one JSON object per line. The configuration is read once at start, so restart `chat` after changing `rag.toml`; run `sync` in another terminal as needed, because the next question sees the updated index.

Each question is independent. Run `sync` again after adding, changing, or removing PDFs. The configured corpus is authoritative, so a successful synchronization also removes indexed documents that no longer exist in the corpus directory. Use `--dry-run` before applying uncertain changes.

A missing or unreadable corpus directory is an error, never an empty corpus. If the corpus holds no PDFs while the index still holds documents, `sync` refuses to run; pass `--allow-empty-corpus` to remove them all. A PDF without a text layer, such as a scan, produces a warning and stays out of the index; if an earlier version of it was indexed, its chunks are removed.

## Container image

SemVer releases are published to GitHub Container Registry for Linux on AMD64 and ARM64. The image contains Python, the application, locked runtime dependencies, and a default configuration for `/data/corpus` and `/data/state`. It never contains API credentials, PDFs, or an index.

Use the versioned image directly with a read-only corpus and a persistent state volume:

```bash
export ROUTERAI_API_KEY='your-api-key'
export RAG_IMAGE='ghcr.io/gpuslave/simple-rag:0.1.0'

docker volume create page-rag-state

rag_container() {
  docker run --rm \
    --read-only \
    --tmpfs /tmp:size=64m,mode=1777 \
    --cap-drop ALL \
    --security-opt no-new-privileges \
    --env ROUTERAI_API_KEY \
    --volume "$PWD/examples:/data/corpus:ro" \
    --volume page-rag-state:/data/state \
    "$RAG_IMAGE" "$@"
}

rag_container doctor
rag_container sync --dry-run
rag_container sync
rag_container ask "Чем знания отличаются от данных?"
```

The `latest` tag points to the newest SemVer release. Prefer an explicit version in automated environments.

To override the built-in configuration, mount a TOML file at `/app/rag.toml`. Its corpus and state paths must refer to container paths, normally `/data/corpus` and `/data/state`.

## Docker Compose

Compose provides the same mounts and runtime hardening with shorter commands. It reads `ROUTERAI_API_KEY` and `RAG_CORPUS_PATH` from your shell or from `.env` (see [Development setup](#development-setup)). `RAG_CORPUS_PATH` selects the host corpus and defaults to `./examples`.

Build the image locally and run the CLI:

```bash
docker compose build
docker compose run --rm rag doctor
docker compose run --rm rag sync --dry-run
docker compose run --rm rag sync
docker compose run --rm rag ask "Чем знания отличаются от данных?"
```

To use a published image instead of building locally:

```bash
export RAG_IMAGE='ghcr.io/gpuslave/simple-rag:0.1.0'
docker compose pull rag
docker compose run --rm rag doctor
```

The `page-rag_rag-state` volume keeps the Qdrant index when one-shot containers exit. Remove the stored index deliberately with:

```bash
docker compose down --volumes
```

## Commands

Run `just` to list all available commands.

### Application

| Command | Purpose |
| --- | --- |
| `just doctor rag.toml` | Check paths, credentials, and model availability. |
| `just sync rag.toml --dry-run` | Preview corpus changes. |
| `just sync rag.toml` | Synchronize PDFs into the local index. |
| `just sync rag.toml --allow-empty-corpus` | Empty the index when the corpus has no PDFs. |
| `just ask "Question" rag.toml` | Answer a question with page references. |
| `just ask "Question" rag.toml --json` | Return the validated answer as JSON. |
| `just chat rag.toml` | Answer independent questions in a loop until `/exit`. |
| `just chat rag.toml --json` | Same, with one JSON answer per line. |

### Development

| Command | Purpose |
| --- | --- |
| `just setup` | Install locked dependencies. |
| `just test` | Run offline tests. |
| `just test-live` | Run opt-in RouterAI integration tests. |
| `just coverage` | Run tests with the required coverage threshold. |
| `just lint` | Check lint rules and formatting. |
| `just format` | Apply safe lint fixes and formatting. |
| `just typecheck` | Run strict static type checks. |
| `just check` | Run every offline CI check. |
| `just build` | Build the wheel and source distribution. |

## RAG pipeline

The application has two connected paths: `sync` prepares searchable evidence, and `ask` retrieves that evidence before generating an answer.

```mermaid
flowchart TB
    subgraph sync [Corpus synchronization]
        PDFs[PDF corpus] --> Pages[Page extraction]
        Pages --> Chunks[Page-bounded chunks]
        Chunks --> DocumentEmbeddings[Chunk embeddings]
        DocumentEmbeddings --> Qdrant[(Local Qdrant index)]
    end

    subgraph ask [Question answering]
        Question[Question] --> QueryEmbedding[Question embedding]
        QueryEmbedding --> DenseSearch[Dense similarity search]
        DenseSearch --> Evidence[Evidence selection]
        Evidence --> Generation[Structured generation]
        Generation --> Validation[Citation validation]
        Validation --> Answer[Answer with page references]
    end

    Qdrant --> DenseSearch
```

### Page extraction and chunking

Synchronization starts by extracting text from each PDF page independently. Keeping page boundaries intact is essential: every later chunk can be traced back to one viewer-visible PDF page.

Long pages are divided with a recursive, token-aware text splitter. The splitter uses the `cl100k_base` tokenizer and the configurable `[chunking].size` and `[chunking].overlap` values. Overlap preserves context around split boundaries, at the cost of storing some repeated text. Chunks never cross page boundaries and retain their document path, content version, page number, optional page label, position, and original text.

### Embeddings and Qdrant

Each chunk is sent to the configured embedding model, which converts the text into a dense numeric vector. Semantically related passages should occupy nearby regions of the embedding space even when they do not share the same words.

Qdrant stores each vector together with the chunk metadata required for retrieval and citations. The collection uses cosine distance, so search ranks vectors by their direction rather than their absolute magnitude. This project uses Qdrant's persistent embedded mode: the vector index and synchronization state live under the configured `[state].path`, and no separate Qdrant server is required.

Synchronization treats the PDF directory as authoritative. Unchanged document versions are skipped, changed versions are replaced, and documents missing from the corpus are removed only after the remaining corpus synchronizes successfully. A document counts as unchanged only when its indexed chunks are exactly the chunks that the current file and `[chunking]` settings produce. Only new chunks are embedded, and the new chunks are written before the old ones are deleted, so a changed configuration or an interrupted run is repaired by the next `sync`.

### Dense retrieval and ANN

When a question is asked, the same embedding model converts it into a query vector. The dense retriever asks Qdrant for chunks whose vectors have the highest cosine similarity to that query. This is semantic retrieval: it can match related meaning without requiring exact keyword overlap, although names, identifiers, and other exact terms can still be challenging for a dense-only retriever.

A naive exact nearest-neighbor search compares the query with every stored vector. Approximate nearest-neighbor (ANN) indexes trade a small amount of recall for much faster searches over large collections. Qdrant uses the graph-based HNSW algorithm for indexed dense-vector search and allows exact search when requested; its [indexing guide](https://qdrant.tech/documentation/manage-data/indexing/) and [search guide](https://qdrant.tech/documentation/search/) explain these modes and their tuning controls.

This application does not force HNSW or exact search parameters. It uses embedded local Qdrant, which is intended for smaller collections and may use an exact scan instead of an ANN path. The application contract is therefore cosine-ranked dense retrieval, not a guarantee that every query executes through HNSW.

The highest-ranked candidates are deduplicated, capped per page, and limited to an overall evidence set using the `[retrieval]` configuration. This prevents one long page from crowding out the rest of the corpus.

### Generation and citations

The generation model receives the question and selected chunks, each labeled with a request-local source ID. It must return a structured answer in which every factual claim cites one or more of those IDs.

Before anything is printed, the application verifies that claims are non-empty and that every cited ID belongs to the retrieved evidence. Chunk-level evidence citations retain scores and excerpts for auditability, while multiple chunks from the same PDF page are normalized into one user-facing page reference. Invalid or unsupported answers fail closed instead of being rendered as grounded results.

## Project documentation

- [Example configuration](rag.toml.example)
- [Domain glossary](CONTEXT.md)
- [Architecture decisions](docs/adr)
- [MIT license](LICENSE)
