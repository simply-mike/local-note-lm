# Local Note LM

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![uv locked](https://img.shields.io/badge/uv-locked-6E56CF?style=flat-square&logo=uv&logoColor=white)
![Ruff 0.17.7](https://img.shields.io/badge/Ruff-0.17.7-316DCA?style=flat-square&logo=ruff&logoColor=white)
![Gradio 4.44.1](https://img.shields.io/badge/Gradio-4.44.1-FF7C00?style=flat-square&logo=gradio&logoColor=white)
![Chroma 0.5.23](https://img.shields.io/badge/Chroma-0.5.23-4668FF?style=flat-square)

## Overview

A local chatbot for asking questions about your own documents. It uses
retrieval-augmented generation (RAG) to find relevant passages in a project and
include them in the prompt. Open those passages from the chat to check an answer.

## Use cases

- **Research and study.** Upload a few papers and your reading notes, ask how two
  authors define a term, and compare the cited passages.
- **Personal reference.** Keep manuals and troubleshooting notes in a project.
  Ask for a procedure and open the source passage before following the steps.
- **Project handover.** Collect meeting notes and design decisions, then ask
  why an option was chosen. Keep unrelated work in separate projects.

## Quick start

Requires uv and Ollama. If Ollama is stopped, run `ollama serve` in another
terminal. Pull the chat model with `ollama pull llama3.2:3b`. From the repository
root, install the launcher with uv.

```bash
uv tool install --python 3.12 .
local-note-lm
```

Open the [local Gradio UI](http://127.0.0.1:7860). Indexing your first document
downloads the default embedding model, `ai-forever/sbert_large_nlu_ru`, to the
user cache. To run directly from a checkout with the locked dependencies, use
`uv run --locked local-note-lm`.

## Usage

Create a sample document from the repository root.

```bash
printf 'Библиотека открывается в 09:00.\n' > "${TMPDIR:-/tmp}/local-note-demo.txt"
```

1. Enter a project name and click **Создать проект**.
2. Upload the sample file under **Документы** and click **Индексировать документы**.
   The uploader accepts PDF, TXT, DOCX, and Markdown.
3. Ask *Во сколько открывается библиотека?* in the chat. Open the
   `local-note-demo.txt` citation to read the retrieved passage.
4. Restart `local-note-lm`. The project selector restores the latest project,
   including its document list, chat history, and citation links.

## How it works

### Ingestion and index

1. The [document processor](src/local_note_lm/core/document_processor.py) copies
   uploads into the active project's `documents/` directory and extracts text
   with a format-specific loader. LangChain splits the text into chunks of up
   to 1,000 characters with a 200-character overlap target. Each chunk carries
   the source filename and chunk number, plus metadata provided by the loader.
2. The [RAG pipeline](src/local_note_lm/core/rag_pipeline.py) embeds the chunks
   on the CPU using `ai-forever/sbert_large_nlu_ru` by default and normalizes
   the vectors. It stores the vectors, chunk text, and metadata in a dedicated
   Chroma collection inside the project's `chroma_db/` directory.
3. Chroma 0.5.23 stores text, metadata, and the write-ahead log in SQLite and
   keeps a persistent HNSW vector index. Newly written vectors can also be found
   through an in-memory brute-force buffer until they are added to HNSW.
   The app uses Chroma's default `l2` distance.
   [Storage layout](https://cookbook.chromadb.dev/core/storage-layout/) ·
   [Chroma 0.5.23 index configuration](https://github.com/chroma-core/chroma/blob/0.5.23/chromadb/segment/impl/vector/hnsw_params.py) ·
   [Persistent vector index](https://github.com/chroma-core/chroma/blob/0.5.23/chromadb/segment/impl/vector/local_persistent_hnsw.py)

### From question to answer

1. The retriever embeds the current question with the same model and searches
   the active project's collection. By default, Chroma returns up to six
   chunks by vector similarity. Those chunks go straight into the prompt
   without a separate reranker.
2. The [chat manager](src/local_note_lm/core/chat_manager.py) builds the prompt
   from those passages, the last eight chat messages, and the current
   question. It streams the answer from Ollama's `llama3.2:3b` by default.
   Follow-up questions work best when they name the topic to retrieve because
   the retriever only sees the current question.
3. The app builds citation links from the retrieved chunks. Open a link to
   check the passage against the answer, particularly when the question asks
   for a fact or a procedure. The project keeps its files, index, and chat
   history on disk between sessions.

With the default loopback Ollama endpoint, both embedding and generation run on
the same machine after model downloads. If you configure a remote generation
endpoint, the prompt and retrieved passages are sent to that endpoint.

## Configuration

The data directory is `~/Library/Application Support/local-note-lm` on macOS and
`${XDG_DATA_HOME:-$HOME/.local/share}/local-note-lm` on Linux. Use `--data-dir` to
override it. Projects live under `projects/<project-slug>/` in that directory.
To reopen projects from an older checkout, pass the checkout path to `--data-dir`.

Put `config.yaml` and `.env` in the data directory. A `config.yaml` can override
individual settings from the [bundled defaults](src/local_note_lm/defaults.yaml).
Use `--config` to load a different YAML file. For Ollama, set `OLLAMA_MODEL`
and `OLLAMA_BASE_URL` in `.env`. For an OpenAI-compatible vLLM server, set
`llm.provider` to `vllm` in YAML and configure the `VLLM_*` settings from
[`.env.example`](.env.example).

## Checks

```bash
uv run --locked ruff check
uv run --locked python -m unittest discover -s tests -v
```

The smoke suite covers project creation, document ingestion, chat fallback, and source
formatting.

## Project structure

| Path | Purpose |
| --- | --- |
| [`src/local_note_lm/cli.py`](src/local_note_lm/cli.py) | Launcher and configuration |
| [`src/local_note_lm/defaults.yaml`](src/local_note_lm/defaults.yaml) | Bundled settings |
| [`src/local_note_lm/core/`](src/local_note_lm/core/) | Project storage, ingestion, retrieval, and chat |
| [`src/local_note_lm/ui/`](src/local_note_lm/ui/) | Gradio components |
| [`tests/`](tests/) | Smoke tests |
