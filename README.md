# Local Note LM

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![uv locked](https://img.shields.io/badge/uv-locked-6E56CF?style=flat-square&logo=uv&logoColor=white)
![Ruff 0.17.7](https://img.shields.io/badge/Ruff-0.17.7-316DCA?style=flat-square&logo=ruff&logoColor=white)
![Gradio 4.44.1](https://img.shields.io/badge/Gradio-4.44.1-FF7C00?style=flat-square&logo=gradio&logoColor=white)
![Chroma 0.5.23](https://img.shields.io/badge/Chroma-0.5.23-4668FF?style=flat-square)

## Overview

Local retrieval-augmented generation (RAG) chatbot for personal documents. The
Gradio UI streams answers and cites the chunks retrieved by LangChain and Chroma.
Each project keeps its documents, Chroma index, and chat history on your device.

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
