# Local Note LM

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![uv locked](https://img.shields.io/badge/uv-locked-6E56CF?style=flat-square&logo=uv&logoColor=white)
![Ruff 0.17.7](https://img.shields.io/badge/Ruff-0.17.7-316DCA?style=flat-square&logo=ruff&logoColor=white)
![Gradio 4.44.1](https://img.shields.io/badge/Gradio-4.44.1-FF7C00?style=flat-square&logo=gradio&logoColor=white)
![Chroma 0.5.23](https://img.shields.io/badge/Chroma-0.5.23-4668FF?style=flat-square)

## Overview

Local retrieval-augmented generation (RAG) chatbot for personal documents. The
Gradio UI streams answers and cites the chunks retrieved by LangChain and Chroma.
Each project keeps its own documents, Chroma index, chat history, and metadata
under `projects/<project-slug>/`.

## Quick start

Requires Python 3.12 and uv, with a running Ollama instance. Run the commands from the
repository root. If Ollama is installed and the server is stopped, run
`ollama serve` in another terminal first.

```bash
uv sync --locked
cp .env.example .env
ollama pull llama3.2:3b
uv run --locked python -m src.main
```

Open the [local Gradio UI](http://127.0.0.1:7860). The default embedding model,
`ai-forever/sbert_large_nlu_ru`, is downloaded on first use and cached in `.cache/`.

## Usage

Create a sample document from the repository root.

```bash
printf 'Библиотека открывается в 09:00.\n' > "${TMPDIR:-/tmp}/local-note-demo.txt"
```

1. Enter a project name and click **Создать проект**.
2. Upload the sample file under **Документы** and click **Индексировать документы**.
   The uploader accepts PDF, TXT, DOCX, and Markdown.
3. Ask *Во сколько открывается библиотека?* in the chat. The answer should cite
   `local-note-demo.txt` and mention `09:00`.

## Configuration

[`config.yaml`](config.yaml) controls the provider, model, document chunking, and
retrieval depth. For Ollama, set the model in `llm.ollama.model` and the endpoint
in `OLLAMA_BASE_URL` in `.env`. To use an OpenAI-compatible vLLM server, set
`llm.provider` to `vllm` and configure `VLLM_BASE_URL`, `VLLM_MODEL`, and
`VLLM_API_KEY` as shown in [`.env.example`](.env.example).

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
| [`src/main.py`](src/main.py) | Gradio entry point |
| [`config.yaml`](config.yaml) | App, storage, model, and retrieval settings |
| [`src/core/`](src/core/) | Project storage, ingestion, retrieval, and chat |
| [`src/ui/`](src/ui/) | Gradio components |
| [`tests/`](tests/) | Smoke tests |
