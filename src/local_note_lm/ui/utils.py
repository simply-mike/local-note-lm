from __future__ import annotations

import re
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.parse import quote


def build_project_choices(projects: list[dict[str, Any]]) -> list[str]:
    return [project["slug"] for project in projects]


def format_project_status(metadata: dict[str, Any]) -> str:
    if not metadata:
        return "Проект не выбран."
    return (
        f"### {metadata.get('name', metadata.get('slug', 'project'))}\n"
        f"- slug: `{metadata.get('slug', '-')}`\n"
        f"- документов: `{metadata.get('document_count', 0)}`\n"
        f"- обновлён: `{metadata.get('updated_at', '-')}`"
    )


def list_documents_markdown(documents: list[str]) -> str:
    if not documents:
        return "Документы пока не загружены."
    lines = ["### Документы"] + [f"- `{name}`" for name in documents]
    return "\n".join(lines)


def format_citations(citations: list[dict[str, Any]], excerpt_dir: Path) -> str:
    if not citations:
        return "Источники: не найдены"
    lines = ["Источники:"]
    for citation in citations:
        label = f"{citation['source']} · фрагмент {citation['chunk_index']}"
        preview = citation["preview"]
        excerpt = f"{label}\n\n{preview}\n".encode()
        path = excerpt_dir / f"{sha256(excerpt).hexdigest()}.txt"
        if not path.exists():
            path.write_bytes(excerpt)
        escaped_label = re.sub(r"([\\\[\]`])", r"\\\1", label)
        lines.append(f"- [{escaped_label}](/file={quote(path.as_posix(), safe='/:')})")
    return "\n".join(lines)


def render_answer(answer: str, citations: list[dict[str, Any]], excerpt_dir: Path) -> str:
    answer = answer.strip()
    citations_block = format_citations(citations, excerpt_dir)
    if not answer:
        return citations_block
    return f"{answer}\n\n{citations_block}"


def format_chat_history_for_gradio(
    messages: list[dict[str, Any]], excerpt_dir: Path
) -> list[dict[str, str]]:
    formatted: list[dict[str, str]] = []
    for item in messages:
        content = str(item.get("content", ""))
        if item.get("role") == "assistant" and item.get("citations"):
            content = render_answer(content, item["citations"], excerpt_dir)
        formatted.append({"role": item.get("role", "assistant"), "content": content})
    return formatted
