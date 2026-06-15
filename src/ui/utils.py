"""Formatting helpers that adapt backend data structures to Gradio-friendly UI values."""

from __future__ import annotations

from typing import Any


def build_project_choices(projects: list[dict[str, Any]]) -> list[str]:
    """Extract project slugs for dropdown choice lists."""
    return [project["slug"] for project in projects]


def format_project_status(metadata: dict[str, Any]) -> str:
    """Render a compact Markdown summary of the selected project."""
    if not metadata:
        return "Проект не выбран."
    return (
        f"### {metadata.get('name', metadata.get('slug', 'project'))}\n"
        f"- slug: `{metadata.get('slug', '-')}`\n"
        f"- документов: `{metadata.get('document_count', 0)}`\n"
        f"- обновлён: `{metadata.get('updated_at', '-')}`"
    )


def list_documents_markdown(documents: list[str]) -> str:
    """Render uploaded documents as a simple Markdown list."""
    if not documents:
        return "Документы пока не загружены."
    lines = ["### Документы"] + [f"- `{name}`" for name in documents]
    return "\n".join(lines)


def format_citations(citations: list[dict[str, Any]]) -> str:
    """Format citations into a short Markdown appendix for chat responses."""
    if not citations:
        return "Источники: не найдены"
    lines = ["Источники:"]
    for citation in citations:
        lines.append(
            f"- `{citation['source']}` chunk `{citation['chunk_index']}`: {citation['preview']}"
        )
    return "\n".join(lines)


def format_chat_history_for_gradio(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Convert persisted history records into Gradio `type='messages'` payloads."""
    formatted: list[dict[str, str]] = []
    for item in messages:
        content = str(item.get("content", ""))
        if item.get("role") == "assistant" and item.get("citations"):
            content = f"{content}\n\n{format_citations(item['citations'])}"
        formatted.append({"role": item.get("role", "assistant"), "content": content})
    return formatted
