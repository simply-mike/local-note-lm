from __future__ import annotations

from pathlib import Path
from typing import Any

import gradio as gr

from local_note_lm.core.chat_manager import ChatManager
from local_note_lm.core.document_processor import DocumentProcessor
from local_note_lm.core.project_manager import ProjectManager
from local_note_lm.core.rag_pipeline import RAGPipeline
from local_note_lm.ui.utils import (
    build_project_choices,
    format_chat_history_for_gradio,
    format_project_status,
    list_documents_markdown,
    render_answer,
)
from local_note_lm.utils.logging import get_logger


def build_app(
    config: dict[str, Any],
    project_manager: ProjectManager,
    document_processor: DocumentProcessor,
    rag_pipeline: RAGPipeline,
    chat_manager: ChatManager,
    excerpt_dir: Path,
) -> gr.Blocks:
    logger = get_logger(__name__)

    def create_project(name: str, description: str):
        if not name.strip():
            raise gr.Error("Введите название проекта.")
        metadata = project_manager.create_project(name, description)
        choices = build_project_choices(project_manager.list_projects())
        status = format_project_status(metadata)
        return (
            gr.update(choices=choices, value=metadata["slug"]),
            status,
            list_documents_markdown([]),
            "",
            [],
        )

    def load_project(project_slug: str):
        if not project_slug:
            return "Проект не выбран.", list_documents_markdown([]), []
        metadata = project_manager.load_project_metadata(project_slug)
        history = project_manager.load_chat_history(project_slug).get("messages", [])
        return (
            format_project_status(metadata),
            list_documents_markdown(project_manager.list_project_documents(project_slug)),
            format_chat_history_for_gradio(history, excerpt_dir),
        )

    def upload_documents(project_slug: str, files: list[Any]):
        if not project_slug:
            raise gr.Error("Сначала выберите проект.")
        if not files:
            raise gr.Error("Выберите хотя бы один файл.")

        file_paths = [str(file) if isinstance(file, str) else file.name for file in files]
        chunks, imported_files = document_processor.ingest_files(project_slug, file_paths)
        rag_pipeline.index_documents(project_slug, chunks)
        metadata = project_manager.refresh_document_count(project_slug)
        logger.info("Uploaded %s files into project '%s'", len(imported_files), project_slug)
        return format_project_status(metadata), list_documents_markdown(project_manager.list_project_documents(project_slug))

    def ask_question(project_slug: str, question: str, history: Any):
        if not project_slug:
            raise gr.Error("Сначала выберите проект.")
        if not question.strip():
            raise gr.Error("Введите вопрос.")

        history = history or []
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": ""})

        for payload in chat_manager.answer_question(project_slug, question):
            history[-1]["content"] = render_answer(
                payload["answer"], payload["citations"], excerpt_dir
            )
            yield history, ""

    def summarize_project(project_slug: str):
        if not project_slug:
            raise gr.Error("Сначала выберите проект.")
        return chat_manager.build_project_summary(project_slug)

    def clear_chat(project_slug: str):
        if not project_slug:
            raise gr.Error("Сначала выберите проект.")
        project_manager.clear_chat_history(project_slug)
        return []

    def delete_document(project_slug: str, filename: str):
        if not project_slug:
            raise gr.Error("Сначала выберите проект.")
        if not filename:
            raise gr.Error("Введите имя документа для удаления.")
        project_manager.delete_project_document(project_slug, filename)
        rag_pipeline.delete_document_chunks(project_slug, filename)
        metadata = project_manager.refresh_document_count(project_slug)
        return format_project_status(metadata), list_documents_markdown(project_manager.list_project_documents(project_slug))

    initial_projects = build_project_choices(project_manager.list_projects())

    with gr.Blocks(title=config["app"]["title"]) as app:
        gr.Markdown(f"# {config['app']['title']}")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("## Проекты")
                project_selector = gr.Dropdown(
                    label="Выберите проект",
                    choices=initial_projects,
                    value=initial_projects[0] if initial_projects else None,
                )
                project_name = gr.Textbox(label="Новый проект")
                project_description = gr.Textbox(label="Описание проекта", lines=3)
                create_button = gr.Button("Создать проект", variant="primary")
                project_status = gr.Markdown("Проект не выбран.")

                with gr.Tab("Документы"):
                    uploader = gr.File(
                        label=config["ui"]["upload_label"],
                        file_count="multiple",
                        type="filepath",
                    )
                    upload_button = gr.Button("Индексировать документы")
                    documents_view = gr.Markdown(list_documents_markdown([]))
                    delete_document_name = gr.Textbox(label="Имя документа для удаления")
                    delete_document_button = gr.Button(config["ui"]["delete_document_button_label"])

                with gr.Tab("Проект"):
                    summary_button = gr.Button(config["ui"]["summary_button_label"])
                    summary_output = gr.Markdown()
                    clear_chat_button = gr.Button(config["ui"]["clear_chat_button_label"])

            with gr.Column(scale=2):
                chatbot = gr.Chatbot(label=config["ui"]["chat_label"], type="messages", height=600)
                question_box = gr.Textbox(label="Ваш вопрос", lines=3, placeholder="Спросите что-нибудь по документам")
                ask_button = gr.Button("Отправить", variant="primary")

        create_button.click(
            fn=create_project,
            inputs=[project_name, project_description],
            outputs=[project_selector, project_status, documents_view, question_box, chatbot],
            show_api=False,
        )
        project_selector.change(
            fn=load_project,
            inputs=[project_selector],
            outputs=[project_status, documents_view, chatbot],
            show_api=False,
        )
        app.load(
            fn=load_project,
            inputs=[project_selector],
            outputs=[project_status, documents_view, chatbot],
            show_api=False,
        )
        upload_button.click(
            fn=upload_documents,
            inputs=[project_selector, uploader],
            outputs=[project_status, documents_view],
            show_api=False,
        )
        ask_button.click(
            fn=ask_question,
            inputs=[project_selector, question_box, chatbot],
            outputs=[chatbot, question_box],
            show_api=False,
        )
        question_box.submit(
            fn=ask_question,
            inputs=[project_selector, question_box, chatbot],
            outputs=[chatbot, question_box],
            show_api=False,
        )
        summary_button.click(
            fn=summarize_project,
            inputs=[project_selector],
            outputs=[summary_output],
            show_api=False,
        )
        clear_chat_button.click(
            fn=clear_chat,
            inputs=[project_selector],
            outputs=[chatbot],
            show_api=False,
        )
        delete_document_button.click(
            fn=delete_document,
            inputs=[project_selector, delete_document_name],
            outputs=[project_status, documents_view],
            show_api=False,
        )

    return app
