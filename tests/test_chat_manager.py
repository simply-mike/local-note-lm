from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from test_support import install_dependency_stubs

install_dependency_stubs()

from langchain_core.messages import AIMessage

from local_note_lm.core.chat_manager import ChatManager
from local_note_lm.core.project_manager import ProjectManager
from local_note_lm.ui.utils import format_chat_history_for_gradio


class DummyRAGPipeline:
    def retrieve(self, project_slug: str, query: str) -> list[object]:
        return []

    def build_citations(self, documents: list[object]) -> list[dict[str, str]]:
        return []

    def collect_summary_context(self, project_slug: str) -> str:
        return ""


class EmptyStreamingLLM:
    def stream(self, messages: list[object]):
        return iter(())

    def invoke(self, messages: list[object]) -> AIMessage:
        return AIMessage(content="summary")


class CitationLeakingLLM:
    def stream(self, messages: list[object]):
        return iter(
            [
                AIMessage(content="Ответ по документу.\n\n"),
                AIMessage(content="Источники:\n- fake.txt"),
            ]
        )

    def invoke(self, messages: list[object]) -> AIMessage:
        return AIMessage(content="summary")


def build_config() -> dict:
    return {
        "app": {
            "projects_root": "projects",
            "default_project_prefix": "project",
        },
        "storage": {
            "chat_history_filename": "chat_history.json",
            "metadata_filename": "metadata.json",
            "documents_dirname": "documents",
            "chroma_dirname": "chroma_db",
        },
        "llm": {
            "provider": "ollama",
            "temperature": 0.1,
            "max_tokens": 512,
            "streaming": True,
            "system_prompt": "test prompt",
            "ollama": {
                "model": "llama3.2:3b",
                "base_url_env": "OLLAMA_BASE_URL",
                "default_base_url": "http://localhost:11434",
            },
            "vllm": {
                "model_env": "VLLM_MODEL",
                "default_model": "test-model",
                "base_url_env": "VLLM_BASE_URL",
                "default_base_url": "http://localhost:8000/v1",
                "api_key_env": "VLLM_API_KEY",
                "default_api_key": "EMPTY",
            },
        },
    }


class ChatManagerSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root_path = Path(self.temp_dir.name)
        self.config = build_config()
        self.project_manager = ProjectManager(root_dir=self.root_path, config=self.config)
        self.project_manager.create_project("Smoke Project")
        self.chat_manager = ChatManager(
            config=self.config,
            project_manager=self.project_manager,
            rag_pipeline=DummyRAGPipeline(),
        )
        self.chat_manager._create_llm = lambda: EmptyStreamingLLM()

    def test_answer_question_persists_fallback_response(self) -> None:
        payloads = list(self.chat_manager.answer_question("smoke-project", "Что в документах?"))

        self.assertTrue(payloads)
        self.assertIn("Не удалось получить ответ", payloads[-1]["answer"])

        history = self.project_manager.load_chat_history("smoke-project")
        self.assertEqual(len(history["messages"]), 2)
        self.assertEqual(history["messages"][0]["role"], "user")
        self.assertEqual(history["messages"][1]["role"], "assistant")

    def test_build_project_summary_returns_empty_state_message(self) -> None:
        summary = self.chat_manager.build_project_summary("smoke-project")
        self.assertIn("пока нет проиндексированных документов", summary)

    def test_answer_question_strips_model_generated_sources_block(self) -> None:
        self.chat_manager._create_llm = lambda: CitationLeakingLLM()

        payloads = list(self.chat_manager.answer_question("smoke-project", "Что в документах?"))

        self.assertTrue(payloads)
        self.assertEqual(payloads[-1]["answer"], "Ответ по документу.")

        history = self.project_manager.load_chat_history("smoke-project")
        self.assertEqual(history["messages"][-1]["content"], "Ответ по документу.")

    def test_restored_history_renders_source_excerpt_links(self) -> None:
        citation = {"source": "notes.txt", "chunk_index": 0, "preview": "The library opens at 09:00."}
        self.chat_manager.rag_pipeline.build_citations = lambda documents: [citation]
        self.chat_manager._create_llm = lambda: CitationLeakingLLM()
        list(self.chat_manager.answer_question("smoke-project", "Когда открывается библиотека?"))

        restarted = ProjectManager(root_dir=self.root_path, config=self.config)
        excerpt_dir = self.root_path / "fresh-excerpts"
        excerpt_dir.mkdir()
        history = restarted.load_chat_history("smoke-project")["messages"]
        chat = format_chat_history_for_gradio(history, excerpt_dir)

        self.assertIn("[notes.txt · фрагмент 0](/file=", chat[-1]["content"])
        excerpt, = excerpt_dir.glob("*.txt")
        self.assertIn("The library opens at 09:00.", excerpt.read_text())


if __name__ == "__main__":
    unittest.main()
