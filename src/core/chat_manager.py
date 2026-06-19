"""Chat orchestration, persistent memory, and LLM provider abstraction."""

from __future__ import annotations

import os
import re
from typing import Any, Generator

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from src.core.project_manager import ProjectManager
from src.core.rag_pipeline import RAGPipeline
from src.utils.helpers import current_timestamp
from src.utils.logging import get_logger


class ChatManager:
    def __init__(
        self,
        config: dict[str, Any],
        project_manager: ProjectManager,
        rag_pipeline: RAGPipeline,
    ) -> None:
        self.config = config
        self.project_manager = project_manager
        self.rag_pipeline = rag_pipeline
        self.logger = get_logger(__name__)

    def answer_question(self, project_slug: str, question: str) -> Generator[dict[str, Any], None, None]:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")

        retrieved_documents = self.rag_pipeline.retrieve(project_slug, question)
        citations = self.rag_pipeline.build_citations(retrieved_documents)
        context = self._build_context(retrieved_documents)
        history = self.project_manager.load_chat_history(project_slug).get("messages", [])
        messages = self._build_chat_messages(question=question, context=context, history=history)
        llm = self._create_llm()

        answer_chunks: list[str] = []
        for chunk in llm.stream(messages):
            content = getattr(chunk, "content", "") or ""
            if not content:
                continue
            answer_chunks.append(content)
            yield {
                "answer": self._strip_generated_citations("".join(answer_chunks)),
                "citations": citations,
            }

        final_answer = self._strip_generated_citations("".join(answer_chunks))
        if not final_answer:
            final_answer = "Не удалось получить ответ от модели. Попробуйте повторить запрос."
            yield {"answer": final_answer, "citations": citations}

        self._append_message(project_slug, role="user", content=question, citations=[])
        self._append_message(project_slug, role="assistant", content=final_answer, citations=citations)
        self.logger.info("Answered question for project '%s' with %s citations", project_slug, len(citations))

    def build_project_summary(self, project_slug: str) -> str:
        context = self.rag_pipeline.collect_summary_context(project_slug)
        if not context.strip():
            return "В проекте пока нет проиндексированных документов для обзора."

        llm = self._create_llm()
        messages = [
            SystemMessage(
                content=(
                    "Ты создаёшь обзор проекта на основе документов. "
                    "Сделай компактное summary: темы, ключевые идеи, сущности, полезные наблюдения."
                )
            ),
            HumanMessage(content=f"Создай обзор проекта по следующему контексту:\n\n{context}"),
        ]
        response = llm.invoke(messages)
        return str(getattr(response, "content", "")).strip()

    def _append_message(
        self,
        project_slug: str,
        role: str,
        content: str,
        citations: list[dict[str, Any]],
    ) -> None:
        payload = self.project_manager.load_chat_history(project_slug)
        payload.setdefault("messages", []).append(
            {
                "role": role,
                "content": content,
                "timestamp": current_timestamp(),
                "citations": citations,
            }
        )
        self.project_manager.save_chat_history(project_slug, payload)

    def _build_context(self, documents: list[Any]) -> str:
        if not documents:
            return "Контекст не найден."

        blocks: list[str] = []
        for document in documents:
            source = document.metadata.get("source", "unknown")
            chunk_index = document.metadata.get("chunk_index", "n/a")
            blocks.append(f"[source={source}; chunk={chunk_index}]\n{document.page_content}")
        return "\n\n".join(blocks)

    def _build_chat_messages(
        self,
        question: str,
        context: str,
        history: list[dict[str, Any]],
    ) -> list[Any]:
        system_prompt = self.config["llm"]["system_prompt"]
        messages: list[Any] = [SystemMessage(content=system_prompt)]

        recent_history = history[-8:]
        for item in recent_history:
            role = item.get("role")
            content = item.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))

        user_prompt = (
            f"Контекст:\n{context}\n\n"
            f"Вопрос пользователя:\n{question}\n\n"
            "Сформируй ответ на русском языке. Если контекста недостаточно, скажи об этом явно. "
            "Не добавляй список источников, ссылки на файлы или служебные блоки в конце ответа."
        )
        messages.append(HumanMessage(content=user_prompt))
        return messages

    def _strip_generated_citations(self, answer: str) -> str:
        normalized = answer.strip()
        if not normalized:
            return ""

        pattern = re.compile(r"\n\s*Источники\s*:\s*$", flags=re.IGNORECASE)
        match = pattern.search(normalized)
        if match:
            return normalized[: match.start()].rstrip()

        pattern = re.compile(r"\n\s*Источники\s*:\s*\n", flags=re.IGNORECASE)
        match = pattern.search(normalized)
        if match:
            return normalized[: match.start()].rstrip()

        return normalized

    def _create_llm(self) -> Any:
        llm_config = self.config["llm"]
        provider = llm_config["provider"].lower()

        if provider == "ollama":
            ollama_cfg = llm_config["ollama"]
            base_url = os.getenv(ollama_cfg["base_url_env"], ollama_cfg["default_base_url"])
            return ChatOllama(
                model=ollama_cfg["model"],
                base_url=base_url,
                temperature=llm_config["temperature"],
            )

        if provider == "vllm":
            vllm_cfg = llm_config["vllm"]
            return ChatOpenAI(
                model=os.getenv(vllm_cfg["model_env"], vllm_cfg["default_model"]),
                base_url=os.getenv(vllm_cfg["base_url_env"], vllm_cfg["default_base_url"]),
                api_key=os.getenv(vllm_cfg["api_key_env"], vllm_cfg["default_api_key"]),
                temperature=llm_config["temperature"],
                max_tokens=llm_config["max_tokens"],
                streaming=llm_config["streaming"],
            )

        raise ValueError(f"Unsupported LLM provider: {provider}")
