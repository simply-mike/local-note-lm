from __future__ import annotations

from collections import defaultdict
from functools import cached_property
from typing import Any

from chromadb.config import Settings
from langchain.schema import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from local_note_lm.core.project_manager import ProjectManager
from local_note_lm.utils.logging import get_logger


class RAGPipeline:
    TELEMETRY_IMPL = "local_note_lm.utils.chroma_telemetry.NoOpProductTelemetryClient"

    def __init__(self, config: dict[str, Any], project_manager: ProjectManager) -> None:
        self.config = config
        self.project_manager = project_manager
        self.logger = get_logger(__name__)
        self.storage_config = config["storage"]

    @cached_property
    def embeddings(self) -> HuggingFaceEmbeddings:
        embeddings_config = self.config["embeddings"]
        return HuggingFaceEmbeddings(
            model_name=embeddings_config["model_name"],
            model_kwargs=embeddings_config.get("model_kwargs", {}),
            encode_kwargs=embeddings_config.get("encode_kwargs", {}),
        )

    def get_vector_store(self, project_slug: str) -> Chroma:
        paths = self.project_manager.get_project_paths(project_slug)
        return Chroma(
            collection_name=f"project_{project_slug}",
            persist_directory=str(paths.chroma_dir),
            embedding_function=self.embeddings,
            client_settings=Settings(
                is_persistent=True,
                persist_directory=str(paths.chroma_dir),
                anonymized_telemetry=self.storage_config["chroma_anonymized_telemetry"],
                chroma_product_telemetry_impl=self.TELEMETRY_IMPL,
                chroma_telemetry_impl=self.TELEMETRY_IMPL,
            ),
        )

    def index_documents(self, project_slug: str, documents: list[Document]) -> int:
        if not documents:
            return 0
        vector_store = self.get_vector_store(project_slug)
        vector_store.add_documents(documents)
        self.logger.info("Indexed %s chunks for project '%s'", len(documents), project_slug)
        return len(documents)

    def delete_document_chunks(self, project_slug: str, source_filename: str) -> int:
        vector_store = self.get_vector_store(project_slug)
        collection = vector_store.get(where={"source": source_filename})
        ids = collection.get("ids", [])
        if ids:
            vector_store.delete(ids=ids)
        self.logger.info("Deleted %s chunks for file '%s' in project '%s'", len(ids), source_filename, project_slug)
        return len(ids)

    def retrieve(self, project_slug: str, query: str) -> list[Document]:
        if not query.strip():
            return []
        vector_store = self.get_vector_store(project_slug)
        retriever = vector_store.as_retriever(
            search_type=self.config["retrieval"]["search_type"],
            search_kwargs={"k": self.config["retrieval"]["top_k"]},
        )
        try:
            return retriever.invoke(query)
        except Exception as error:
            self.logger.warning("Retrieval failed for project '%s': %s", project_slug, error)
            return []

    def build_citations(self, documents: list[Document]) -> list[dict[str, Any]]:
        citations: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, int]] = set()

        for document in documents:
            source = str(document.metadata.get("source", "unknown"))
            raw_chunk_index = document.metadata.get("chunk_index", -1)
            try:
                chunk_index = int(raw_chunk_index)
            except (TypeError, ValueError):
                chunk_index = -1
            key = (source, chunk_index)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            citations.append(
                {
                    "source": source,
                    "chunk_index": chunk_index,
                    "preview": document.page_content.strip(),
                }
            )

        return citations

    def collect_summary_context(self, project_slug: str) -> str:
        vector_store = self.get_vector_store(project_slug)
        raw = vector_store.get(limit=self.config["documents"]["summary_k"], include=["documents", "metadatas"])
        grouped: dict[str, list[str]] = defaultdict(list)

        for document_text, metadata in zip(raw.get("documents", []), raw.get("metadatas", []), strict=False):
            source = str(metadata.get("source", "unknown"))
            grouped[source].append(document_text)

        sections: list[str] = []
        for source, chunks in grouped.items():
            joined = "\n".join(chunks[:3])
            sections.append(f"[{source}]\n{joined}")
        return "\n\n".join(sections)
