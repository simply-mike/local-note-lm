"""Persistent retrieval pipeline built on HuggingFace embeddings and Chroma."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from langchain.schema import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from src.core.project_manager import ProjectManager
from src.utils.logging import get_logger


class RAGPipeline:
    """Manage embeddings, vector storage, retrieval, and citation preparation."""

    def __init__(self, config: dict[str, Any], project_manager: ProjectManager) -> None:
        self.config = config
        self.project_manager = project_manager
        self.logger = get_logger(__name__)
        embeddings_config = config["embeddings"]
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embeddings_config["model_name"],
            model_kwargs=embeddings_config.get("model_kwargs", {}),
            encode_kwargs=embeddings_config.get("encode_kwargs", {}),
        )

    def get_vector_store(self, project_slug: str) -> Chroma:
        """Return the persistent Chroma collection bound to one project."""
        paths = self.project_manager.get_project_paths(project_slug)
        return Chroma(
            collection_name=f"project_{project_slug}",
            persist_directory=str(paths.chroma_dir),
            embedding_function=self.embeddings,
        )

    def index_documents(self, project_slug: str, documents: list[Document]) -> int:
        """Add chunked documents to the project's persistent Chroma collection."""
        if not documents:
            return 0
        vector_store = self.get_vector_store(project_slug)
        vector_store.add_documents(documents)
        self.logger.info("Indexed %s chunks for project '%s'", len(documents), project_slug)
        return len(documents)

    def delete_document_chunks(self, project_slug: str, source_filename: str) -> int:
        """Delete all vector entries whose source matches the removed original document."""
        vector_store = self.get_vector_store(project_slug)
        collection = vector_store.get(where={"source": source_filename})
        ids = collection.get("ids", [])
        if ids:
            vector_store.delete(ids=ids)
        self.logger.info("Deleted %s chunks for file '%s' in project '%s'", len(ids), source_filename, project_slug)
        return len(ids)

    def retrieve(self, project_slug: str, query: str) -> list[Document]:
        """Retrieve top-k relevant chunks for a user query."""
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
        """Convert retrieved chunks into compact citation payloads for UI and history."""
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
                    "preview": document.page_content[:240].strip(),
                }
            )

        return citations

    def collect_summary_context(self, project_slug: str) -> str:
        """Build a compact multi-document context string for project-level summarization."""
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
