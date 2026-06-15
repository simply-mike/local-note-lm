"""Document ingestion, loading, and chunking for project knowledge bases."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)

from src.core.project_manager import ProjectManager
from src.utils.helpers import current_timestamp
from src.utils.logging import get_logger


class DocumentProcessor:
    """Copy uploaded files into a project and convert them into chunked LangChain documents."""

    def __init__(self, config: dict[str, Any], project_manager: ProjectManager) -> None:
        self.config = config
        self.project_manager = project_manager
        self.logger = get_logger(__name__)
        self.supported_extensions = {ext.lower() for ext in config["documents"]["supported_extensions"]}
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config["documents"]["chunk_size"],
            chunk_overlap=config["documents"]["chunk_overlap"],
        )

    def ingest_files(self, project_slug: str, file_paths: list[str]) -> tuple[list[Document], list[str]]:
        """Copy uploaded files into project storage, load them, and return chunked documents."""
        if not file_paths:
            return [], []

        project_paths = self.project_manager.get_project_paths(project_slug)
        processed_chunks: list[Document] = []
        imported_files: list[str] = []

        for file_path_str in file_paths:
            source_path = Path(file_path_str)
            if not source_path.exists() or not source_path.is_file():
                raise FileNotFoundError(f"Uploaded file not found: {source_path}")
            if source_path.suffix.lower() not in self.supported_extensions:
                raise ValueError(f"Unsupported file type: {source_path.suffix}")

            target_path = self._resolve_target_path(project_paths.documents_dir, source_path.name)
            shutil.copy2(source_path, target_path)

            try:
                loaded_documents = self._load_file(target_path)
            except Exception:
                target_path.unlink(missing_ok=True)
                raise

            chunked_documents = self._chunk_documents(loaded_documents, source_name=target_path.name)
            processed_chunks.extend(chunked_documents)
            imported_files.append(target_path.name)
            self.logger.info("Ingested %s into project '%s'", target_path.name, project_slug)

        self.project_manager.refresh_document_count(project_slug)
        return processed_chunks, imported_files

    def load_existing_project_documents(self, project_slug: str) -> list[Document]:
        """Reload all source files from a project and return chunked documents."""
        documents: list[Document] = []
        for filename in self.project_manager.list_project_documents(project_slug):
            path = self.project_manager.get_project_paths(project_slug).documents_dir / filename
            documents.extend(self._chunk_documents(self._load_file(path), source_name=filename))
        return documents

    def _load_file(self, path: Path) -> list[Document]:
        """Load one source file with the matching LangChain loader."""
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            loader = PyPDFLoader(str(path))
        elif suffix == ".docx":
            loader = Docx2txtLoader(str(path))
        elif suffix == ".md":
            loader = TextLoader(str(path), encoding="utf-8")
        elif suffix == ".txt":
            loader = TextLoader(str(path), encoding="utf-8")
        else:
            raise ValueError(f"No loader configured for extension: {suffix}")

        documents = loader.load()
        if not documents:
            raise ValueError(f"No content extracted from {path.name}")
        return documents

    def _chunk_documents(self, documents: list[Document], source_name: str) -> list[Document]:
        """Split loaded documents into retrieval-ready chunks with consistent metadata."""
        for document in documents:
            document.metadata = {
                **document.metadata,
                "source": source_name,
                "ingested_at": current_timestamp(),
            }

        chunks = self.text_splitter.split_documents(documents)
        for index, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = index
        return chunks

    def _resolve_target_path(self, documents_dir: Path, filename: str) -> Path:
        """Create a non-destructive destination path when a filename already exists."""
        candidate = documents_dir / filename
        if not candidate.exists():
            return candidate

        stem = candidate.stem
        suffix = candidate.suffix
        counter = 2
        while True:
            renamed = documents_dir / f"{stem}_{counter}{suffix}"
            if not renamed.exists():
                return renamed
            counter += 1
