"""Project storage management for persistent multi-project RAG workspaces."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils.helpers import (
    current_timestamp,
    ensure_directory,
    load_json_file,
    save_json_file,
    slugify_name,
)
from src.utils.logging import get_logger


@dataclass(slots=True)
class ProjectPaths:
    """Convenience container for the core filesystem paths of one project."""

    root: Path
    documents_dir: Path
    chroma_dir: Path
    metadata_file: Path
    chat_history_file: Path


class ProjectManager:
    """Create, list, update, and clean persistent project workspaces."""

    def __init__(self, root_dir: Path, config: dict[str, Any]) -> None:
        self.root_dir = root_dir
        self.config = config
        self.logger = get_logger(__name__)
        self.projects_root = ensure_directory(root_dir / config["app"]["projects_root"])
        self.storage_config = config["storage"]

    def list_projects(self) -> list[dict[str, Any]]:
        """Return all discovered projects sorted by last update time descending."""
        projects: list[dict[str, Any]] = []
        for project_dir in self.projects_root.iterdir():
            if not project_dir.is_dir():
                continue
            metadata_file = project_dir / self.storage_config["metadata_filename"]
            if not metadata_file.exists():
                continue
            metadata = load_json_file(metadata_file, default={})
            if metadata:
                projects.append(metadata)

        return sorted(projects, key=lambda item: item.get("updated_at", ""), reverse=True)

    def create_project(self, name: str, description: str = "") -> dict[str, Any]:
        """Create a new project folder structure and return its metadata."""
        normalized_name = name.strip()
        if not normalized_name:
            raise ValueError("Project name must not be empty.")

        slug = self._build_unique_slug(name)
        paths = self.get_project_paths(slug)

        ensure_directory(paths.root)
        ensure_directory(paths.documents_dir)
        ensure_directory(paths.chroma_dir)

        timestamp = current_timestamp()
        metadata = {
            "name": normalized_name,
            "slug": slug,
            "description": description.strip(),
            "created_at": timestamp,
            "updated_at": timestamp,
            "document_count": 0,
        }
        save_json_file(paths.metadata_file, metadata)
        self.initialize_chat_history(slug)
        self.logger.info("Created project '%s' at %s", slug, paths.root)
        return metadata

    def get_project_paths(self, project_slug: str) -> ProjectPaths:
        """Build all core filesystem paths for a given project slug."""
        project_root = self.projects_root / project_slug
        return ProjectPaths(
            root=project_root,
            documents_dir=project_root / self.storage_config["documents_dirname"],
            chroma_dir=project_root / self.storage_config["chroma_dirname"],
            metadata_file=project_root / self.storage_config["metadata_filename"],
            chat_history_file=project_root / self.storage_config["chat_history_filename"],
        )

    def load_project_metadata(self, project_slug: str) -> dict[str, Any]:
        """Load the metadata JSON of a project."""
        self._require_project(project_slug)
        return load_json_file(self.get_project_paths(project_slug).metadata_file, default={})

    def save_project_metadata(self, project_slug: str, metadata: dict[str, Any]) -> None:
        """Persist project metadata and refresh the update timestamp."""
        self._require_project(project_slug)
        metadata["updated_at"] = current_timestamp()
        save_json_file(self.get_project_paths(project_slug).metadata_file, metadata)

    def initialize_chat_history(self, project_slug: str) -> None:
        """Ensure an empty chat history file exists for a project."""
        save_json_file(self.get_project_paths(project_slug).chat_history_file, {"messages": []})

    def load_chat_history(self, project_slug: str) -> dict[str, Any]:
        """Load chat history from disk with a safe empty default."""
        self._require_project(project_slug)
        payload = load_json_file(self.get_project_paths(project_slug).chat_history_file, default={"messages": []})
        if not isinstance(payload, dict):
            return {"messages": []}
        messages = payload.get("messages", [])
        if not isinstance(messages, list):
            return {"messages": []}
        return {"messages": messages}

    def save_chat_history(self, project_slug: str, payload: dict[str, Any]) -> None:
        """Persist chat history and touch project metadata."""
        self._require_project(project_slug)
        save_json_file(self.get_project_paths(project_slug).chat_history_file, payload)
        metadata = self.load_project_metadata(project_slug)
        if metadata:
            metadata["updated_at"] = current_timestamp()
            save_json_file(self.get_project_paths(project_slug).metadata_file, metadata)

    def clear_chat_history(self, project_slug: str) -> None:
        """Remove all saved messages while keeping project documents and embeddings."""
        self._require_project(project_slug)
        self.initialize_chat_history(project_slug)
        self.logger.info("Cleared chat history for project '%s'", project_slug)

    def list_project_documents(self, project_slug: str) -> list[str]:
        """List original uploaded documents for a project."""
        self._require_project(project_slug)
        documents_dir = self.get_project_paths(project_slug).documents_dir
        if not documents_dir.exists():
            return []
        return sorted(path.name for path in documents_dir.iterdir() if path.is_file())

    def delete_project_document(self, project_slug: str, filename: str) -> Path:
        """Delete one original document file and return its filesystem path."""
        self._require_project(project_slug)
        safe_name = Path(filename).name
        if safe_name != filename or safe_name in {"", ".", ".."}:
            raise ValueError("Invalid document filename.")
        document_path = self.get_project_paths(project_slug).documents_dir / safe_name
        if not document_path.exists():
            raise FileNotFoundError(f"Document '{safe_name}' not found in project '{project_slug}'.")
        document_path.unlink()
        self.logger.info("Deleted document '%s' from project '%s'", safe_name, project_slug)
        return document_path

    def refresh_document_count(self, project_slug: str) -> dict[str, Any]:
        """Recalculate and persist the number of original documents in a project."""
        self._require_project(project_slug)
        metadata = self.load_project_metadata(project_slug)
        metadata["document_count"] = len(self.list_project_documents(project_slug))
        self.save_project_metadata(project_slug, metadata)
        return metadata

    def project_exists(self, project_slug: str) -> bool:
        """Check whether a project folder already exists."""
        return self.get_project_paths(project_slug).root.exists()

    def _build_unique_slug(self, raw_name: str) -> str:
        """Generate a stable unique slug for a user-visible project name."""
        base_slug = slugify_name(raw_name) or self.config["app"]["default_project_prefix"]
        slug = base_slug
        index = 2
        while self.project_exists(slug):
            slug = f"{base_slug}-{index}"
            index += 1
        return slug

    def _require_project(self, project_slug: str) -> None:
        """Guard all project-scoped operations against missing or empty slugs."""
        if not project_slug:
            raise ValueError("Project slug must not be empty.")
        if not self.project_exists(project_slug):
            raise FileNotFoundError(f"Project '{project_slug}' does not exist.")
