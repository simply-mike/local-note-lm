"""Smoke tests for project persistence and path-safety checks."""

from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

from test_support import install_dependency_stubs

install_dependency_stubs()

from src.core.project_manager import ProjectManager


def build_config() -> dict:
    """Return a minimal config fixture for project manager tests."""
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
    }


def build_manager(tmp_path: Path) -> ProjectManager:
    """Create a project manager rooted in a temporary directory."""
    return ProjectManager(root_dir=tmp_path, config=build_config())


class ProjectManagerSmokeTests(unittest.TestCase):
    """unittest-based smoke coverage for project manager flows."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root_path = Path(self.temp_dir.name)
        self.manager = build_manager(self.root_path)

    def test_create_project_assigns_unique_slug(self) -> None:
        first = self.manager.create_project("Мой проект")
        second = self.manager.create_project("Мой проект")

        self.assertEqual(first["slug"], "moi-proekt")
        self.assertEqual(second["slug"], "moi-proekt-2")

    def test_create_project_rejects_empty_name(self) -> None:
        with self.assertRaisesRegex(ValueError, "Project name must not be empty"):
            self.manager.create_project("   ")

    def test_delete_project_document_rejects_path_traversal(self) -> None:
        self.manager.create_project("Smoke Project")

        with self.assertRaisesRegex(ValueError, "Invalid document filename"):
            self.manager.delete_project_document("smoke-project", "../secrets.txt")


if __name__ == "__main__":
    unittest.main()
