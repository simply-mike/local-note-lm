"""Smoke tests for document ingestion edge cases."""

from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

from test_support import install_dependency_stubs

install_dependency_stubs()

from src.core.document_processor import DocumentProcessor
from src.core.project_manager import ProjectManager
from src.core.rag_pipeline import RAGPipeline


def build_config() -> dict:
    return {
        "app": {
            "projects_root": "projects",
            "default_project_prefix": "project",
        },
        "embeddings": {
            "model_name": "test-model",
            "model_kwargs": {},
            "encode_kwargs": {},
        },
        "storage": {
            "chat_history_filename": "chat_history.json",
            "metadata_filename": "metadata.json",
            "documents_dirname": "documents",
            "chroma_dirname": "chroma_db",
            "chroma_anonymized_telemetry": False,
        },
        "documents": {
            "supported_extensions": [".pdf", ".txt", ".docx", ".md"],
            "chunk_size": 50,
            "chunk_overlap": 0,
            "summary_k": 3,
        },
    }


def build_manager_and_processor(tmp_path: Path) -> tuple[ProjectManager, DocumentProcessor]:
    config = build_config()
    manager = ProjectManager(root_dir=tmp_path, config=config)
    manager.create_project("Smoke Project")
    processor = DocumentProcessor(config=config, project_manager=manager)
    return manager, processor


class DocumentProcessorSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root_path = Path(self.temp_dir.name)
        self.manager, self.processor = build_manager_and_processor(self.root_path)

    def test_ingest_txt_file_creates_chunks_and_updates_document_count(self) -> None:
        source_file = self.root_path / "notes.txt"
        source_file.write_text("alpha beta gamma " * 20, encoding="utf-8")

        chunks, imported_files = self.processor.ingest_files("smoke-project", [str(source_file)])

        self.assertEqual(imported_files, ["notes.txt"])
        self.assertTrue(chunks)
        self.assertEqual(self.manager.load_project_metadata("smoke-project")["document_count"], 1)

    def test_ingest_same_filename_renames_second_copy(self) -> None:
        source_file = self.root_path / "notes.txt"
        source_file.write_text("first", encoding="utf-8")

        _, first_import = self.processor.ingest_files("smoke-project", [str(source_file)])
        _, second_import = self.processor.ingest_files("smoke-project", [str(source_file)])

        self.assertEqual(first_import, ["notes.txt"])
        self.assertEqual(second_import, ["notes_2.txt"])
        self.assertEqual(self.manager.list_project_documents("smoke-project"), ["notes.txt", "notes_2.txt"])

    def test_ingest_missing_file_raises_clear_error(self) -> None:
        missing_path = self.root_path / "missing.txt"

        with self.assertRaisesRegex(FileNotFoundError, "Uploaded file not found"):
            self.processor.ingest_files("smoke-project", [str(missing_path)])

    def test_rag_pipeline_disables_chroma_telemetry(self) -> None:
        rag_pipeline = RAGPipeline(config=build_config(), project_manager=self.manager)

        vector_store = rag_pipeline.get_vector_store("smoke-project")
        client_settings = vector_store.kwargs["client_settings"]

        self.assertFalse(client_settings.anonymized_telemetry)
        self.assertEqual(
            client_settings.chroma_product_telemetry_impl,
            "src.utils.chroma_telemetry.NoOpProductTelemetryClient",
        )


if __name__ == "__main__":
    unittest.main()
