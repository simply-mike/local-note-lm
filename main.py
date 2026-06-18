"""Application entrypoint for the Mini Notebook LM Gradio app."""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

from src.core.chat_manager import ChatManager
from src.core.document_processor import DocumentProcessor
from src.core.project_manager import ProjectManager
from src.core.rag_pipeline import RAGPipeline
from src.ui.components import build_app
from src.utils.helpers import configure_local_model_cache, load_yaml_config
from src.utils.logging import configure_logging, get_logger


def main() -> None:
    root_dir = Path(__file__).resolve().parent
    load_dotenv(root_dir / ".env")

    config = load_yaml_config(root_dir / "config.yaml")
    configure_local_model_cache(root_dir=root_dir, cache_root=config["app"]["cache_root"])
    configure_logging(config["app"]["log_level"])
    logger = get_logger(__name__)

    project_manager = ProjectManager(root_dir=root_dir, config=config)
    document_processor = DocumentProcessor(config=config, project_manager=project_manager)
    rag_pipeline = RAGPipeline(config=config, project_manager=project_manager)
    chat_manager = ChatManager(
        config=config,
        project_manager=project_manager,
        rag_pipeline=rag_pipeline,
    )

    app = build_app(
        config=config,
        project_manager=project_manager,
        document_processor=document_processor,
        rag_pipeline=rag_pipeline,
        chat_manager=chat_manager,
    )

    logger.info("Launching Gradio app on %s:%s", config["app"]["host"], config["app"]["port"])
    app.launch(
        server_name=config["app"]["host"],
        server_port=config["app"]["port"],
        share=config["app"]["share"],
        show_api=False,
    )


if __name__ == "__main__":
    main()
