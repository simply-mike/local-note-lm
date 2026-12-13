import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import load_dotenv
from platformdirs import user_cache_path, user_data_path

from local_note_lm.utils.helpers import configure_local_model_cache, load_yaml_config
from local_note_lm.utils.logging import configure_logging, get_logger


def load_config(path: Path | None) -> dict:
    defaults = load_yaml_config(Path(__file__).with_name("defaults.yaml"))
    if path is None:
        return defaults

    def update_config(config: dict, overrides: dict) -> None:
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(config.get(key), dict):
                update_config(config[key], value)
            else:
                config[key] = value

    overrides = load_yaml_config(path)
    if not isinstance(overrides, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")
    update_config(defaults, overrides)
    return defaults


def launch(config: dict, data_dir: Path, cache_dir: Path) -> None:
    from local_note_lm.core.chat_manager import ChatManager
    from local_note_lm.core.document_processor import DocumentProcessor
    from local_note_lm.core.project_manager import ProjectManager
    from local_note_lm.core.rag_pipeline import RAGPipeline
    from local_note_lm.ui.components import build_app

    settings = config["app"]
    projects = ProjectManager(root_dir=data_dir, config=config)
    documents = DocumentProcessor(config=config, project_manager=projects)
    rag = RAGPipeline(config=config, project_manager=projects)
    chat = ChatManager(config=config, project_manager=projects, rag_pipeline=rag)

    get_logger(__name__).info("Projects directory: %s", projects.projects_root)
    with TemporaryDirectory(prefix="local-note-lm-sources-") as excerpts:
        excerpt_dir = Path(excerpts).resolve()
        app = build_app(config, projects, documents, rag, chat, excerpt_dir)
        app.launch(
            server_name=settings["host"],
            server_port=settings["port"],
            share=settings["share"],
            show_api=False,
            allowed_paths=[str(excerpt_dir)],
            blocked_paths=[str(data_dir), str(cache_dir), str(projects.projects_root.resolve())],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with your local documents.")
    parser.add_argument("--data-dir", type=Path, help="Directory for projects and settings.")
    parser.add_argument("--config", type=Path, help="YAML file overriding the bundled defaults.")
    parser.add_argument("--port", type=int, help="Local HTTP port.")
    args = parser.parse_args()

    default_data_dir = user_data_path("local-note-lm", appauthor=False)
    data_dir = (args.data_dir or default_data_dir).expanduser().resolve()
    path = args.config.expanduser().resolve() if args.config else data_dir / "config.yaml"
    load_dotenv(data_dir / ".env")
    try:
        config = load_config(path if args.config or path.exists() else None)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.port is not None:
        if not 1 <= args.port <= 65535:
            parser.error("--port must be between 1 and 65535.")
        config["app"]["port"] = args.port

    cache_dir = user_cache_path("local-note-lm", appauthor=False)
    if cache_override := config["app"].get("cache_root"):
        cache_dir = data_dir / Path(cache_override).expanduser()
    cache_dir = cache_dir.resolve()
    configure_local_model_cache(cache_dir)
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    configure_logging(config["app"]["log_level"])
    launch(config, data_dir, cache_dir)
