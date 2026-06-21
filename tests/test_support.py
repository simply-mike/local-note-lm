"""Dependency stubs for smoke tests."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path


def install_dependency_stubs() -> None:
    if "yaml" not in sys.modules:
        yaml_module = types.ModuleType("yaml")
        yaml_module.safe_load = lambda content: {}
        sys.modules["yaml"] = yaml_module

    if "slugify" not in sys.modules:
        slugify_module = types.ModuleType("slugify")

        def fake_slugify(value: str, lowercase: bool = True) -> str:
            text = value.strip().lower() if lowercase else value.strip()
            translit = {
                "й": "i",
                "ц": "ts",
                "у": "u",
                "к": "k",
                "е": "e",
                "н": "n",
                "г": "g",
                "ш": "sh",
                "щ": "shch",
                "з": "z",
                "х": "h",
                "ъ": "",
                "ф": "f",
                "ы": "y",
                "в": "v",
                "а": "a",
                "п": "p",
                "р": "r",
                "о": "o",
                "л": "l",
                "д": "d",
                "ж": "zh",
                "э": "e",
                "я": "ya",
                "ч": "ch",
                "с": "s",
                "м": "m",
                "и": "i",
                "т": "t",
                "ь": "",
                "б": "b",
                "ю": "yu",
            }
            rendered = "".join(translit.get(char, char) for char in text)
            slug = []
            previous_dash = False
            for char in rendered:
                if char.isalnum():
                    slug.append(char)
                    previous_dash = False
                elif not previous_dash:
                    slug.append("-")
                    previous_dash = True
            return "".join(slug).strip("-")

        slugify_module.slugify = fake_slugify
        sys.modules["slugify"] = slugify_module

    if "langchain.schema" not in sys.modules:
        langchain_module = types.ModuleType("langchain")
        schema_module = types.ModuleType("langchain.schema")
        splitter_module = types.ModuleType("langchain.text_splitter")

        class Document:
            def __init__(self, page_content: str, metadata: dict | None = None) -> None:
                self.page_content = page_content
                self.metadata = metadata or {}

        class RecursiveCharacterTextSplitter:
            def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
                self.chunk_size = chunk_size
                self.chunk_overlap = chunk_overlap

            def split_documents(self, documents: list[Document]) -> list[Document]:
                chunks: list[Document] = []
                for document in documents:
                    text = document.page_content
                    if not text:
                        continue
                    start = 0
                    step = max(1, self.chunk_size - self.chunk_overlap)
                    while start < len(text):
                        end = start + self.chunk_size
                        chunks.append(Document(text[start:end], metadata=dict(document.metadata)))
                        start += step
                return chunks or documents

        schema_module.Document = Document
        splitter_module.RecursiveCharacterTextSplitter = RecursiveCharacterTextSplitter
        langchain_module.schema = schema_module
        langchain_module.text_splitter = splitter_module
        sys.modules["langchain"] = langchain_module
        sys.modules["langchain.schema"] = schema_module
        sys.modules["langchain.text_splitter"] = splitter_module

    if "langchain_community.document_loaders" not in sys.modules:
        loaders_module = types.ModuleType("langchain_community.document_loaders")
        Document = sys.modules["langchain.schema"].Document

        class TextLoader:
            def __init__(self, path: str, encoding: str = "utf-8") -> None:
                self.path = path
                self.encoding = encoding

            def load(self) -> list[Document]:
                text = Path(self.path).read_text(encoding=self.encoding)
                return [Document(page_content=text, metadata={})]

        class Docx2txtLoader(TextLoader):
            pass

        class PyPDFLoader(TextLoader):
            pass

        loaders_module.TextLoader = TextLoader
        loaders_module.Docx2txtLoader = Docx2txtLoader
        loaders_module.PyPDFLoader = PyPDFLoader
        sys.modules["langchain_community.document_loaders"] = loaders_module

    if "langchain_core.messages" not in sys.modules:
        messages_module = types.ModuleType("langchain_core.messages")

        class _BaseMessage:
            def __init__(self, content: str) -> None:
                self.content = content

        class AIMessage(_BaseMessage):
            pass

        class HumanMessage(_BaseMessage):
            pass

        class SystemMessage(_BaseMessage):
            pass

        messages_module.AIMessage = AIMessage
        messages_module.HumanMessage = HumanMessage
        messages_module.SystemMessage = SystemMessage
        sys.modules["langchain_core.messages"] = messages_module

    if "langchain_ollama" not in sys.modules:
        ollama_module = types.ModuleType("langchain_ollama")

        class ChatOllama:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs

        ollama_module.ChatOllama = ChatOllama
        sys.modules["langchain_ollama"] = ollama_module

    if "langchain_openai" not in sys.modules:
        openai_module = types.ModuleType("langchain_openai")

        class ChatOpenAI:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs

        openai_module.ChatOpenAI = ChatOpenAI
        sys.modules["langchain_openai"] = openai_module

    if "langchain_chroma" not in sys.modules:
        chroma_module = types.ModuleType("langchain_chroma")

        class _Retriever:
            def invoke(self, query: str) -> list[object]:
                return []

        class Chroma:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs

            def add_documents(self, documents: list[object]) -> None:
                self.documents = documents

            def get(self, **kwargs) -> dict:
                return {"ids": [], "documents": [], "metadatas": []}

            def delete(self, ids: list[str]) -> None:
                return None

            def as_retriever(self, **kwargs) -> _Retriever:
                return _Retriever()

        chroma_module.Chroma = Chroma
        sys.modules["langchain_chroma"] = chroma_module

    if "chromadb.config" not in sys.modules:
        chromadb_module = types.ModuleType("chromadb")
        config_module = types.ModuleType("chromadb.config")

        class Settings:
            def __init__(self, **kwargs) -> None:
                for key, value in kwargs.items():
                    setattr(self, key, value)

        config_module.Settings = Settings
        chromadb_module.config = config_module
        sys.modules["chromadb"] = chromadb_module
        sys.modules["chromadb.config"] = config_module

    if "langchain_huggingface" not in sys.modules:
        huggingface_module = types.ModuleType("langchain_huggingface")

        class HuggingFaceEmbeddings:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs

        huggingface_module.HuggingFaceEmbeddings = HuggingFaceEmbeddings
        sys.modules["langchain_huggingface"] = huggingface_module
