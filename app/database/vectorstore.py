"""Open the persistent policy index and retrieve policy text grouped by section."""

from __future__ import annotations

from typing import Dict

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.errors import VectorStoreMissingError


def chroma_client(settings: Settings) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=str(settings.chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def open_chroma(settings: Settings, embeddings: Embeddings) -> Chroma:
    """Return the LangChain Chroma wrapper over the persistent collection (created if absent)."""
    return Chroma(
        client=chroma_client(settings),
        collection_name=settings.chroma_collection,
        embedding_function=embeddings,
    )


def indexed_chunk_count(settings: Settings) -> int:
    """Number of chunks in the index (0 if it has not been built). Needs no API key."""
    if not settings.chroma_dir.exists():
        return 0
    try:
        return chroma_client(settings).get_collection(settings.chroma_collection).count()
    except Exception:  # collection missing or store unreadable
        return 0


def load_vectorstore(settings: Settings, embeddings: Embeddings) -> Chroma:
    """Open the built index, or raise a clear error if it has not been built yet."""
    if indexed_chunk_count(settings) == 0:
        raise VectorStoreMissingError(f"No policy index found in {settings.chroma_dir}.")
    return open_chroma(settings, embeddings)


def retrieve_relevant_policies(query: str, vectorstore: Chroma, k: int = 6) -> str:
    """Retrieve the most relevant policy text, grouped and labelled by policy section."""
    section_map: Dict[str, str] = {}
    for doc in vectorstore.similarity_search(query, k=k):
        text = doc.page_content.strip()
        section = doc.metadata.get("section", "OTHER")
        if section not in section_map:
            section_map[section] = text
        elif text not in section_map[section]:
            section_map[section] += "\n" + text
    return "\n\n".join(f"[Policy {section}]\n{text}" for section, text in section_map.items())
