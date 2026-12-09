"""Build the policy vector store: load the PDF, split on numbered sections, embed, persist.

Policy sections are numbered ("1.2 Bankruptcy Discharge Requirements", "3.3 Large Deposit
Requirements", ...). Splitting on those headings first means every chunk is a whole rule with its
section number attached as metadata, so retrieved text can be cited as "policy 3.3".
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Tuple

from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import Settings
from app.database.vectorstore import chroma_client, open_chroma

logger = logging.getLogger(__name__)

SECTION_SPLIT_PATTERN = r"(?m)^(?=\s*\d\.\d\s+[A-Z])"
SECTION_HEADING_PATTERN = r"^\s*(\d\.\d)\s+(.+)"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100


def extract_policy_text(pdf_path: Path) -> str:
    """Return the text of every page of the policy PDF, joined with newlines."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Policy PDF not found: {pdf_path}")
    reader = PdfReader(str(pdf_path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def split_policies_by_section(raw_text: str) -> List[Dict[str, str]]:
    """Split the policy text into numbered sections, each with its heading as a label."""
    sections = []
    for block in re.split(SECTION_SPLIT_PATTERN, raw_text):
        block = block.strip()
        if not block:
            continue
        heading = re.match(SECTION_HEADING_PATTERN, block)
        label = f"{heading.group(1)} {heading.group(2).strip()}" if heading else "PREAMBLE"
        sections.append({"section": label, "text": block})
    return sections


def build_chunks(raw_text: str) -> Tuple[List[str], List[Dict[str, str]]]:
    """Section-aware chunks; only oversized sections are split further (each keeps its label)."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    texts: List[str] = []
    metadatas: List[Dict[str, str]] = []
    for section in split_policies_by_section(raw_text):
        for piece in splitter.split_text(section["text"]):
            texts.append(piece)
            metadatas.append({"section": section["section"]})
    return texts, metadatas


def build_vectorstore(settings: Settings, embeddings: Embeddings, rebuild: bool = False) -> int:
    """Embed the policy manual into the persistent Chroma store.

    Args:
        settings: Paths and collection name
        embeddings: Embedding model
        rebuild: Delete any existing index first

    Returns:
        Number of chunks indexed
    """
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    texts, metadatas = build_chunks(extract_policy_text(settings.policy_pdf_path))
    if rebuild:
        # Drop the collection through Chroma rather than deleting files: on Windows the SQLite file
        # stays open in this process once any client has touched it, so the folder can't be removed.
        try:
            chroma_client(settings).delete_collection(settings.chroma_collection)
        except Exception:  # collection does not exist yet
            pass
    store = open_chroma(settings, embeddings)
    existing = store.get(include=[])["ids"]
    if existing:
        store.delete(ids=existing)  # idempotent: re-running never duplicates chunks
    ids = [f"policy-{i:04d}" for i in range(len(texts))]
    store.add_texts(texts=texts, metadatas=metadatas, ids=ids)
    sections = len({m["section"] for m in metadatas})
    logger.info("Indexed %d chunks across %d policy sections", len(texts), sections)
    return len(texts)
