"""Policy ingestion and retrieval, using the real PDF with deterministic fake embeddings."""

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.database.ingest import build_chunks, build_vectorstore, extract_policy_text, split_policies_by_section
from app.database.vectorstore import (
    indexed_chunk_count,
    load_vectorstore,
    open_chroma,
    retrieve_relevant_policies,
)
from app.errors import VectorStoreMissingError


@pytest.fixture
def embeddings():
    return DeterministicFakeEmbedding(size=64)


def test_pdf_splits_into_numbered_sections(test_settings):
    sections = split_policies_by_section(extract_policy_text(test_settings.policy_pdf_path))
    labels = [s["section"] for s in sections]
    assert any(label.startswith("1.1 ") for label in labels)
    assert any(label.startswith("3.3 ") for label in labels)
    assert len(labels) >= 10


def test_every_chunk_keeps_its_section(test_settings):
    texts, metadatas = build_chunks(extract_policy_text(test_settings.policy_pdf_path))
    assert len(texts) == len(metadatas) > 0
    assert all(m["section"] for m in metadatas)
    assert all(len(t) <= 1000 for t in texts)


def test_missing_index_raises_clear_error(test_settings, embeddings):
    assert indexed_chunk_count(test_settings) == 0
    with pytest.raises(VectorStoreMissingError) as err:
        load_vectorstore(test_settings, embeddings)
    assert "build_vectorstore.py" in err.value.user_message()


def test_build_is_idempotent_and_retrieval_is_grouped(test_settings, embeddings):
    first = build_vectorstore(test_settings, embeddings)
    second = build_vectorstore(test_settings, embeddings)
    assert first == second == indexed_chunk_count(test_settings)

    store = load_vectorstore(test_settings, embeddings)
    # Exact chunk text embeds to the same vector, so it must come back first.
    probe = store.get(ids=["policy-0003"], include=["documents", "metadatas"])
    text, section = probe["documents"][0], probe["metadatas"][0]["section"]
    result = retrieve_relevant_policies(text, store, k=4)
    assert result.startswith(f"[Policy {section}]")
    assert text.strip() in result


def test_rebuild_while_index_is_open(test_settings, embeddings):
    """The build script counts the index, then rebuilds it, in one process. On Windows the SQLite
    file stays open after the count, so a rebuild must not try to delete the folder."""
    first = build_vectorstore(test_settings, embeddings)
    assert indexed_chunk_count(test_settings) == first          # opens the store, as the script does
    assert build_vectorstore(test_settings, embeddings, rebuild=True) == first
    assert indexed_chunk_count(test_settings) == first


def test_open_chroma_creates_empty_collection(test_settings, embeddings):
    open_chroma(test_settings, embeddings)
    assert indexed_chunk_count(test_settings) == 0
