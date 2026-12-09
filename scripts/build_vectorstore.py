"""Build the persistent policy index (Chroma) from data/underwriting_policies.pdf.

Usage:
    python scripts/build_vectorstore.py                 # build, replacing any existing index
    python scripts/build_vectorstore.py --skip-if-exists  # do nothing if an index is present
"""

from __future__ import annotations

import argparse
import sys

from app.config import get_settings
from app.database.ingest import build_vectorstore
from app.database.vectorstore import indexed_chunk_count
from app.errors import UnderwritingError
from app.llm import get_embeddings
from app.utils.logging import configure_logging


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-if-exists", action="store_true", help="Keep an existing index")
    args = parser.parse_args()
    settings = get_settings()

    existing = indexed_chunk_count(settings)
    if args.skip_if_exists and existing:
        print(f"Policy index already present ({existing} chunks) in {settings.chroma_dir} - skipping.")
        return 0
    try:
        count = build_vectorstore(settings, get_embeddings(settings), rebuild=True)
    except UnderwritingError as exc:
        print(f"ERROR: {exc.user_message()}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR building the index: {type(exc).__name__}: {exc}\n"
              "Check OPENAI_API_KEY / OPENAI_BASE_URL / EMBEDDING_MODEL in .env.", file=sys.stderr)
        return 1
    print(f"Policy index built: {count} chunks from {settings.policy_pdf_path.name} -> {settings.chroma_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
