"""MCP tool server: the 7 underwriting calculators plus RAG policy retrieval.

Runs as its own process over the Streamable HTTP transport:

    python -m app.mcp_tools.server                 # http://127.0.0.1:8765/mcp
    python -m app.mcp_tools.server --host 0.0.0.0  # inside Docker

The vector store lives behind this server: clients only send query text.
"""

from __future__ import annotations

import argparse
import logging
import sys
from functools import lru_cache

from mcp.server.fastmcp import FastMCP

from app.config import Settings, get_settings
from app.database.vectorstore import indexed_chunk_count, load_vectorstore, retrieve_relevant_policies
from app.errors import UnderwritingError
from app.llm import get_embeddings
from app.tools.calculators import CALCULATOR_TOOLS
from app.utils.logging import configure_logging

logger = logging.getLogger(__name__)

SERVER_NAME = "mortgage-underwriting-tools"


@lru_cache
def _vectorstore():
    settings = get_settings()
    return load_vectorstore(settings, get_embeddings(settings))


def retrieve_policies(query: str) -> str:
    """Retrieve the underwriting policy sections most relevant to a query.

    Args:
        query: Natural-language description of the policy topic

    Returns:
        Relevant policy text from the underwriting policy manual, grouped by section
    """
    return retrieve_relevant_policies(query, _vectorstore(), k=get_settings().retrieval_k)


def create_server(host: str = "127.0.0.1", port: int = 8765) -> FastMCP:
    """Build the MCP server with all 8 tools registered (does not start it)."""
    server = FastMCP(SERVER_NAME, host=host, port=port, log_level="WARNING")
    # FastMCP reads each function's type hints and docstring to build the tool schema.
    for fn in CALCULATOR_TOOLS:
        server.tool()(fn)
    server.tool()(retrieve_policies)
    return server


def _check_ready(settings: Settings) -> None:
    """Fail fast with a clear message instead of failing on the first tool call."""
    if not settings.has_api_key:
        raise SystemExit("MCP server: OPENAI_API_KEY is not set (needed to embed policy queries). "
                         "Copy .env.example to .env and set it.")
    chunks = indexed_chunk_count(settings)
    if chunks == 0:
        raise SystemExit("MCP server: no policy index found. Run: python scripts/build_vectorstore.py")
    logger.info("Policy index ready: %d chunks", chunks)


def main(argv: list[str] | None = None) -> None:
    """Start the MCP server (Streamable HTTP)."""
    configure_logging()
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Mortgage underwriting MCP tool server")
    parser.add_argument("--host", default=settings.mcp_host)
    parser.add_argument("--port", type=int, default=settings.mcp_port)
    args = parser.parse_args(argv)

    _check_ready(settings)
    try:
        _vectorstore()  # open the index once at startup
    except UnderwritingError as exc:
        raise SystemExit(f"MCP server: {exc.user_message()}")

    server = create_server(args.host, args.port)
    logger.info("MCP server '%s' listening on http://%s:%d/mcp", SERVER_NAME, args.host, args.port)
    try:
        server.run(transport="streamable-http")
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
