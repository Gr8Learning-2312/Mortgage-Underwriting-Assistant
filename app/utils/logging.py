"""Logging setup shared by the app, the MCP server, the Critic service and the scripts.

Noisy HTTP / server libraries are lowered to WARNING so real problems stay visible. Warnings are
not suppressed wholesale.
"""

from __future__ import annotations

import logging
import os

_NOISY_LOGGERS = [
    "httpx", "httpx2", "httpcore", "uvicorn.access", "mcp", "mcp.server.lowlevel.server",
    "a2a", "chromadb", "openai", "langchain", "sse_starlette",
]


class _DropClosedSSEWriter(logging.Filter):
    """The MCP streamable-HTTP server logs a harmless error each time a short-lived client
    session closes ("standalone SSE writer ... ClosedResourceError"). Drop only that message."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "standalone SSE writer" not in record.getMessage()


def configure_logging(level: str | None = None) -> None:
    """Configure root logging once (level from LOG_LEVEL, default INFO)."""
    level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    logging.basicConfig(
        level=getattr(logging, level_name, logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    sse_filter = _DropClosedSSEWriter()
    for name in ("mcp.server.streamable_http", "mcp"):
        logging.getLogger(name).addFilter(sse_filter)
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # Chroma
