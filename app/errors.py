"""Exceptions with user-facing messages.

Each error carries a short `hint` telling the user how to fix it, so the UI and the CLI scripts can
show a clear message instead of a stack trace.
"""

from __future__ import annotations


class UnderwritingError(Exception):
    """Base class for expected, explainable failures."""

    hint: str = ""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        if hint is not None:
            self.hint = hint

    def user_message(self) -> str:
        """Message plus fix hint, for display."""
        return f"{self} - {self.hint}" if self.hint else str(self)


class MissingAPIKeyError(UnderwritingError):
    hint = "Copy .env.example to .env and set OPENAI_API_KEY, then restart."


class VectorStoreMissingError(UnderwritingError):
    hint = "Build the policy index first: python scripts/build_vectorstore.py"


class MCPUnavailableError(UnderwritingError):
    hint = "Start the MCP server (python -m app.mcp_tools.server) and check MCP_SERVER_URL in .env."


class CriticUnavailableError(UnderwritingError):
    hint = "Start the Critic service (python -m app.a2a_critic.server) and check CRITIC_A2A_URL in .env."


class InvalidApplicationError(UnderwritingError):
    hint = "Use the same JSON layout as data/mortgage_test_cases.json."


class ReviewValidationError(UnderwritingError):
    hint = ""


class LLMError(UnderwritingError):
    hint = "Check the API key, OPENAI_BASE_URL and LLM_MODEL in .env, and that the provider is reachable."
