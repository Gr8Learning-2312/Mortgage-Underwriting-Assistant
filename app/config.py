"""Application settings, loaded from environment variables and the `.env` file.

Every tunable value (API keys, model names, URLs, ports, file paths, workflow limits) lives here,
so no other module hard-codes a key, path or model name. Environment variables take priority over
`.env`, which is how Docker Compose points the app at the other containers.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """All runtime configuration for the app, the MCP server and the Critic service."""

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM provider (OpenAI or any OpenAI-compatible endpoint) ---
    openai_api_key: str = Field(default="", validation_alias=AliasChoices("OPENAI_API_KEY", "API_KEY"))
    openai_base_url: str | None = Field(
        default=None, validation_alias=AliasChoices("OPENAI_BASE_URL", "OPENAI_API_BASE")
    )
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_timeout_seconds: float = 120.0
    embedding_model: str = "text-embedding-3-small"

    # --- Data and storage paths (relative paths are resolved from the repo root) ---
    policy_pdf_path: Path = Path("data/underwriting_policies.pdf")
    sample_cases_path: Path = Path("data/mortgage_test_cases.json")
    storage_dir: Path = Path("storage")
    chroma_collection: str = "underwriting_policies"
    retrieval_k: int = 6

    # --- MCP tool server ---
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8765
    mcp_server_url: str = "http://127.0.0.1:8765/mcp"

    # --- Critic A2A service ---
    critic_host: str = "127.0.0.1"
    critic_port: int = 9105
    critic_a2a_url: str = "http://127.0.0.1:9105"
    critic_public_url: str | None = None  # URL advertised on the Agent Card (set in Docker)
    a2a_timeout_seconds: float = 300.0

    # --- Workflow limits ---
    max_revisions: int = 3
    specialist_max_tool_rounds: int = 8
    recursion_limit: int = 60

    @field_validator("openai_base_url", "critic_public_url", mode="before")
    @classmethod
    def _blank_to_none(cls, value: str | None) -> str | None:
        """Treat an empty value in .env as 'not set'."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("policy_pdf_path", "sample_cases_path", "storage_dir", mode="after")
    @classmethod
    def _resolve_from_root(cls, value: Path) -> Path:
        """Resolve relative paths against the repo root so any working directory works."""
        return value if value.is_absolute() else (ROOT_DIR / value).resolve()

    @property
    def chroma_dir(self) -> Path:
        """Folder holding the persistent Chroma policy index."""
        return self.storage_dir / "chroma"

    @property
    def checkpoint_db_path(self) -> Path:
        """SQLite file holding LangGraph checkpoints and the case registry."""
        return self.storage_dir / "checkpoints.sqlite"

    @property
    def critic_card_url(self) -> str:
        """The URL the Critic advertises on its Agent Card."""
        return self.critic_public_url or f"http://{self.critic_host}:{self.critic_port}/"

    @property
    def has_api_key(self) -> bool:
        """True when an API key is configured (placeholder values do not count)."""
        key = self.openai_api_key.strip()
        return bool(key) and not key.startswith("your-")


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings (read once)."""
    return Settings()
