"""Connection and configuration checks shown in the UI sidebar and by the scripts."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import List

import httpx

from app.config import Settings
from app.database.vectorstore import indexed_chunk_count
from app.errors import MCPUnavailableError
from app.mcp_tools.client import load_mcp_tools


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str
    hint: str = ""


def check_api_key(settings: Settings) -> CheckResult:
    if settings.has_api_key:
        endpoint = settings.openai_base_url or "api.openai.com"
        return CheckResult("LLM API key", True, f"{settings.llm_model} via {endpoint}")
    return CheckResult("LLM API key", False, "OPENAI_API_KEY is not set",
                       "Copy .env.example to .env, set OPENAI_API_KEY, restart the app.")


def check_vectorstore(settings: Settings) -> CheckResult:
    chunks = indexed_chunk_count(settings)
    if chunks:
        return CheckResult("Policy index", True, f"{chunks} chunks")
    return CheckResult("Policy index", False, "Not built",
                       "Run: python scripts/build_vectorstore.py (the MCP server reads it).")


async def check_mcp(settings: Settings, timeout: float = 8.0) -> CheckResult:
    try:
        tools = await asyncio.wait_for(load_mcp_tools(settings.mcp_server_url), timeout)
        return CheckResult("MCP tool server", True, f"{len(tools)} tools at {settings.mcp_server_url}")
    except (MCPUnavailableError, asyncio.TimeoutError) as exc:
        detail = str(exc) if isinstance(exc, MCPUnavailableError) else "Timed out"
        return CheckResult("MCP tool server", False, detail, MCPUnavailableError.hint)


async def check_critic(settings: Settings, timeout: float = 5.0) -> CheckResult:
    url = settings.critic_a2a_url.rstrip("/") + "/.well-known/agent-card.json"
    hint = "Start it: python -m app.a2a_critic.server (check CRITIC_A2A_URL in .env)."
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(url)
            response.raise_for_status()
            card = response.json()
    except Exception as exc:
        return CheckResult("Critic A2A service", False, f"Unreachable ({type(exc).__name__})", hint)
    skills = ", ".join(skill.get("id", "?") for skill in card.get("skills", []))
    return CheckResult("Critic A2A service", True, f"{card.get('name')} (skill: {skills})")


async def run_all_checks(settings: Settings) -> List[CheckResult]:
    """All checks; the two network checks run concurrently."""
    mcp_result, critic_result = await asyncio.gather(check_mcp(settings), check_critic(settings))
    return [check_api_key(settings), check_vectorstore(settings), mcp_result, critic_result]
