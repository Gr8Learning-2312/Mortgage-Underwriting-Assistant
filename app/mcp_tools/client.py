"""MCP client used by the specialist agents.

Connects to `MCP_SERVER_URL` (local or remote - no code change needed), loads the tools as
LangChain tools, and converts MCP content-block results to plain text.
"""

from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.errors import MCPUnavailableError
from app.tools.calculators import EXPECTED_TOOL_NAMES

SERVER_KEY = "underwriting_tools"


def _root_cause(exc: BaseException) -> BaseException:
    """Unwrap exception groups raised by the async HTTP stack to the first real error."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


async def load_mcp_tools(server_url: str) -> List[BaseTool]:
    """Discover the tools on the MCP server and check that all 8 are present.

    Raises:
        MCPUnavailableError: the server cannot be reached or is missing tools
    """
    client = MultiServerMCPClient({SERVER_KEY: {"url": server_url, "transport": "streamable_http"}})
    try:
        tools = await client.get_tools()
    except BaseException as exc:  # connection errors arrive wrapped in ExceptionGroups
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        cause = _root_cause(exc)
        raise MCPUnavailableError(
            f"Cannot reach the MCP server at {server_url} ({type(cause).__name__})."
        ) from exc

    loaded = {tool.name for tool in tools}
    missing = EXPECTED_TOOL_NAMES - loaded
    if missing:
        raise MCPUnavailableError(f"The MCP server is missing tools: {sorted(missing)}.")
    return tools


def mcp_text(result: Any) -> str:
    """Convert an MCP tool result to plain text.

    langchain-mcp-adapters returns MCP content blocks, e.g. [{'type': 'text', 'text': '...'}].
    """
    if isinstance(result, str):
        return result
    if isinstance(result, tuple) and result:  # (content, artifact) form
        return mcp_text(result[0])
    if isinstance(result, list):
        return "\n".join(
            block.get("text", "") if isinstance(block, dict) else str(getattr(block, "text", block))
            for block in result
        )
    return str(result)


async def call_tool(tools_by_name: Dict[str, BaseTool], name: str, args: Dict[str, Any]) -> str:
    """Invoke one tool (an MCP client -> server round trip) and return its text output."""
    if name not in tools_by_name:
        return f"Tool error: unknown tool '{name}'. Available: {sorted(tools_by_name)}"
    try:
        return mcp_text(await tools_by_name[name].ainvoke(args))
    except Exception as exc:  # a bad argument must not end the run; the model sees the error
        return f"Tool error: {type(_root_cause(exc)).__name__}: {_root_cause(exc)}"
