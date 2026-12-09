"""Dependencies the graph nodes need, passed in explicitly.

Bundling the chat model, the MCP tools and the Critic caller in one object keeps the nodes free of
global state, and lets tests swap in fakes without patching.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List

from langchain_core.tools import BaseTool

from app.config import Settings

#: Sends a payload to the Critic and returns its verdict dict.
CriticCaller = Callable[[Dict[str, Any], str], Awaitable[Dict[str, Any]]]


@dataclass
class WorkflowDeps:
    """Everything a run needs from the outside world."""

    llm: Any                      # chat model: bind_tools / with_structured_output / ainvoke
    tools: List[BaseTool]         # MCP tools (LangChain wrappers over the MCP server)
    critic: CriticCaller          # A2A call to the Critic service
    settings: Settings

    @property
    def tools_by_name(self) -> Dict[str, BaseTool]:
        return {tool.name: tool for tool in self.tools}
