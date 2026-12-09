"""The four specialist agents: Credit, Income, Asset and Collateral.

Each specialist is bound to the FULL set of MCP tools and decides which to call (`bind_tools`), so
tool selection is the model's choice and is something DeepEval can grade. Every call is a round
trip to the MCP server and is recorded in `tool_trace`.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from app.agents.deps import WorkflowDeps
from app.agents.prompts import SPECIALIST_PROMPTS, rework_note
from app.agents.state import UnderwritingState
from app.compliance.bias import detect_bias_signals
from app.mcp_tools.client import call_tool
from app.tools.metrics import case_metrics

logger = logging.getLogger(__name__)


async def run_specialist(state: UnderwritingState, name: str, deps: WorkflowDeps) -> Dict[str, Any]:
    """Tool-calling loop shared by all four specialists. Returns a state delta.

    The model keeps calling tools until it answers in plain text, capped at
    `specialist_max_tool_rounds` rounds to prevent runaway loops.
    """
    app = state["sanitized_data"]
    system_prompt, build_user_prompt = SPECIALIST_PROMPTS[name]
    user_prompt = build_user_prompt(app, case_metrics(app))
    if state.get("rework_reason") and state.get("next_agent") == name:
        user_prompt += rework_note(state.get("rework_reason"))

    bound_llm = deps.llm.bind_tools(deps.tools)
    tools_by_name = deps.tools_by_name
    messages: List[Any] = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    trace: List[Dict[str, Any]] = []
    analysis = ""

    for _ in range(deps.settings.specialist_max_tool_rounds):
        ai_msg = await bound_llm.ainvoke(messages)
        messages.append(ai_msg)
        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            analysis = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
            break
        for call in tool_calls:
            result = await call_tool(tools_by_name, call["name"], call["args"])
            trace.append({"agent": name, "tool": call["name"], "args": call["args"], "result": result})
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

    if not analysis:
        analysis = f"[{name} analyst: no analysis produced - tool-call limit reached]"

    tools_used = list(dict.fromkeys(entry["tool"] for entry in trace))
    tools_label = ", ".join(tools_used) if tools_used else "none"
    logger.info("%s analyst complete - tools: %s", name.capitalize(), tools_label)

    return {
        f"{name}_analysis": analysis,
        "tool_trace": trace,
        "bias_flags": detect_bias_signals(analysis),
        "reasoning_chain": [f"{name.capitalize()} Analyst: analysis complete (tools used: {tools_label})"],
    }


async def credit_analyst_node(state: UnderwritingState, deps: WorkflowDeps) -> Dict[str, Any]:
    """Credit Analyst: credit score, payment history, derogatory items, credit depth."""
    return await run_specialist(state, "credit", deps)


async def income_analyst_node(state: UnderwritingState, deps: WorkflowDeps) -> Dict[str, Any]:
    """Income Analyst: employment stability, income verification, DTI and housing ratio."""
    return await run_specialist(state, "income", deps)


async def asset_analyst_node(state: UnderwritingState, deps: WorkflowDeps) -> Dict[str, Any]:
    """Asset Analyst: funds to close, post-closing reserves, large deposits."""
    return await run_specialist(state, "asset", deps)


async def collateral_analyst_node(state: UnderwritingState, deps: WorkflowDeps) -> Dict[str, Any]:
    """Collateral Analyst: appraisal, LTV, property condition and type."""
    return await run_specialist(state, "collateral", deps)


SPECIALIST_NODES = {
    "credit": credit_analyst_node,
    "income": income_analyst_node,
    "asset": asset_analyst_node,
    "collateral": collateral_analyst_node,
}
