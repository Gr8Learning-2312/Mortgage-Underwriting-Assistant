"""Assemble and compile the underwriting workflow.

    initialize -> supervisor -> (credit | income | asset | collateral)* -> supervisor
               -> critic (A2A) -> supervisor -> [rework a specialist | decision]
               -> decision -> human_review (CONDITIONAL_APPROVAL only) | END
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from langgraph.graph import END, StateGraph

from app.agents.critic_node import critic_a2a_node
from app.agents.decision import check_human_review_required, decision_agent_node
from app.agents.deps import WorkflowDeps
from app.agents.human_review import human_review_node
from app.agents.specialists import SPECIALIST_NODES
from app.agents.state import UnderwritingState
from app.agents.supervisor import route_from_supervisor, supervisor_node


def initialize_application(state: UnderwritingState) -> Dict[str, Any]:
    """Reset every workflow field and open the audit trail for a new application."""
    return {
        "supervisor_plan": None, "plan_steps": [], "plan_history": [], "revision_count": 0,
        "rework_target": None, "rework_reason": None, "next_agent": None, "tool_trace": [],
        "credit_analysis": None, "income_analysis": None, "asset_analysis": None,
        "collateral_analysis": None, "critic_review": None, "critic_verdict": None,
        "decision_memo": None, "decision_conditions": [], "final_decision": None,
        "risk_score": None, "human_decision": None, "ai_decision": None, "human_notes": None,
        "reviewer_id": None, "human_review_required": False, "human_review_completed": False,
        "human_override": False, "override_justification": None, "policy_violations": [],
        "risk_flags": [], "review_reasons": [],
        "reasoning_chain": [f"Application {state.get('case_id')} initialized "
                            "(PII sanitized before the graph was invoked)"],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def build_graph(deps: Optional[WorkflowDeps], checkpointer: Any = None):
    """Wire the nodes and edges and compile the graph.

    Args:
        deps: Model, MCP tools and Critic caller used by the nodes (may be None only to draw the graph)
        checkpointer: LangGraph checkpointer; required for human review to pause and resume
    """

    def bind(node):
        async def run(state: UnderwritingState) -> Dict[str, Any]:
            return await node(state, deps)
        run.__name__ = node.__name__
        return run

    workflow = StateGraph(UnderwritingState)
    workflow.add_node("initialize", initialize_application)
    workflow.add_node("supervisor", bind(supervisor_node))
    for name, node in SPECIALIST_NODES.items():
        workflow.add_node(name, bind(node))
    workflow.add_node("critic", bind(critic_a2a_node))
    workflow.add_node("decision", bind(decision_agent_node))
    workflow.add_node("human_review", human_review_node)

    workflow.set_entry_point("initialize")
    workflow.add_edge("initialize", "supervisor")
    for name in [*SPECIALIST_NODES, "critic"]:
        workflow.add_edge(name, "supervisor")   # critic -> supervisor is the rework loop
    workflow.add_conditional_edges(
        "supervisor", route_from_supervisor,
        {name: name for name in [*SPECIALIST_NODES, "critic", "decision"]},
    )
    workflow.add_conditional_edges(
        "decision", check_human_review_required, {"human_review": "human_review", "end": END}
    )
    workflow.add_edge("human_review", END)
    return workflow.compile(checkpointer=checkpointer)


def graph_mermaid() -> str:
    """Mermaid source of the compiled graph (no external renderer needed)."""
    return build_graph(None).get_graph().draw_mermaid()
