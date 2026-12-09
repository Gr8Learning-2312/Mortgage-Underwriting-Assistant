"""Graph node that calls the Critic over A2A.

This node is the A2A CLIENT; the Critic service is the SERVER. It sends the sanitized record and
the four analyses, and merges the verdict into the state. The Supervisor then reads
`rework_target` to decide between a rework and the Decision Agent.
"""

from __future__ import annotations

from typing import Any, Dict

from app.agents.deps import WorkflowDeps
from app.agents.models import SPECIALISTS
from app.agents.state import UnderwritingState


async def critic_a2a_node(state: UnderwritingState, deps: WorkflowDeps) -> Dict[str, Any]:
    """Send the analyses to the Critic service and return its verdict as a state delta."""
    case_id = state.get("case_id") or state["sanitized_data"].get("case_id") or "unknown"
    payload = {
        "case_id": case_id,
        "sanitized_data": state["sanitized_data"],
        "bias_flags": state.get("bias_flags", []),
        **{f"{name}_analysis": state.get(f"{name}_analysis") for name in SPECIALISTS},
    }
    result = await deps.critic(payload, case_id)

    verdict = result.get("verdict")
    target = result.get("rework_target") if verdict == "fail" else None
    return {
        "critic_review": result.get("review", ""),
        "critic_verdict": verdict,
        "risk_flags": result.get("risk_flags", []),
        "policy_violations": result.get("policy_violations", []),
        "rework_target": target,
        "rework_reason": result.get("rework_reason") if target else None,
        "bias_flags": result.get("bias_flags", []),
        "reasoning_chain": [f"Critic (A2A): verdict={verdict}, rework_target={target or 'none'}"],
    }
