"""Human-in-the-loop review with LangGraph's native `interrupt()` / `Command(resume=...)`.

`interrupt(review_request)` pauses the graph and the checkpointer saves it. The reviewer's decision
resumes it from the same point. On resume this node runs again from its first line, so everything
before `interrupt()` is side-effect free (no LLM calls, no printing).
"""

from __future__ import annotations

from typing import Any, Dict

from langgraph.types import interrupt

from app.agents.state import UnderwritingState
from app.errors import ReviewValidationError

VALID_DECISIONS = {"APPROVED", "CONDITIONAL_APPROVAL", "DENIED"}
DECISION_ALIASES = {"CONDITIONAL": "CONDITIONAL_APPROVAL", "REJECTED": "DENIED"}


def normalize_decision(decision: str) -> str:
    """Map reviewer input to the decision vocabulary used in the state."""
    value = (decision or "").strip().upper().replace(" ", "_")
    value = DECISION_ALIASES.get(value, value)
    if value not in VALID_DECISIONS:
        raise ReviewValidationError(f"Decision must be one of {sorted(VALID_DECISIONS)}, got '{decision}'.")
    return value


def validate_review(ai_decision: str | None, decision: str, notes: str, justification: str) -> str:
    """Check a reviewer's submission; returns the normalised decision.

    Notes are always required. An override of the AI recommendation needs a justification,
    because the policy requires every exception to be documented.
    """
    normalized = normalize_decision(decision)
    if not (notes or "").strip():
        raise ReviewValidationError("Review notes are required.")
    if normalized != ai_decision and not (justification or "").strip():
        raise ReviewValidationError(
            f"Your decision ({normalized}) overrides the AI recommendation ({ai_decision}). "
            "An override justification is required."
        )
    return normalized


def build_review_request(state: UnderwritingState) -> Dict[str, Any]:
    """The payload shown to the reviewer while the graph is paused."""
    return {
        "action_required": "UNDERWRITER_REVIEW_NEEDED",
        "case_id": state.get("case_id"),
        "ai_decision": state.get("final_decision"),
        "risk_score": state.get("risk_score"),
        "bias_flags": state.get("bias_flags", []),
        "review_reasons": state.get("review_reasons") or ["Flagged for senior underwriter review"],
        "decision_memo": state.get("decision_memo") or "",
    }


def human_review_node(state: UnderwritingState) -> Dict[str, Any]:
    """Pause for a senior underwriter, then apply their decision."""
    human_response = interrupt(build_review_request(state))  # ⏸ pauses here until resumed

    ai_decision = state.get("ai_decision") or state.get("final_decision")
    justification = (human_response.get("override_justification") or "").strip()
    decision = validate_review(ai_decision, human_response.get("decision", ""),
                               human_response.get("notes", ""), justification)
    reviewer_id = human_response.get("reviewer_id") or "unknown_reviewer"
    is_override = decision != ai_decision

    audit_entry = f"Human Review: {reviewer_id} set final decision {decision} (AI recommended {ai_decision})"
    if is_override:
        audit_entry += f" | OVERRIDE justification: {justification}"

    return {
        "ai_decision": ai_decision,
        "human_decision": decision,
        "final_decision": decision,
        "human_notes": human_response.get("notes"),
        "reviewer_id": reviewer_id,
        "human_override": is_override,
        "override_justification": justification or None,
        "human_review_completed": True,
        "human_review_required": False,
        "reasoning_chain": [audit_entry],
    }
