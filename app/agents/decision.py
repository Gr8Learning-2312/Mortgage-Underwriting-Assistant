"""The Decision Agent: risk score, decision, conditions and an audit-ready credit memo.

Structured output makes the result checkable: after the call, the decision is re-checked against
the risk-score band (0-30 / 31-60 / 61-100) and corrected if the model drifted. Human review is
required only for a CONDITIONAL_APPROVAL (or when the run was started with `force_review`).
"""

from __future__ import annotations

from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.deps import WorkflowDeps
from app.agents.models import UnderwritingDecision
from app.agents.prompts import DECISION_SYSTEM_PROMPT, decision_user_prompt
from app.agents.state import UnderwritingState
from app.compliance.bias import detect_bias_signals
from app.tools.metrics import case_metrics


def decision_band(risk_score: int) -> str:
    """The decision the policy assigns to a risk score."""
    if risk_score <= 30:
        return "APPROVED"
    if risk_score <= 60:
        return "CONDITIONAL_APPROVAL"
    return "DENIED"


def format_memo(risk_score: int, decision: str, conditions: list[str], credit_memo: str) -> str:
    """The decision memo as stored in state and shown to the reviewer."""
    conditions_text = "\n".join(f"- {c}" for c in conditions) or "None"
    return (f"RISK_SCORE: {risk_score}\nDECISION: {decision}\n"
            f"CONDITIONS:\n{conditions_text}\n\nCREDIT_MEMO:\n{credit_memo}")


async def decision_agent_node(state: UnderwritingState, deps: WorkflowDeps) -> Dict[str, Any]:
    """Synthesise the analyses and the Critic review into the final AI decision."""
    app = state["sanitized_data"]
    prompt = decision_user_prompt(dict(state), case_metrics(app))
    structured = deps.llm.with_structured_output(UnderwritingDecision)
    result: UnderwritingDecision = await structured.ainvoke(
        [SystemMessage(content=DECISION_SYSTEM_PROMPT), HumanMessage(content=prompt)]
    )

    risk_score, decision = result.risk_score, result.decision
    reasoning = [f"Decision Agent: decision {decision} with risk score {risk_score}"]
    expected = decision_band(risk_score)
    if decision != expected:
        reasoning.append(f"Decision Agent: {decision} did not match the risk-score band; "
                         f"set to {expected} per policy")
        decision = expected

    review_reasons = []
    if decision == "CONDITIONAL_APPROVAL":
        review_reasons.append("Conditional approval - senior underwriter sign-off required "
                              "before issuing conditions")
    if state.get("force_review") and not review_reasons:
        review_reasons.append("Review requested for every decision when this case was submitted")

    return {
        "decision_memo": format_memo(risk_score, decision, result.conditions, result.credit_memo),
        "decision_conditions": list(result.conditions),
        "risk_score": risk_score,
        "final_decision": decision,
        "ai_decision": decision,
        "human_review_required": bool(review_reasons),
        "review_reasons": review_reasons,
        "bias_flags": detect_bias_signals(result.credit_memo),
        "reasoning_chain": reasoning,
    }


def check_human_review_required(state: UnderwritingState) -> str:
    """Conditional edge after the Decision Agent."""
    return "human_review" if state.get("human_review_required") else "end"
