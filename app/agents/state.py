"""Graph state: the shared memory every node reads from and writes to.

Only the sanitized application is carried - the raw record never enters the state, so the
checkpointer cannot persist a name, SSN, phone, email or address. Nodes return a *delta*; the
`Annotated[..., operator.add]` fields are appended to by the graph instead of overwritten.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict

#: Fields whose updates are appended (reducer = operator.add).
APPEND_FIELDS = ("bias_flags", "reasoning_chain", "plan_history", "tool_trace")


class UnderwritingState(TypedDict, total=False):
    """The complete state of one loan application as it moves through the workflow."""

    # Application (sanitized only)
    case_id: str
    sanitized_data: Dict[str, Any]
    force_review: bool                     # route every decision to a human (demo / audit mode)

    # Specialist analyses
    credit_analysis: Optional[str]
    income_analysis: Optional[str]
    asset_analysis: Optional[str]
    collateral_analysis: Optional[str]

    # Supervisor planner
    supervisor_plan: Optional[str]          # plan text (steps, focus, fixed tail, rationale)
    plan_steps: List[str]                   # ordered specialist names the router follows
    plan_history: Annotated[List[str], operator.add]
    revision_count: int
    rework_target: Optional[str]
    rework_reason: Optional[str]
    next_agent: Optional[str]

    # Evaluation trace
    tool_trace: Annotated[List[Dict[str, Any]], operator.add]

    # Critic and decision
    critic_review: Optional[str]
    critic_verdict: Optional[str]
    decision_memo: Optional[str]
    decision_conditions: List[str]
    final_decision: Optional[str]           # APPROVED, CONDITIONAL_APPROVAL, DENIED
    risk_score: Optional[int]

    # Human review
    human_review_required: bool
    review_reasons: List[str]
    human_review_completed: bool
    human_notes: Optional[str]
    reviewer_id: Optional[str]
    ai_decision: Optional[str]              # AI recommendation, preserved for audit and evaluation
    human_decision: Optional[str]
    human_override: bool
    override_justification: Optional[str]

    # Compliance
    policy_violations: List[str]
    risk_flags: List[str]
    bias_flags: Annotated[List[str], operator.add]

    # Audit trail
    reasoning_chain: Annotated[List[str], operator.add]
    timestamp: str


def apply_delta(state: Dict[str, Any], delta: Dict[str, Any]) -> Dict[str, Any]:
    """Merge a node's delta into a plain dict the way the graph's reducers would.

    Used when calling a node directly (tests, single-agent demos) instead of through the graph.
    """
    merged = {**state, **delta}
    for key in APPEND_FIELDS:
        if key in delta:
            merged[key] = list(state.get(key, [])) + list(delta[key])
    return merged
