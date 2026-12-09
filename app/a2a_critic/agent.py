"""The Critic's reasoning: peer-review four specialist analyses and return a structured verdict.

This runs inside the Critic A2A service. It judges the analyses against the same authoritative
figures the specialists used (`case_metrics`, a local calculation); it does not call MCP.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.models import SPECIALISTS, CriticReview
from app.agents.prompts import CRITIC_SYSTEM_PROMPT, critic_user_prompt
from app.compliance.bias import detect_bias_signals
from app.tools.metrics import case_metrics

logger = logging.getLogger(__name__)


def coerce_verdict(result: CriticReview) -> CriticReview:
    """Make the verdict internally consistent instead of failing the run.

    A `fail` without a valid specialist cannot drive a rework, so it is treated as `pass` (the
    concerns stay in the review and risk flags). A `pass` never carries a rework target.
    """
    if result.verdict == "pass":
        return result.model_copy(update={"rework_target": None, "rework_reason": None})
    if result.rework_target not in SPECIALISTS:
        logger.warning("Critic returned fail without a valid rework_target; treating as pass")
        return result.model_copy(update={"verdict": "pass", "rework_target": None})
    return result


async def review_analyses(payload: Dict[str, Any], llm: Any) -> Dict[str, Any]:
    """Review the four analyses in `payload` and return the Critic's result as a JSON-ready dict.

    Args:
        payload: {"case_id", "sanitized_data", "<specialist>_analysis" x4, "bias_flags"}
        llm: A chat model supporting `with_structured_output`
    """
    app_data = payload.get("sanitized_data") or {}
    case_id = payload.get("case_id") or app_data.get("case_id") or "unknown"
    analyses = {name: payload.get(f"{name}_analysis") for name in SPECIALISTS}
    prompt = critic_user_prompt(case_id, case_metrics(app_data), analyses,
                                payload.get("bias_flags") or [])

    structured = llm.with_structured_output(CriticReview)
    raw: CriticReview = await structured.ainvoke(
        [SystemMessage(content=CRITIC_SYSTEM_PROMPT), HumanMessage(content=prompt)]
    )
    result = coerce_verdict(raw)
    return {
        "review": result.review,
        "risk_flags": result.risk_flags,
        "policy_violations": result.policy_violations,
        "verdict": result.verdict,
        "rework_target": result.rework_target,
        "rework_reason": result.rework_reason,
        # The Critic's own text is screened for Fair Lending language too
        "bias_flags": detect_bias_signals(result.review),
    }
