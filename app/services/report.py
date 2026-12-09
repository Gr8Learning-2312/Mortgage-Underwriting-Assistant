"""The final decision report: structured fields, an LLM executive summary, and a Markdown export."""

from __future__ import annotations

from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.prompts import SUMMARY_SYSTEM_PROMPT, summary_user_prompt
from app.tools.metrics import case_metrics, describe_reserves, rate_credit, rate_dti, rate_ltv

OUTCOME_BANNERS = {
    "APPROVED": "Approved - proceeds to closing under standard terms",
    "DENIED": "Denied - adverse-action notice to be issued",
    "CONDITIONAL_APPROVAL": "Conditionally approved - subject to the listed conditions",
}


def build_report(values: Dict[str, Any]) -> Dict[str, Any]:
    """Collect the report fields from a run's state."""
    app = values.get("sanitized_data") or {}
    metrics = case_metrics(app)
    ai_decision = values.get("ai_decision") or values.get("final_decision") or "PENDING"
    final = values.get("final_decision") or "PENDING"
    reviewed = bool(values.get("human_review_completed"))
    return {
        "case_id": values.get("case_id"),
        "credit_score": app.get("credit_score"),
        "credit_label": rate_credit(app.get("credit_score") or 0),
        "loan_amount": metrics["loan_amount"],
        "qualifying_income": metrics["qualifying_income"],
        "piti": metrics["piti"],
        "dti": metrics["back_end_dti"],
        "dti_label": rate_dti(metrics["back_end_dti"]),
        "front_end": metrics["front_end_ratio"],
        "ltv": metrics["ltv"],
        "ltv_label": rate_ltv(metrics["ltv"]),
        "reserves": describe_reserves(metrics),
        "dti_exception": metrics["dti_exception"],
        "risk_score": values.get("risk_score"),
        "ai_decision": ai_decision,
        "final_decision": final,
        "outcome": OUTCOME_BANNERS.get(final, final),
        "conditions": values.get("decision_conditions") or [],
        "reviewed": reviewed,
        "reviewer_id": values.get("reviewer_id"),
        "human_decision": values.get("human_decision") or ("NOT REVIEWED" if not reviewed else None),
        "human_notes": values.get("human_notes") or "No human review was required.",
        "human_override": bool(values.get("human_override")),
        "override_justification": values.get("override_justification"),
        "bias_flags": values.get("bias_flags") or [],
        "policy_violations": values.get("policy_violations") or [],
        "risk_flags": values.get("risk_flags") or [],
    }


async def executive_summary(report: Dict[str, Any], llm: Any) -> str:
    """A 3-5 sentence executive summary written by the LLM."""
    prompt = summary_user_prompt(
        report["case_id"], report["loan_amount"], report["credit_score"], report["dti"], report["ltv"],
        report["risk_score"], report["ai_decision"], report["human_decision"] or "NOT REVIEWED",
        report["final_decision"], report["human_notes"],
    )
    response = await llm.ainvoke([SystemMessage(content=SUMMARY_SYSTEM_PROMPT), HumanMessage(content=prompt)])
    return str(response.content).strip()


def report_markdown(values: Dict[str, Any], summary: str | None = None) -> str:
    """The full decision report as Markdown (for download)."""
    r = build_report(values)
    lines = [
        f"# Decision report - {r['case_id']}",
        "",
        f"**Final outcome:** {r['final_decision']} - {r['outcome']}",
        f"**AI recommendation:** {r['ai_decision']} (risk score {r['risk_score']}/100)",
        f"**Senior underwriter:** {r['human_decision']}"
        + (f" by {r['reviewer_id']}" if r["reviewer_id"] else ""),
        "",
        "## Key figures",
        f"- Credit score: {r['credit_score']} ({r['credit_label']})",
        f"- Back-end DTI: {r['dti']:.1f}% ({r['dti_label']}); front-end {r['front_end']:.1f}%",
        f"- LTV: {r['ltv']:.1f}% ({r['ltv_label']})",
        f"- Post-closing reserves: {r['reserves']}",
        f"- DTI exception test: {r['dti_exception']}",
    ]
    if summary:
        lines += ["", "## Executive summary", summary]
    if r["conditions"]:
        lines += ["", "## Conditions"] + [f"- {c}" for c in r["conditions"]]
    lines += ["", "## Human review", r["human_notes"]]
    if r["human_override"]:
        lines.append(f"\n**Override justification:** {r['override_justification']}")
    lines += ["", "## Decision memo", "```", values.get("decision_memo") or "", "```"]
    for name in ("credit", "income", "asset", "collateral"):
        lines += ["", f"## {name.capitalize()} analysis", values.get(f"{name}_analysis") or "N/A"]
    lines += ["", "## Critic review", values.get("critic_review") or "N/A"]
    lines += ["", "## Compliance",
              f"- Bias flags: {len(r['bias_flags'])}"] + [f"  - {f}" for f in r["bias_flags"]]
    lines += [f"- Policy violations: {len(r['policy_violations'])}"] + [f"  - {v}" for v in r["policy_violations"]]
    lines += ["", "## Audit trail"] + [f"{i}. {s}" for i, s in enumerate(values.get("reasoning_chain") or [], 1)]
    return "\n".join(lines) + "\n"
