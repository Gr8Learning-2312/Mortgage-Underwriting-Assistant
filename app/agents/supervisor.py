"""The Supervisor: an LLM planner plus a router that follows the plan.

Pass 1: the LLM writes a structured plan (ordered specialists, a focus line each, a rationale).
The router then runs the specialists in THAT order, sends the four analyses to the Critic, drives
the rework loop (at most `max_revisions` reworks) and releases the file to the Decision Agent.
Every routing decision is appended to `plan_history` so Plan Adherence can be evaluated.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.deps import WorkflowDeps
from app.agents.models import SPECIALISTS, SupervisorPlan
from app.agents.prompts import SUPERVISOR_PLANNER_PROMPT, format_plan, supervisor_user_prompt
from app.agents.state import UnderwritingState
from app.tools.metrics import case_metrics

logger = logging.getLogger(__name__)


def normalize_plan_steps(steps: List[str]) -> List[str]:
    """Keep valid specialists once each, in the model's order, then append any it left out."""
    ordered: List[str] = []
    for step in steps:
        name = str(step).strip().lower()
        if name in SPECIALISTS and name not in ordered:
            ordered.append(name)
    return ordered + [name for name in SPECIALISTS if name not in ordered]


async def build_plan(state: UnderwritingState, deps: WorkflowDeps) -> Dict[str, Any]:
    """Ask the LLM for a plan; returns the plan fields of the state delta."""
    app = state["sanitized_data"]
    planner = deps.llm.with_structured_output(SupervisorPlan)
    plan: SupervisorPlan = await planner.ainvoke([
        SystemMessage(content=SUPERVISOR_PLANNER_PROMPT),
        HumanMessage(content=supervisor_user_prompt(app, case_metrics(app))),
    ])
    steps = normalize_plan_steps(list(plan.steps))
    # Keep each focus line paired with its step even if the order was repaired.
    focus_by_step = {str(s).lower(): f for s, f in zip(plan.steps, plan.focus)}
    focus = [focus_by_step.get(step, "") for step in steps]
    plan_text = format_plan(steps, focus, plan.rationale, deps.settings.max_revisions)
    logger.info("Supervisor plan: %s", " -> ".join(steps))
    return {
        "supervisor_plan": plan_text,
        "plan_steps": steps,
        "plan_history": [f"PLAN (pass 1): {' -> '.join(steps)} -> critic -> decision"],
    }


async def supervisor_node(state: UnderwritingState, deps: WorkflowDeps) -> Dict[str, Any]:
    """Plan on the first pass; afterwards route by the plan, the Critic verdict and the rework cap."""
    delta: Dict[str, Any] = {}
    history: List[str] = []
    if not state.get("supervisor_plan"):
        plan_delta = await build_plan(state, deps)
        history.extend(plan_delta.pop("plan_history"))
        delta.update(plan_delta)

    steps = delta.get("plan_steps") or state.get("plan_steps") or list(SPECIALISTS)
    revision = state.get("revision_count", 0)
    rework_target = state.get("rework_target")
    max_revisions = deps.settings.max_revisions

    def route(target: str, note: str) -> Dict[str, Any]:
        delta["next_agent"] = target
        delta["plan_history"] = history + [note]
        return delta

    # Rework: the Critic flagged one analysis and there is budget left.
    if rework_target and revision < max_revisions:
        delta.update({
            "revision_count": revision + 1,
            "rework_target": None,
            f"{rework_target}_analysis": None,   # cleared so the specialist re-runs
            "critic_review": None,               # force a fresh Critic pass afterwards
        })
        reason = state.get("rework_reason") or "see critic review"
        return route(rework_target,
                     f"REWORK #{revision + 1}/{max_revisions}: redo {rework_target} ({reason[:120]})")

    # Next specialist in plan order that has not run yet.
    for name in steps:
        if state.get(f"{name}_analysis") is None:
            delta["rework_reason"] = state.get("rework_reason") if state.get("next_agent") == name else None
            return route(name, f"ROUTE -> {name} (plan step {steps.index(name) + 1})")

    # All four done and not yet reviewed -> Critic.
    if not state.get("critic_review"):
        delta["rework_reason"] = None
        return route("critic", "ROUTE -> critic (all planned analyses complete)")

    # Reviewed: either the Critic passed, or the rework cap was reached.
    if rework_target and revision >= max_revisions:
        history.append(f"MAX_REVISIONS ({max_revisions}) reached - proceeding to decision")
        delta["rework_target"] = None
    return route("decision", "ROUTE -> decision")


def route_from_supervisor(state: UnderwritingState) -> str:
    """Conditional edge: follow the `next_agent` the Supervisor set."""
    return state.get("next_agent") or "decision"
