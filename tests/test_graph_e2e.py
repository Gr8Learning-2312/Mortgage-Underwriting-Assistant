"""End-to-end graph runs with a fake LLM, in-process tools and a fake Critic (no network)."""

from typing import Any, Dict, List, Optional

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.a2a_critic.agent import review_analyses
from app.agents.deps import WorkflowDeps
from app.agents.graph import graph_mermaid
from app.compliance.pii import sanitize_pii
from app.errors import ReviewValidationError
from app.services.underwriting import get_case, list_cases, resume_case, run_case
from tests.conftest import FakeLLM


def make_deps(llm: FakeLLM, tools, settings, critic_llm: Optional[FakeLLM] = None) -> WorkflowDeps:
    critic_model = critic_llm or llm

    async def critic(payload: Dict[str, Any], case_id: str) -> Dict[str, Any]:
        return await review_analyses(payload, critic_model)

    return WorkflowDeps(llm=llm, tools=tools, critic=critic, settings=settings)


async def test_approved_path_runs_every_agent_in_plan_order(sample_cases, local_tools, test_settings):
    raw = sample_cases[0]
    llm = FakeLLM(sanitize_pii(raw), risk_score=18, plan_steps=["credit", "collateral", "income", "asset"])
    events: List[str] = []
    view = await run_case(raw, on_event=lambda e: events.append(e.node), settings=test_settings,
                          deps=make_deps(llm, local_tools, test_settings), checkpointer=InMemorySaver())

    values = view.values
    assert not view.paused
    assert values["final_decision"] == "APPROVED" and values["risk_score"] == 18
    specialist_order = [c.split(":")[0] for c in llm.calls if c.endswith(":tools")]
    assert specialist_order == ["credit", "collateral", "income", "asset"]  # B3: the plan drives routing
    for name in ("credit", "income", "asset", "collateral"):
        assert values[f"{name}_analysis"]
    used = {e["tool"] for e in values["tool_trace"]}
    assert {"calculate_dti_ratio", "calculate_ltv_ratio", "calculate_reserves", "retrieve_policies"} <= used
    assert "Sarah" not in str(values)  # no raw PII in the checkpointed state
    assert events[0] == "initialize" and "decision" in events
    assert [r.status for r in list_cases(settings=test_settings)] == ["COMPLETE"]


async def test_critic_rework_loop(sample_cases, local_tools, test_settings):
    app = sanitize_pii(sample_cases[0])
    llm = FakeLLM(app, risk_score=20)
    critic_llm = FakeLLM(app, critic_verdicts=[
        {"verdict": "fail", "rework_target": "asset", "rework_reason": "Recheck reserves"},
        {"verdict": "pass"}])
    view = await run_case(sample_cases[0], settings=test_settings,
                          deps=make_deps(llm, local_tools, test_settings, critic_llm),
                          checkpointer=InMemorySaver())
    assert [c for c in llm.calls if c == "asset:tools"] == ["asset:tools", "asset:tools"]
    assert view.values["revision_count"] == 1
    assert view.values["final_decision"] == "APPROVED"


async def test_conditional_pauses_then_resumes(sample_cases, local_tools, test_settings):
    raw = sample_cases[1]
    llm = FakeLLM(sanitize_pii(raw), risk_score=48)
    saver = InMemorySaver()
    view = await run_case(raw, settings=test_settings, deps=make_deps(llm, local_tools, test_settings),
                          checkpointer=saver)
    assert view.paused and view.pending_review["ai_decision"] == "CONDITIONAL_APPROVAL"
    assert list_cases("PAUSED", settings=test_settings)[0].thread_id == view.thread_id

    with pytest.raises(ReviewValidationError):  # an override without justification is refused
        await resume_case(view.thread_id, "DENIED", "uw-7", "notes", "", settings=test_settings,
                          checkpointer=saver)
    still = await get_case(view.thread_id, settings=test_settings, checkpointer=saver)
    assert still.paused

    done = await resume_case(view.thread_id, "CONDITIONAL_APPROVAL", "uw-7", "Conditions acceptable",
                             settings=test_settings, checkpointer=saver)
    assert not done.paused
    assert done.values["final_decision"] == "CONDITIONAL_APPROVAL"
    assert done.values["reviewer_id"] == "uw-7"
    assert list_cases("COMPLETE", settings=test_settings)[0].final_decision == "CONDITIONAL_APPROVAL"


async def test_force_review_pauses_a_clear_decision(sample_cases, local_tools, test_settings):
    raw = sample_cases[2]
    llm = FakeLLM(sanitize_pii(raw), risk_score=85)
    view = await run_case(raw, force_review=True, settings=test_settings,
                          deps=make_deps(llm, local_tools, test_settings), checkpointer=InMemorySaver())
    assert view.paused and view.pending_review["ai_decision"] == "DENIED"


def test_graph_diagram_lists_all_nodes():
    diagram = graph_mermaid()
    for node in ("supervisor", "credit", "income", "asset", "collateral", "critic", "decision", "human_review"):
        assert node in diagram
