"""The facade the UI and the CLI scripts call. No Streamlit code here.

- `run_case()`     sanitize an application, stream it through the graph, report each step
- `get_case()`     read a run's saved state (and whether it is paused for review)
- `resume_case()`  submit a senior underwriter's decision to a paused run
- `list_cases()`   the case registry (review queue and history)

Every call opens its own connections inside the caller's event loop (MCP tools, A2A client,
SQLite checkpointer), so Streamlit can call these with `asyncio.run()` on every click.
"""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from app.a2a_critic.client import CriticClient
from app.agents.deps import WorkflowDeps
from app.agents.graph import build_graph
from app.agents.human_review import validate_review
from app.compliance.pii import sanitize_pii
from app.config import Settings, get_settings
from app.errors import ReviewValidationError
from app.llm import get_llm
from app.mcp_tools.client import load_mcp_tools
from app.services.case_store import CaseRecord, CaseStore

logger = logging.getLogger(__name__)


@dataclass
class WorkflowEvent:
    """One step of a run, for live progress display."""

    node: str
    message: str


@dataclass
class CaseView:
    """A run's saved state."""

    thread_id: str
    values: Dict[str, Any]
    paused: bool
    pending_review: Optional[Dict[str, Any]] = None
    events: List[WorkflowEvent] = field(default_factory=list)


def case_store(settings: Optional[Settings] = None) -> CaseStore:
    settings = settings or get_settings()
    return CaseStore(settings.storage_dir / "cases.sqlite")


def build_graph_input(raw_application: Dict[str, Any], force_review: bool = False) -> Dict[str, Any]:
    """Sanitize the record BEFORE the graph runs, so no checkpoint ever holds raw PII."""
    return {
        "case_id": raw_application.get("case_id"),
        "sanitized_data": sanitize_pii(raw_application),
        "force_review": force_review,
    }


def _config(thread_id: str, settings: Settings) -> Dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": settings.recursion_limit}


@asynccontextmanager
async def _checkpointer(settings: Settings) -> AsyncIterator[Any]:
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db_path)) as saver:
        yield saver


@asynccontextmanager
async def live_deps(settings: Settings) -> AsyncIterator[WorkflowDeps]:
    """Connect to the real services: LLM, MCP tool server, Critic A2A service."""
    llm = get_llm(settings)
    tools = await load_mcp_tools(settings.mcp_server_url)
    async with CriticClient.connect(settings.critic_a2a_url, settings.a2a_timeout_seconds) as critic:
        yield WorkflowDeps(llm=llm, tools=tools, critic=critic.review, settings=settings)


def describe_event(node: str, output: Any) -> Optional[str]:
    """Short, human-readable line for one streamed graph update."""
    if node == "__interrupt__":
        review = output[0].value if output else {}
        return (f"Paused for senior underwriter review - AI recommends "
                f"{review.get('ai_decision')} (risk {review.get('risk_score')}/100)")
    if not isinstance(output, dict):
        return None
    if node == "initialize":
        return "Application received (PII already sanitized)"
    if node == "supervisor":
        history = output.get("plan_history") or []
        return "Supervisor: " + "; ".join(history) if history else None
    if node in ("credit", "income", "asset", "collateral"):
        chain = output.get("reasoning_chain") or [f"{node} analysis complete"]
        return chain[-1]
    if node == "critic":
        target = output.get("rework_target")
        verdict = output.get("critic_verdict")
        return f"Critic (A2A): verdict {verdict}" + (f" - rework {target}" if target else "")
    if node == "decision":
        return f"Decision Agent: {output.get('final_decision')} (risk {output.get('risk_score')}/100)"
    if node == "human_review":
        return f"Senior underwriter decision recorded: {output.get('final_decision')}"
    return None


async def _snapshot(graph: Any, thread_id: str, settings: Settings) -> CaseView:
    state = await graph.aget_state(_config(thread_id, settings))
    paused = bool(state.next)
    pending = state.interrupts[0].value if paused and state.interrupts else None
    return CaseView(thread_id=thread_id, values=dict(state.values), paused=paused, pending_review=pending)


def _record(store: CaseStore, view: CaseView) -> None:
    values = view.values
    store.update(view.thread_id, "PAUSED" if view.paused else "COMPLETE",
                 ai_decision=values.get("ai_decision"), final_decision=values.get("final_decision"),
                 risk_score=values.get("risk_score"))


async def run_case(raw_application: Dict[str, Any],
                   on_event: Optional[Callable[[WorkflowEvent], None]] = None,
                   force_review: bool = False,
                   settings: Optional[Settings] = None,
                   deps: Optional[WorkflowDeps] = None,
                   checkpointer: Any = None) -> CaseView:
    """Run one application end to end (or until it pauses for review).

    Args:
        raw_application: The application as submitted (PII is removed here, first)
        on_event: Called with each step as it completes (live progress)
        force_review: Send the decision to a human even when it is not a conditional approval
        settings, deps, checkpointer: Overrides for tests; by default the live services are used
    """
    settings = settings or get_settings()
    inputs = build_graph_input(raw_application, force_review)
    thread_id = f"{inputs['case_id']}-{uuid.uuid4().hex[:8]}"
    store = case_store(settings)
    events: List[WorkflowEvent] = []

    async def _run(graph: Any) -> CaseView:
        store.add(thread_id, inputs["case_id"])
        try:
            async for update in graph.astream(inputs, _config(thread_id, settings), stream_mode="updates"):
                for node, output in update.items():
                    message = describe_event(node, output)
                    if message:
                        event = WorkflowEvent(node, message)
                        events.append(event)
                        if on_event:
                            on_event(event)
        except BaseException:
            store.update(thread_id, "ERROR")
            raise
        view = await _snapshot(graph, thread_id, settings)
        view.events = events
        _record(store, view)
        return view

    if deps is not None:
        if checkpointer is not None:
            return await _run(build_graph(deps, checkpointer))
        async with _checkpointer(settings) as saver:
            return await _run(build_graph(deps, saver))
    async with live_deps(settings) as live, _checkpointer(settings) as saver:
        return await _run(build_graph(live, saver))


async def get_case(thread_id: str, settings: Optional[Settings] = None, checkpointer: Any = None) -> CaseView:
    """Read a run's saved state. Needs no external service."""
    settings = settings or get_settings()
    if checkpointer is not None:
        return await _snapshot(build_graph(None, checkpointer), thread_id, settings)
    async with _checkpointer(settings) as saver:
        return await _snapshot(build_graph(None, saver), thread_id, settings)


async def resume_case(thread_id: str, decision: str, reviewer_id: str, notes: str,
                      override_justification: str = "", settings: Optional[Settings] = None,
                      checkpointer: Any = None) -> CaseView:
    """Submit a reviewer's decision to a paused run and let it finish.

    Validates before resuming, so an invalid submission never leaves the run in an error state.
    The human-review node makes no LLM, MCP or A2A call, so no external service is needed.
    """
    settings = settings or get_settings()

    async def _resume(saver: Any) -> CaseView:
        graph = build_graph(None, saver)
        current = await _snapshot(graph, thread_id, settings)
        if not current.paused or current.pending_review is None:
            raise ReviewValidationError("This case is not waiting for review.")
        normalized = validate_review(current.pending_review.get("ai_decision"), decision, notes,
                                     override_justification)
        await graph.ainvoke(Command(resume={
            "decision": normalized, "reviewer_id": reviewer_id.strip() or "senior_underwriter",
            "notes": notes.strip(), "override_justification": override_justification.strip(),
        }), _config(thread_id, settings))
        view = await _snapshot(graph, thread_id, settings)
        _record(case_store(settings), view)
        return view

    if checkpointer is not None:
        return await _resume(checkpointer)
    async with _checkpointer(settings) as saver:
        return await _resume(saver)


def list_cases(status: Optional[str] = None, settings: Optional[Settings] = None) -> List[CaseRecord]:
    """Cases in the registry, newest first (optionally only PAUSED / COMPLETE / ERROR)."""
    return case_store(settings).list(status)
