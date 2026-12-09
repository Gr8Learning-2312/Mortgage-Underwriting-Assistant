"""The Critic as an A2A (Agent-to-Agent) service.

Publishes an Agent Card at /.well-known/agent-card.json with one skill, `critic`, and accepts
JSON-RPC messages carrying the four analyses. Runs as its own process:

    python -m app.a2a_critic.server                 # http://127.0.0.1:9105
    python -m app.a2a_critic.server --host 0.0.0.0  # inside Docker
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any, Callable

import uvicorn
from a2a import types as a2a_types
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from starlette.applications import Starlette

from app.a2a_critic.agent import review_analyses
from app.config import Settings, get_settings
from app.llm import get_llm
from app.utils.logging import configure_logging

logger = logging.getLogger(__name__)

AGENT_NAME = "critic-analyst"
SKILL_ID = "critic"
A2A_JSON = "application/json"


def json_part(payload: Any) -> a2a_types.Part:
    """Build a text part carrying JSON and declaring its media type."""
    part = a2a_types.Part()
    part.text = payload if isinstance(payload, str) else json.dumps(payload)
    part.media_type = A2A_JSON
    return part


class CriticAgentExecutor(AgentExecutor):
    """A2A entry point: run the Critic and return its verdict as a JSON artifact."""

    def __init__(self, llm_factory: Callable[[], Any]) -> None:
        self._llm_factory = llm_factory
        self._llm: Any = None

    def _model(self) -> Any:
        if self._llm is None:
            self._llm = self._llm_factory()
        return self._llm

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        if not context.current_task:  # lifecycle: submitted -> working -> completed/failed
            await event_queue.enqueue_event(a2a_types.Task(
                id=context.task_id,
                context_id=context.context_id,
                status=a2a_types.TaskStatus(state=a2a_types.TaskState.TASK_STATE_SUBMITTED),
            ))
        await updater.start_work()
        try:
            payload = json.loads(context.get_user_input() or "{}")
            result = await review_analyses(payload, self._model())
            await updater.add_artifact([json_part(result)], name="critic-result")
            await updater.complete()
        except Exception as exc:  # a failure is a FAILED task, not a completed one with an error
            logger.exception("Critic task failed")
            await updater.failed(updater.new_agent_message([json_part(f"{type(exc).__name__}: {exc}")]))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def build_agent_card(card_url: str) -> a2a_types.AgentCard:
    """The Critic's Agent Card: identity, interface URL and its single `critic` skill."""
    return a2a_types.AgentCard(
        name=AGENT_NAME,
        description="Independent evaluator of mortgage underwriting analyses.",
        version="1.0.0",
        default_input_modes=[A2A_JSON],
        default_output_modes=[A2A_JSON],
        capabilities=a2a_types.AgentCapabilities(streaming=False, push_notifications=False),
        supported_interfaces=[
            a2a_types.AgentInterface(url=card_url, protocol_binding="JSONRPC", protocol_version="1.0")
        ],
        skills=[
            a2a_types.AgentSkill(
                id=SKILL_ID,
                name="Underwriting Quality Assurance Critic",
                description=("Receives four specialist mortgage analyses and returns a structured "
                             "verdict (pass/fail) with an optional rework target."),
                tags=["underwriting", "qa", "critic", "mortgage"],
                input_modes=[A2A_JSON],
                output_modes=[A2A_JSON],
            )
        ],
    )


def build_critic_app(settings: Settings | None = None,
                     llm_factory: Callable[[], Any] | None = None,
                     card_url: str | None = None) -> Starlette:
    """Build the Starlette A2A application (Agent Card route + JSON-RPC route)."""
    settings = settings or get_settings()
    card = build_agent_card(card_url or settings.critic_card_url)
    handler = DefaultRequestHandler(
        agent_executor=CriticAgentExecutor(llm_factory or (lambda: get_llm(settings))),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    return Starlette(routes=create_agent_card_routes(card) + create_jsonrpc_routes(handler, rpc_url="/"))


def main(argv: list[str] | None = None) -> None:
    """Start the Critic A2A service."""
    configure_logging()
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Critic agent A2A service")
    parser.add_argument("--host", default=settings.critic_host)
    parser.add_argument("--port", type=int, default=settings.critic_port)
    args = parser.parse_args(argv)

    if not settings.has_api_key:
        raise SystemExit("Critic service: OPENAI_API_KEY is not set. Copy .env.example to .env and set it.")

    card_url = settings.critic_public_url or f"http://{args.host}:{args.port}/"
    if args.host == "0.0.0.0" and not settings.critic_public_url:
        card_url = f"http://127.0.0.1:{args.port}/"
    logger.info("Critic A2A service '%s' on http://%s:%d (card advertises %s)",
                AGENT_NAME, args.host, args.port, card_url)
    uvicorn.run(build_critic_app(settings, card_url=card_url), host=args.host, port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()
