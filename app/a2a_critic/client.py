"""A2A client for the Critic service.

Discovers the service through its Agent Card at `CRITIC_A2A_URL` (no hard-coded endpoint), sends
the four analyses as a JSON message, and reads the verdict from the task's artifact.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, Optional

import httpx
from a2a import types as a2a_types
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory

from app.a2a_critic.server import A2A_JSON, SKILL_ID, json_part
from app.errors import CriticUnavailableError

logger = logging.getLogger(__name__)


class CriticClient:
    """Thin wrapper over an A2A client bound to the Critic's Agent Card."""

    def __init__(self, client: Any, card: a2a_types.AgentCard) -> None:
        self._client = client
        self.card = card

    @classmethod
    @asynccontextmanager
    async def connect(cls, base_url: str, timeout: float = 300.0,
                      http_client: Optional[httpx.AsyncClient] = None) -> AsyncIterator["CriticClient"]:
        """Resolve the Agent Card and open a client. Raises CriticUnavailableError if unreachable."""
        owns_http = http_client is None
        http = http_client or httpx.AsyncClient(timeout=timeout)
        try:
            try:
                card = await A2ACardResolver(http, base_url=base_url).get_agent_card()
            except Exception as exc:
                raise CriticUnavailableError(
                    f"Cannot reach the Critic A2A service at {base_url} ({type(exc).__name__})."
                ) from exc
            if SKILL_ID not in {skill.id for skill in card.skills}:
                raise CriticUnavailableError(f"The agent at {base_url} does not advertise the '{SKILL_ID}' skill.")
            factory = ClientFactory(ClientConfig(httpx_client=http, streaming=False))
            yield cls(factory.create(card), card)
        finally:
            if owns_http:
                await http.aclose()

    async def _send_once(self, payload: Dict[str, Any], context_id: str) -> Dict[str, Any]:
        message = a2a_types.Message(role=a2a_types.Role.ROLE_USER, message_id=str(uuid.uuid4()),
                                    context_id=context_id)
        message.parts.append(json_part(payload))
        request = a2a_types.SendMessageRequest(
            message=message,
            configuration=a2a_types.SendMessageConfiguration(accepted_output_modes=[A2A_JSON]),
        )

        def status_text(status: Any) -> str:
            return " ".join(p.text for p in status.message.parts if p.HasField("text")) or "no detail"

        artifact_text: Optional[str] = None
        async for response in self._client.send_message(request):
            if response.HasField("artifact_update"):
                for item in response.artifact_update.artifact.parts:
                    if item.HasField("text"):
                        artifact_text = item.text
            if not response.HasField("task"):
                continue
            task = response.task
            state = task.status.state
            if state == a2a_types.TaskState.TASK_STATE_FAILED:
                raise RuntimeError(f"Critic task FAILED: {status_text(task.status)}")
            if state == a2a_types.TaskState.TASK_STATE_CANCELED:
                raise RuntimeError("Critic task was CANCELED")
            if state != a2a_types.TaskState.TASK_STATE_COMPLETED:
                continue
            for artifact in task.artifacts:
                for item in artifact.parts:
                    if item.HasField("text"):
                        artifact_text = item.text
        if artifact_text is None:
            raise RuntimeError(f"Critic returned no artifact for context {context_id}")
        return json.loads(artifact_text)

    async def review(self, payload: Dict[str, Any], case_id: str, attempts: int = 2) -> Dict[str, Any]:
        """Send the analyses to the Critic and return its verdict (one retry on failure)."""
        last_error: Optional[Exception] = None
        for attempt in range(1, attempts + 1):
            try:
                return await self._send_once(payload, context_id=f"case-{case_id}-{uuid.uuid4().hex[:6]}")
            except Exception as exc:
                last_error = exc
                logger.warning("Critic attempt %d/%d failed: %s", attempt, attempts, exc)
                if attempt < attempts:
                    await asyncio.sleep(2)
        raise CriticUnavailableError(f"The Critic service did not return a verdict: {last_error}")
