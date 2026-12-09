"""The Critic over real A2A JSON-RPC (in-process ASGI transport, fake LLM)."""

import httpx
import pytest

from app.a2a_critic.agent import coerce_verdict
from app.a2a_critic.client import CriticClient
from app.a2a_critic.server import SKILL_ID, build_critic_app
from app.agents.models import CriticReview
from app.compliance.pii import sanitize_pii
from app.errors import CriticUnavailableError
from tests.conftest import FakeLLM

BASE = "http://critic.test/"


def _payload(app):
    return {"case_id": app["case_id"], "sanitized_data": app, "bias_flags": [],
            **{f"{n}_analysis": f"{n} analysis" for n in ("credit", "income", "asset", "collateral")}}


@pytest.fixture
def critic_http(sample_cases, test_settings):
    app = sanitize_pii(sample_cases[1])
    llm = FakeLLM(app, critic_verdicts=[{"verdict": "fail", "rework_target": "asset",
                                         "rework_reason": "Reserves miscounted"}])
    asgi = build_critic_app(test_settings, llm_factory=lambda: llm, card_url=BASE)
    return app, httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url=BASE, timeout=30)


async def test_agent_card_and_review_round_trip(critic_http):
    app, http = critic_http
    async with http:
        card = (await http.get("/.well-known/agent-card.json")).json()
        assert card["name"] == "critic-analyst" and card["skills"][0]["id"] == SKILL_ID
        async with CriticClient.connect(BASE, http_client=http) as critic:
            result = await critic.review(_payload(app), app["case_id"])
    assert result["verdict"] == "fail" and result["rework_target"] == "asset"
    assert result["rework_reason"] == "Reserves miscounted"
    assert result["bias_flags"] == []


async def test_unreachable_critic_gives_clear_error():
    with pytest.raises(CriticUnavailableError) as err:
        async with CriticClient.connect("http://127.0.0.1:9/", timeout=2):
            pass
    assert "Critic" in err.value.user_message()


def test_fail_without_target_becomes_pass():
    review = CriticReview(review="x", risk_flags=[], policy_violations=[], verdict="fail",
                          rework_target=None, rework_reason="vague")
    assert coerce_verdict(review).verdict == "pass"
