"""Shared fixtures. No test makes a network call or needs an API key.

`FakeLLM` stands in for the chat model. It supports the three things the agents use -
`bind_tools`, `with_structured_output` and `ainvoke` - and answers deterministically:
specialists call their expected tools with correct arguments, then write a short analysis;
the Supervisor, Critic and Decision Agent return scripted structured outputs.
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool

from app.agents.models import CriticReview, SupervisorPlan, UnderwritingDecision
from app.config import Settings
from app.evaluation.deepeval_suite import EXPECTED_TOOLS_BY_AGENT, expected_tool_calls
from app.services.samples import load_sample_cases
from app.tools.calculators import CALCULATOR_TOOLS

AGENT_BY_ROLE = {"Credit Analyst": "credit", "Income Analyst": "income",
                 "Asset Analyst": "asset", "Collateral Analyst": "collateral"}

FAKE_POLICY_TEXT = "[Policy 1.1 Credit Score Requirements]\nConventional Loans: Minimum credit score of 620."


def decision_for(risk: int) -> str:
    return "APPROVED" if risk <= 30 else "CONDITIONAL_APPROVAL" if risk <= 60 else "DENIED"


class FakeLLM:
    """Deterministic stand-in for ChatOpenAI."""

    def __init__(self, app: Dict[str, Any], risk_score: int = 10,
                 critic_verdicts: Optional[List[Dict[str, Any]]] = None,
                 plan_steps: Optional[List[str]] = None, decision: Optional[str] = None) -> None:
        self.app = app
        self.risk_score = risk_score
        self.decision = decision
        self.plan_steps = plan_steps or ["income", "credit", "asset", "collateral"]
        verdicts = critic_verdicts or [{"verdict": "pass"}]
        self._verdicts = itertools.chain(verdicts, itertools.repeat(verdicts[-1]))
        self.bound = False
        self.calls: List[str] = []

    # --- LangChain chat-model surface used by the agents ---
    def bind_tools(self, tools: Any) -> "FakeLLM":
        clone = FakeLLM.__new__(FakeLLM)
        clone.__dict__ = {**self.__dict__, "bound": True}
        return clone

    def with_structured_output(self, schema: Any) -> "_Structured":
        return _Structured(self, schema)

    async def ainvoke(self, messages: List[Any]) -> AIMessage:
        if not self.bound:
            self.calls.append("summary")
            return AIMessage(content="Executive summary: decision issued per policy.")
        system = messages[0].content
        agent = next(a for role, a in AGENT_BY_ROLE.items() if role in system)
        if not any(isinstance(m, ToolMessage) for m in messages):
            self.calls.append(f"{agent}:tools")
            gold = {c.name: c.input_parameters for c in expected_tool_calls(self.app)}
            tool_calls = []
            for i, name in enumerate(EXPECTED_TOOLS_BY_AGENT[agent]):
                args = {"query": f"{agent} policy"} if name == "retrieve_policies" else gold[name]
                tool_calls.append({"name": name, "args": args, "id": f"{agent}-{i}", "type": "tool_call"})
            return AIMessage(content="", tool_calls=tool_calls)
        self.calls.append(f"{agent}:analysis")
        results = " | ".join(m.content.splitlines()[0] for m in messages if isinstance(m, ToolMessage))
        return AIMessage(content=f"{agent.capitalize()} analysis (policy 1.1): {results}")

    def invoke(self, messages: Any) -> AIMessage:
        return AIMessage(content="ok")


class _Structured:
    def __init__(self, llm: FakeLLM, schema: Any) -> None:
        self.llm, self.schema = llm, schema

    async def ainvoke(self, messages: Any) -> Any:
        if self.schema is SupervisorPlan:
            self.llm.calls.append("plan")
            return SupervisorPlan(steps=self.llm.plan_steps,
                                  focus=[f"check {s}" for s in self.llm.plan_steps],
                                  rationale="Most decisive risks first.")
        if self.schema is CriticReview:
            self.llm.calls.append("critic")
            verdict = next(self.llm._verdicts)
            return CriticReview(review=f"Review: {verdict}", risk_flags=["flag"], policy_violations=[],
                                **verdict)
        if self.schema is UnderwritingDecision:
            self.llm.calls.append("decision")
            decision = self.llm.decision or decision_for(self.llm.risk_score)
            conditions = ["Repair holdback escrow"] if decision == "CONDITIONAL_APPROVAL" else []
            return UnderwritingDecision(risk_score=self.llm.risk_score, decision=decision,
                                        conditions=conditions, credit_memo="Memo citing policy 2.6.")
        raise AssertionError(f"Unexpected schema {self.schema}")


def fake_retrieve_policies(query: str) -> str:
    """Retrieve the underwriting policy sections most relevant to a query."""
    return FAKE_POLICY_TEXT


@pytest.fixture
def sample_cases() -> List[Dict[str, Any]]:
    return load_sample_cases()


@pytest.fixture
def local_tools() -> List[StructuredTool]:
    """The 8 tools as LangChain tools, running in-process instead of over MCP."""
    tools = [StructuredTool.from_function(func=fn) for fn in CALCULATOR_TOOLS]
    tools.append(StructuredTool.from_function(func=fake_retrieve_policies, name="retrieve_policies"))
    return tools


@pytest.fixture
def test_settings(tmp_path) -> Settings:
    """Settings isolated from the developer's .env and storage."""
    return Settings(OPENAI_API_KEY="test-key", OPENAI_BASE_URL="", storage_dir=tmp_path / "storage",
                    max_revisions=3)
