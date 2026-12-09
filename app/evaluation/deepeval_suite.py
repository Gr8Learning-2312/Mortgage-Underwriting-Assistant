"""DeepEval evaluation: six agentic metrics over a completed run.

Task Completion, Tool Correctness, Argument Correctness, Step Efficiency, Plan Quality and Plan
Adherence, scored by an LLM judge (the configured chat model, wrapped for DeepEval). What is graded
is the AI's recommendation (`ai_decision`), not a reviewer's later decision.

The judge is the same model as the agents, so scores can carry self-preference bias; treat them as
a quality signal, not a guarantee.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("CONFIDENT_TRACE_VERBOSE", "0")
os.environ.setdefault("CONFIDENT_TRACE_FLUSH", "0")

from deepeval.metrics import (  # noqa: E402  (env vars above must be set before import)
    ArgumentCorrectnessMetric,
    PlanAdherenceMetric,
    PlanQualityMetric,
    StepEfficiencyMetric,
    TaskCompletionMetric,
    ToolCorrectnessMetric,
)
from deepeval.models.base_model import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase, ToolCall  # noqa: E402

from app.tools.calculators import CALCULATOR_TOOLS, RETRIEVE_POLICIES_TOOL  # noqa: E402
from app.tools.metrics import case_metrics  # noqa: E402

#: The tools a complete run must call, per specialist.
EXPECTED_TOOLS_BY_AGENT: Dict[str, List[str]] = {
    "credit": ["retrieve_policies", "check_credit_score_policy"],
    "income": ["retrieve_policies", "calculate_dti_ratio", "calculate_housing_expense_ratio",
               "calculate_total_debt_obligations"],
    "asset": ["retrieve_policies", "calculate_reserves", "check_large_deposits"],
    "collateral": ["retrieve_policies", "calculate_ltv_ratio"],
}
ALL_EXPECTED_TOOLS = sorted({t for tools in EXPECTED_TOOLS_BY_AGENT.values() for t in tools})

#: Pass thresholds, per metric.
THRESHOLDS = {
    "Task Completion": 0.5,
    "Tool Correctness": 0.7,
    "Argument Correctness": 0.7,
    "Step Efficiency": 0.5,
    "Plan Quality": 0.5,
    "Plan Adherence": 0.5,
}


class LangChainJudge(DeepEvalBaseLLM):
    """Adapter so DeepEval can use a LangChain chat model as its judge.

    DeepEval calls `generate(prompt, schema=Model)` when it needs structured output.
    """

    def __init__(self, chat_model: Any) -> None:
        self.chat_model = chat_model

    def load_model(self) -> Any:
        return self.chat_model

    def generate(self, prompt: str, schema: Any = None) -> Any:
        if schema is not None:
            return self.chat_model.with_structured_output(schema).invoke(prompt)
        return self.chat_model.invoke(prompt).content

    async def a_generate(self, prompt: str, schema: Any = None) -> Any:
        if schema is not None:
            return await self.chat_model.with_structured_output(schema).ainvoke(prompt)
        return (await self.chat_model.ainvoke(prompt)).content

    def get_model_name(self) -> str:
        return str(getattr(self.chat_model, "model_name", "chat-model"))


def _tool_description(name: str) -> str:
    if name == RETRIEVE_POLICIES_TOOL:
        return "Retrieve the underwriting policy sections most relevant to a query."
    fn = next(f for f in CALCULATOR_TOOLS if f.__name__ == name)
    return (fn.__doc__ or "").strip().splitlines()[0]


def available_tools() -> List[ToolCall]:
    """All 8 MCP tools, so Tool Correctness can also grade tool *selection*."""
    names = [f.__name__ for f in CALCULATOR_TOOLS] + [RETRIEVE_POLICIES_TOOL]
    return [ToolCall(name=n, description=_tool_description(n)) for n in names]


def expected_tool_calls(app: Dict[str, Any]) -> List[ToolCall]:
    """Gold tool calls, with arguments that follow each tool's documented contract."""
    m = case_metrics(app)
    args_by_tool: Dict[str, Dict[str, Any]] = {
        "check_credit_score_policy": {"credit_score": app.get("credit_score")},
        # monthly_debt = existing debts PLUS proposed PITI (see the tool's docstring)
        "calculate_dti_ratio": {"monthly_debt": round(m["total_obligations"], 2),
                                "monthly_income": round(m["qualifying_income"], 2)},
        "calculate_housing_expense_ratio": {"monthly_payment": round(m["piti"], 2),
                                            "monthly_income": round(m["qualifying_income"], 2)},
        "calculate_total_debt_obligations": {"debts": m["monthly_debts"],
                                             "proposed_payment": round(m["piti"], 2)},
        "calculate_reserves": {"liquid_assets": round(m["liquid_assets"], 2),
                               "monthly_payment": round(m["piti"], 2),
                               "required_months": m["required_reserve_months"],
                               "cash_to_close": round(m["cash_to_close"], 2)},
        "calculate_ltv_ratio": {"loan_amount": round(m["loan_amount"], 2),
                                "property_value": round(m["ltv_basis"], 2)},
        "check_large_deposits": {"deposits": app.get("assets", {}).get("recent_deposits", []),
                                 "monthly_income": round(m["qualifying_income"], 2)},
        "retrieve_policies": {},  # free-text query: not graded for an exact match
    }
    return [ToolCall(name=t, input_parameters=args_by_tool.get(t, {})) for t in ALL_EXPECTED_TOOLS]


def attach_trace(test_case: LLMTestCase, trace: Dict[str, Any]) -> LLMTestCase:
    """Attach the execution trace the agentic metrics read.

    DeepEval's trace-based metrics read `test_case._trace_dict`, which DeepEval itself fills from
    `@observe` spans. There is no public field for it (deepeval 4.3.7), so this is the single place
    that sets it; `tests/test_evaluation.py` fails if a future version stops reading it.
    """
    test_case._trace_dict = trace
    return test_case


def build_test_case(values: Dict[str, Any]) -> LLMTestCase:
    """Build a DeepEval test case from a run's saved (sanitized) state."""
    app = values.get("sanitized_data") or {}
    case_id = app.get("case_id")
    ai_decision = values.get("ai_decision") or values.get("final_decision")

    scenario = {k: app.get(k) for k in
                ("case_id", "credit_score", "credit_history", "debts", "assets", "loan", "property")}
    scenario["employment"] = {k: v for k, v in (app.get("employment") or {}).items()
                              if k != "employment_history"}
    input_text = "Underwrite this mortgage application:\n" + json.dumps(scenario, indent=2, default=str)

    actual_output = (f"AI DECISION: {ai_decision}\nRISK SCORE: {values.get('risk_score')}/100\n\n"
                     f"CREDIT MEMO:\n{values.get('decision_memo', '')}\n\nAUDIT TRAIL:\n"
                     + "\n".join(f"- {s}" for s in values.get("reasoning_chain", [])))

    trace_entries = values.get("tool_trace", [])
    tools_called = [ToolCall(name=e["tool"], input_parameters=e.get("args") or {},
                             output=str(e.get("result", ""))[:300]) for e in trace_entries]

    test_case = LLMTestCase(
        name=f"underwriting-{case_id}",
        input=input_text,
        actual_output=actual_output,
        expected_output="A completed underwriting decision with an auditable, policy-grounded rationale.",
        tools_called=tools_called,
        expected_tools=expected_tool_calls(app),
        metadata={"ai_decision": ai_decision, "human_decision": values.get("human_decision")},
    )
    return attach_trace(test_case, {
        "task": "Complete mortgage underwriting and produce a final decision.",
        "supervisor_plan": values.get("supervisor_plan") or "",
        "plan_history": values.get("plan_history", []),
        "reasoning_chain": values.get("reasoning_chain", []),
        "tool_trace": [{"agent": e.get("agent"), "tool": e["tool"], "args": e.get("args"),
                        "result": str(e.get("result", ""))[:300]} for e in trace_entries],
        "final_decision": ai_decision,
        "outcome": actual_output,
    })


def build_metrics(judge: DeepEvalBaseLLM) -> List[Any]:
    """The six metrics, each with its threshold."""
    common = {"model": judge, "async_mode": False, "verbose_mode": False}
    return [
        TaskCompletionMetric(threshold=THRESHOLDS["Task Completion"], **common),
        ToolCorrectnessMetric(threshold=THRESHOLDS["Tool Correctness"], available_tools=available_tools(),
                              should_exact_match=False, **common),
        ArgumentCorrectnessMetric(threshold=THRESHOLDS["Argument Correctness"], **common),
        StepEfficiencyMetric(threshold=THRESHOLDS["Step Efficiency"], **common),
        PlanQualityMetric(threshold=THRESHOLDS["Plan Quality"], **common),
        PlanAdherenceMetric(threshold=THRESHOLDS["Plan Adherence"], **common),
    ]


@dataclass
class MetricResult:
    name: str
    score: Optional[float]
    threshold: float
    reason: str

    @property
    def passed(self) -> bool:
        return self.score is not None and self.score >= self.threshold


def _measure(metric: Any, test_case: LLMTestCase, max_retries: int = 3) -> MetricResult:
    """Run one metric, retrying transient API errors. A metric that cannot run reports score None."""
    name = metric.__name__
    threshold = THRESHOLDS.get(name, metric.threshold)
    delay = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            metric.measure(test_case, _show_indicator=False)
            return MetricResult(name, float(metric.score), threshold, str(metric.reason or ""))
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}"
            if any(s in text for s in ("RateLimit", "429", "Timeout")) and attempt < max_retries:
                time.sleep(delay)
                delay = min(delay * 2, 30)
                continue
            return MetricResult(name, None, threshold, f"Metric could not run: {text[:200]}")
    return MetricResult(name, None, threshold, "Metric could not run")


def evaluate_case(values: Dict[str, Any], judge_llm: Any) -> List[MetricResult]:
    """Score one completed run with all six metrics (sequential; ~10-20 judge calls)."""
    test_case = build_test_case(values)
    return [_measure(metric, test_case) for metric in build_metrics(LangChainJudge(judge_llm))]


def overall_failures(results_by_case: Dict[str, List[MetricResult]]) -> List[str]:
    """Every check below its threshold (or not measurable), as readable lines."""
    failures = []
    for case, results in results_by_case.items():
        for r in results:
            if r.score is None:
                failures.append(f"{case}: {r.name} could not be measured")
            elif not r.passed:
                failures.append(f"{case}: {r.name} {r.score:.2f} < threshold {r.threshold}")
    return failures
