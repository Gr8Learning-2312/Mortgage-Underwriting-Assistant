"""DeepEval wiring: gold arguments follow the tool contracts, and the trace hook still works."""

import inspect

from deepeval.metrics import PlanAdherenceMetric
from deepeval.test_case import LLMTestCase

from app.compliance.pii import sanitize_pii
from app.evaluation.deepeval_suite import (
    MetricResult,
    attach_trace,
    available_tools,
    build_test_case,
    expected_tool_calls,
    overall_failures,
)
from app.tools import calculators
from app.tools.calculators import EXPECTED_TOOL_NAMES
from app.tools.metrics import case_metrics


def test_gold_dti_uses_total_obligations(sample_cases):
    app = sanitize_pii(sample_cases[0])
    gold = {c.name: c.input_parameters for c in expected_tool_calls(app)}
    assert gold["calculate_dti_ratio"]["monthly_debt"] == round(case_metrics(app)["total_obligations"], 2)
    assert "49.41%" in calculators.calculate_dti_ratio(**gold["calculate_dti_ratio"])


def test_gold_arguments_are_callable(sample_cases):
    for raw in sample_cases:
        for call in expected_tool_calls(sanitize_pii(raw)):
            if call.name != "retrieve_policies":
                assert not getattr(calculators, call.name)(**call.input_parameters).startswith("Error")


def test_available_tools_lists_all_eight():
    assert {t.name for t in available_tools()} == set(EXPECTED_TOOL_NAMES)


def test_deepeval_still_reads_trace_dict():
    """Guard: if DeepEval renames its private trace hook, attach_trace must be updated."""
    assert "_trace_dict" in inspect.getsource(inspect.getmodule(PlanAdherenceMetric))
    case = attach_trace(LLMTestCase(input="i", actual_output="o"), {"plan": "p"})
    assert case._trace_dict == {"plan": "p"}


def test_build_test_case_from_state(sample_cases):
    app = sanitize_pii(sample_cases[0])
    values = {"sanitized_data": app, "ai_decision": "APPROVED", "risk_score": 18, "decision_memo": "memo",
              "reasoning_chain": ["step"], "supervisor_plan": "plan",
              "tool_trace": [{"agent": "credit", "tool": "check_credit_score_policy",
                              "args": {"credit_score": 760}, "result": "ok"}]}
    case = build_test_case(values)
    assert "AI DECISION: APPROVED" in case.actual_output
    assert case.tools_called[0].name == "check_credit_score_policy"
    assert "Sarah" not in case.input
    assert case._trace_dict["supervisor_plan"] == "plan"


def test_overall_failures():
    results = {"MTG-001": [MetricResult("Plan Quality", 0.9, 0.5, ""),
                           MetricResult("Tool Correctness", 0.4, 0.7, ""),
                           MetricResult("Step Efficiency", None, 0.5, "")]}
    failures = overall_failures(results)
    assert len(failures) == 2 and "could not be measured" in failures[1]
