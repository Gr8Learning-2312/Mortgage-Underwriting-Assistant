"""case_metrics on the three sample applications - the figures every agent and report uses."""

import pytest

from app.tools.metrics import case_metrics, describe_reserves, monthly_debt_payments


@pytest.mark.parametrize("index, dti, ltv, reserves, required, exception", [
    (0, 49.4, 80.0, 22.8, 6, "ALLOWED"),
    (1, 46.3, 87.9, 3.6, 6, "NOT allowed"),
    (2, 83.3, 92.6, -7.9, 6, "exceeds the 50% maximum"),
])
def test_case_metrics(sample_cases, index, dti, ltv, reserves, required, exception):
    m = case_metrics(sample_cases[index])
    assert round(m["back_end_dti"], 1) == dti
    assert round(m["ltv"], 1) == ltv
    assert round(m["reserve_months"], 1) == reserves
    assert m["required_reserve_months"] == required
    assert exception in m["dti_exception"]


def test_bonus_included_only_with_two_year_history(sample_cases):
    assert "INCLUDED" in case_metrics(sample_cases[0])["income_note"]
    assert "EXCLUDED" in case_metrics(sample_cases[1])["income_note"]


def test_summary_debt_keys_not_double_counted():
    assert monthly_debt_payments({"car_loan": 100, "total_monthly_debt": 100}) == {"car_loan": 100.0}


def test_negative_reserves_shown_as_shortfall(sample_cases):
    assert describe_reserves(case_metrics(sample_cases[2])).startswith("None - $19,000 short")
