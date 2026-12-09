"""The seven calculators: numbers, status bands and edge cases."""

from app.tools.calculators import (
    EXPECTED_TOOL_NAMES,
    calculate_dti_ratio,
    calculate_housing_expense_ratio,
    calculate_ltv_ratio,
    calculate_reserves,
    calculate_total_debt_obligations,
    check_credit_score_policy,
    check_large_deposits,
)


def test_dti_bands():
    assert calculate_dti_ratio(3800, 12500).startswith("DTI Ratio: 30.4% (Acceptable)")
    assert "(High)" in calculate_dti_ratio(4600, 10000)
    assert "(Excessive)" in calculate_dti_ratio(6000, 7200)
    assert calculate_dti_ratio(1000, 0).startswith("Error")


def test_ltv_bands():
    assert calculate_ltv_ratio(400000, 515000).startswith("LTV Ratio: 77.67% (Excellent)")
    assert "(Good)" in calculate_ltv_ratio(350000, 398000)
    assert "(High)" in calculate_ltv_ratio(315000, 340000)
    assert calculate_ltv_ratio(1, 0).startswith("Error")


def test_reserves_net_of_cash_to_close():
    result = calculate_reserves(185000, 3200, required_months=2, cash_to_close=112000)
    assert result.startswith("Reserves: 22.8 months post-closing coverage (Adequate)")


def test_reserves_cannot_fund_closing():
    result = calculate_reserves(22000, 2400, required_months=6, cash_to_close=41000)
    assert "INSUFFICIENT" in result and "$19,000.00 short" in result


def test_reserves_shortfall_reported():
    assert "Shortfall" in calculate_reserves(30000, 2800, required_months=6, cash_to_close=20000)


def test_housing_ratio():
    assert calculate_housing_expense_ratio(3200, 12500).startswith("Housing Ratio: 25.6% (Acceptable)")


def test_credit_tiers():
    assert "Tier: Excellent" in check_credit_score_policy(760)
    assert "Tier: Good" in check_credit_score_policy(680)
    assert "Tier: Below Minimum" in check_credit_score_policy(595)


def test_large_deposits_grouping():
    deposits = [
        {"amount": 22000, "date": "2024-12-15", "description": "Annual bonus"},
        {"amount": 12500, "date": "2024-11-30", "description": "Regular salary"},
        {"amount": 15000, "date": "2024-12-10", "description": "Large deposit - source unknown"},
        {"amount": 500, "date": "2024-12-01", "description": "small"},
    ]
    result = check_large_deposits(deposits, monthly_income=14166.67)
    assert "Found 3 deposit(s) above the $1,000.00 threshold" in result
    assert "PAYROLL (1)" in result and "EXPLAINED (1)" in result and "UNSOURCED (1)" in result


def test_large_deposits_none():
    assert "No deposits exceed" in check_large_deposits([{"amount": 900}], monthly_income=10000)


def test_total_debt_obligations():
    result = calculate_total_debt_obligations({"car_loan": 1200, "student_loan": 800}, 3200)
    assert result.startswith("Total Monthly Obligations: $5,200.00")


def test_expected_tool_names():
    assert len(EXPECTED_TOOL_NAMES) == 8 and "retrieve_policies" in EXPECTED_TOOL_NAMES
