"""The seven underwriting calculators.

Plain Python functions with type hints and docstrings. The MCP server registers them as tools and
turns each signature into the tool's JSON schema, so the signature below IS the tool contract.
Agents never compute these figures themselves.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List


def calculate_dti_ratio(monthly_debt: float, monthly_income: float) -> str:
    """Calculate the back-end Debt-to-Income ratio (policy 2.6).

    Args:
        monthly_debt: Existing monthly debt obligations PLUS the proposed housing payment (PITI)
        monthly_income: Qualifying monthly gross income

    Returns:
        Formatted DTI ratio result
    """
    if monthly_income <= 0:
        return "Error: Monthly income must be greater than 0"

    dti = (monthly_debt / monthly_income) * 100
    status = "Acceptable" if dti <= 43 else "High" if dti <= 50 else "Excessive"

    return (f"DTI Ratio: {round(dti, 2)}% ({status}) - "
            f"Debt: ${monthly_debt:,.2f}, Income: ${monthly_income:,.2f}")


def calculate_ltv_ratio(loan_amount: float, property_value: float) -> str:
    """Calculate the Loan-to-Value ratio (policy 4.3).

    Args:
        loan_amount: The loan amount requested
        property_value: Value the LTV is measured against - the LOWER of purchase price and
            appraised value

    Returns:
        Formatted LTV ratio result
    """
    if property_value <= 0:
        return "Error: Property value must be greater than 0"

    ltv = (loan_amount / property_value) * 100
    status = ("Excellent" if ltv <= 80 else "Good" if ltv <= 90
              else "High" if ltv <= 97 else "Excessive")

    return (f"LTV Ratio: {round(ltv, 2)}% ({status}) - "
            f"Loan: ${loan_amount:,.2f}, Value: ${property_value:,.2f}")


def calculate_reserves(liquid_assets: float, monthly_payment: float,
                       required_months: int = 2, cash_to_close: float = 0.0) -> str:
    """Calculate POST-CLOSING reserve coverage in months of PITI (policy 3.1).

    Reserves are the liquid assets left *after* closing, so the cash the borrower brings to the
    table (down payment + closing costs) is deducted first. Only checking and savings count;
    retirement balances are excluded (the conservative reading of policy 3.5).

    Args:
        liquid_assets: Verified liquid assets before closing (checking + savings)
        monthly_payment: Monthly PITI payment
        required_months: Months of PITI this risk profile must hold (policy 3.1)
        cash_to_close: Down payment plus closing costs, deducted before counting reserves

    Returns:
        Formatted post-closing reserves analysis
    """
    if monthly_payment <= 0:
        return "Error: Monthly payment must be greater than 0"

    remaining = liquid_assets - cash_to_close
    required_amount = monthly_payment * required_months

    if remaining < 0:
        return (f"Reserves: INSUFFICIENT - borrower cannot fund closing. Liquid assets of "
                f"${liquid_assets:,.2f} fall ${abs(remaining):,.2f} short of the "
                f"${cash_to_close:,.2f} cash required to close, leaving no reserves.")

    months_coverage = remaining / monthly_payment
    status = "Adequate" if months_coverage >= required_months else "Insufficient"
    result = (f"Reserves: {round(months_coverage, 1)} months post-closing coverage ({status}) - "
              f"Liquid: ${liquid_assets:,.2f}, Cash to close: ${cash_to_close:,.2f}, "
              f"Remaining: ${remaining:,.2f}, Required: ${required_amount:,.2f} "
              f"({required_months} months PITI)")
    shortfall = required_amount - remaining
    if shortfall > 0:
        result += f", Shortfall: ${shortfall:,.2f}"
    return result


def calculate_housing_expense_ratio(monthly_payment: float, monthly_income: float) -> str:
    """Calculate the housing expense ratio (front-end ratio, policy 2.6).

    Args:
        monthly_payment: Monthly PITI payment
        monthly_income: Qualifying monthly gross income

    Returns:
        Formatted housing expense ratio
    """
    if monthly_income <= 0:
        return "Error: Monthly income must be greater than 0"

    ratio = (monthly_payment / monthly_income) * 100
    status = "Acceptable" if ratio <= 28 else "Elevated" if ratio <= 35 else "High"

    return (f"Housing Ratio: {round(ratio, 2)}% ({status}) - "
            f"Payment: ${monthly_payment:,.2f}, Income: ${monthly_income:,.2f}")


def check_credit_score_policy(credit_score: int) -> str:
    """Check whether a credit score meets policy requirements (policy 1.1).

    Args:
        credit_score: Borrower's credit score

    Returns:
        Policy compliance result with the applicable tier
    """
    if credit_score >= 740:
        tier, rate_adjustment = "Excellent", "Best rates available"
    elif credit_score >= 700:
        tier, rate_adjustment = "Very Good", "Favorable rates"
    elif credit_score >= 660:
        tier, rate_adjustment = "Good", "Standard rates"
    elif credit_score >= 620:
        tier, rate_adjustment = "Fair", "Higher rates, may require compensating factors"
    else:
        tier, rate_adjustment = "Below Minimum", "Does not meet conventional loan requirements"

    return f"Credit Score: {credit_score} - Tier: {tier} - {rate_adjustment}"


def check_large_deposits(deposits: List[Dict[str, Any]], monthly_income: float) -> str:
    """Identify deposits requiring sourcing documentation (policy 3.3).

    The threshold is $1,000 OR 25% of monthly income, whichever is LESS, applied to deposits
    *exceeding* it. Payroll deposits matching the paystubs are acceptable, so each qualifying
    deposit is grouped as payroll, explained or unsourced using its description.

    Args:
        deposits: Recent deposits, e.g.
            [{"amount": 22000.0, "date": "2024-12-15", "description": "Annual bonus"}]
        monthly_income: Qualifying monthly gross income, for the 25% half of the threshold

    Returns:
        Deposits grouped into payroll, explained and unsourced
    """
    threshold = min(1000.0, monthly_income * 0.25)
    payroll_terms = ("salary", "payroll", "wage", "paycheck", "direct deposit")
    explained_terms = ("bonus", "commission", "tax refund", "transfer", "sale of",
                       "gift", "client payment", "dividend")

    payroll: List[str] = []
    explained: List[str] = []
    unsourced: List[str] = []

    for dep in deposits:
        amount = dep.get("amount", 0)
        if amount <= threshold:  # policy says "exceeding", so > not >=
            continue
        description = str(dep.get("description", "")).strip()
        entry = (f"${amount:,.2f} on {dep.get('date', 'Unknown')} - "
                 f"{description or 'no description provided'}")
        text = description.lower()
        if any(term in text for term in payroll_terms):
            payroll.append(entry)
        elif any(term in text for term in explained_terms):
            explained.append(entry)
        else:
            unsourced.append(entry)

    total = len(payroll) + len(explained) + len(unsourced)
    if total == 0:
        return (f"No deposits exceed the ${threshold:,.2f} threshold (policy 3.3) - "
                "no sourcing documentation required.")

    lines = [f"Found {total} deposit(s) above the ${threshold:,.2f} threshold (policy 3.3); "
             f"{len(unsourced)} still unsourced:"]
    for label, group, note in (
        ("PAYROLL", payroll, "acceptable - verify against paystubs and the employment verification"),
        ("EXPLAINED", explained, "explanation on file - obtain the supporting evidence"),
        ("UNSOURCED", unsourced, "SOURCING DOCUMENTATION REQUIRED before closing"),
    ):
        if group:
            lines.append(f"  {label} ({len(group)}) - {note}:")
            lines.extend(f"    - {item}" for item in group)
    return "\n".join(lines)


def calculate_total_debt_obligations(debts: Dict[str, float], proposed_payment: float) -> str:
    """Calculate total monthly debt obligations including the proposed loan payment.

    Args:
        debts: Individual monthly payments by debt name, e.g. {"car_loan": 1200.0}
        proposed_payment: Proposed monthly loan payment (PITI)

    Returns:
        Total debt calculation with a per-debt breakdown
    """
    current_debt = sum(debts.values())
    breakdown = "\n".join(f"  - {k}: ${v:,.2f}" for k, v in debts.items())

    return (f"Total Monthly Obligations: ${current_debt + proposed_payment:,.2f}\n"
            f"Current Debt: ${current_debt:,.2f}\n{breakdown}\n"
            f"Proposed Payment: ${proposed_payment:,.2f}")


#: The seven calculators, in one list. The MCP server registers exactly this list.
CALCULATOR_TOOLS: List[Callable[..., str]] = [
    calculate_dti_ratio,
    calculate_ltv_ratio,
    calculate_reserves,
    calculate_housing_expense_ratio,
    check_credit_score_policy,
    check_large_deposits,
    calculate_total_debt_obligations,
]

#: Name of the RAG tool served alongside the calculators.
RETRIEVE_POLICIES_TOOL = "retrieve_policies"

#: Every tool the MCP server must expose.
EXPECTED_TOOL_NAMES = frozenset({fn.__name__ for fn in CALCULATOR_TOOLS} | {RETRIEVE_POLICIES_TOOL})
