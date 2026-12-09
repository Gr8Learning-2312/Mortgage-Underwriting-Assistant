"""One definition of every headline figure for an application.

The agents' prompts, the Critic, the Decision Agent, the reports and the evaluation all read their
numbers from `case_metrics()`, so no two places can show a different DTI, LTV or reserve figure for
the same application.
"""

from __future__ import annotations

from typing import Any, Dict

#: Pre-computed summary keys some records carry next to the individual debts. Summing them with the
#: components would double-count, so they are excluded.
DEBT_SUMMARY_KEYS = {"total_monthly_debt", "total_debt", "monthly_debt_total"}


def monthly_debt_payments(debts: Dict[str, float]) -> Dict[str, float]:
    """Return only the individual monthly debt payments (no pre-computed totals)."""
    return {k: float(v) for k, v in (debts or {}).items() if k not in DEBT_SUMMARY_KEYS}


# --- Report labels, derived from the same bands the calculators use --------------------------

def rate_dti(dti_pct: float) -> str:
    """Label for a back-end DTI percentage."""
    return "Within limits" if dti_pct <= 43 else "High" if dti_pct <= 50 else "Excessive"


def rate_ltv(ltv_pct: float) -> str:
    """Label for an LTV percentage."""
    return ("Excellent" if ltv_pct <= 80 else "Good" if ltv_pct <= 90
            else "High" if ltv_pct <= 97 else "Excessive")


def rate_credit(score: int) -> str:
    """Label for a credit score."""
    return ("Excellent" if score >= 740 else "Very Good" if score >= 700
            else "Good" if score >= 660 else "Fair" if score >= 620 else "Below Minimum (620)")


def rate_down_payment(down_payment: float, purchase_price: float) -> str:
    """Down payment as a percentage of price, with a label."""
    pct = (down_payment / purchase_price * 100) if purchase_price else 0
    return f"{pct:.1f}% - " + ("Strong" if pct >= 20 else "Standard" if pct >= 10 else "Low")


# --- Policy rules ------------------------------------------------------------------------------

def qualifying_monthly_income(app: Dict[str, Any]) -> Dict[str, Any]:
    """Monthly income that may be used to qualify the borrower (policy 2.4).

    Base income always counts. Bonus income counts only with a two-year history AND employer
    confirmation that it is likely to continue; a declining trend uses the lower (recent) year.

    Returns:
        {"base", "bonus", "total", "note"} - the note explains the bonus treatment
    """
    employment = app.get("employment", {})
    details = employment.get("income_details", {})
    base = float(employment.get("monthly_income", 0) or 0)
    prior_year = float(details.get("bonus_2023", 0) or 0)
    recent_year = float(details.get("bonus_2024", 0) or 0)

    def result(bonus: float, note: str) -> Dict[str, Any]:
        return {"base": base, "bonus": bonus, "total": base + bonus, "note": note}

    if not details:
        return result(0.0, "No variable income on file - base employment income only.")
    if prior_year <= 0 or recent_year <= 0:
        return result(0.0, "Bonus EXCLUDED (policy 2.4): a two-year history of bonus income "
                           "is required and only one year is documented.")
    if not details.get("bonus_stable"):
        return result(0.0, "Bonus EXCLUDED (policy 2.4): the employer has not confirmed the "
                           "bonus is likely to continue.")

    if recent_year < prior_year:
        annual, basis = recent_year, "most recent year (declining trend)"
    else:
        annual, basis = (prior_year + recent_year) / 2, "2-year average"
    bonus = annual / 12
    return result(bonus, f"Bonus INCLUDED (policy 2.4): {basis} of ${prior_year:,.0f} and "
                         f"${recent_year:,.0f} = ${bonus:,.2f} per month.")


def required_reserve_months(app: Dict[str, Any], back_end_dti: float) -> Dict[str, Any]:
    """Months of PITI reserves this profile must hold (policy 3.1).

    2 months for a conventional primary residence; 6 for a higher-risk profile.
    """
    reasons = []
    if app.get("credit_score", 0) < 660:
        reasons.append("credit score below 660")
    if back_end_dti > 43:
        reasons.append("back-end DTI above 43%")
    if "self" in str(app.get("employment", {}).get("type", "")).lower():
        reasons.append("self-employed income")
    if float(app.get("employment", {}).get("years", 0) or 0) < 2:
        reasons.append("under 2 years in the current position")
    return {"months": 6 if reasons else 2, "reasons": reasons}


def dti_compensating_factors(back_end_dti: float, credit_score: int, reserve_months: float,
                             down_payment_pct: float, required: int = 2) -> str:
    """Apply policy 2.6's compensating-factor allowance for a DTI between 43% and 50%.

    Policy 2.6 lists the qualifying factors but not how many are needed, so this project states
    its own rule - at least `required` of them - rather than leaving it to the model.
    """
    if back_end_dti <= 43:
        return "Within the 43% conventional back-end limit (policy 2.6)."
    if back_end_dti > 50:
        return (f"{back_end_dti:.1f}% exceeds the 50% maximum in policy 2.6 - no combination "
                "of compensating factors can bring it inside the limit.")

    present = [name for ok, name in (
        (credit_score >= 720, "excellent credit (720+)"),
        (reserve_months >= 12, "12+ months post-closing reserves"),
        (down_payment_pct >= 25, "25%+ down payment"),
    ) if ok]
    verdict = "ALLOWED" if len(present) >= required else "NOT allowed"
    return (f"{back_end_dti:.1f}% sits in the 43-50% compensating-factor band (policy 2.6): "
            f"{len(present)} of {required} required factor(s) present "
            f"{present or '[none]'} - exception {verdict}.")


def case_metrics(app: Dict[str, Any]) -> Dict[str, Any]:
    """Every headline figure for one application, computed once from the record."""
    loan = app.get("loan", {})
    prop = app.get("property", {})
    assets = app.get("assets", {})

    income = qualifying_monthly_income(app)
    qualifying_income = income["total"]

    debts = monthly_debt_payments(app.get("debts", {}))
    existing_debt = sum(debts.values())
    piti = float(loan.get("estimated_payment", loan.get("monthly_piti", 0)) or 0)

    back_end_dti = ((existing_debt + piti) / qualifying_income * 100) if qualifying_income else 0.0
    front_end_ratio = (piti / qualifying_income * 100) if qualifying_income else 0.0

    purchase_price = float(prop.get("purchase_price", 0) or 0)
    appraised_value = float(prop.get("appraised_value", 0) or 0)
    candidates = [v for v in (purchase_price, appraised_value) if v > 0]
    ltv_basis = min(candidates) if candidates else 0.0  # lower of price and appraisal (policy 4.3)
    loan_amount = float(loan.get("amount", 0) or 0)
    ltv = (loan_amount / ltv_basis * 100) if ltv_basis else 0.0

    down_payment = float(loan.get("down_payment", 0) or 0)
    closing_costs = float(loan.get("closing_costs", 0) or 0)
    cash_to_close = down_payment + closing_costs
    liquid_assets = float(assets.get("checking", 0) or 0) + float(assets.get("savings", 0) or 0)
    post_closing_liquid = liquid_assets - cash_to_close
    reserve_months = (post_closing_liquid / piti) if piti else 0.0
    reserve_requirement = required_reserve_months(app, back_end_dti)
    down_payment_pct = (down_payment / purchase_price * 100) if purchase_price else 0.0

    return {
        "case_id": app.get("case_id"),
        # Income (policy 2.4 / 2.6)
        "base_income": income["base"],
        "bonus_income": income["bonus"],
        "qualifying_income": qualifying_income,
        "income_note": income["note"],
        "monthly_debts": debts,
        "existing_debt": existing_debt,
        "piti": piti,
        "total_obligations": existing_debt + piti,
        "back_end_dti": back_end_dti,
        "front_end_ratio": front_end_ratio,
        "dti_exception": dti_compensating_factors(back_end_dti, app.get("credit_score", 0),
                                                  reserve_months, down_payment_pct),
        # Collateral (policy 4.2 / 4.3)
        "loan_amount": loan_amount,
        "purchase_price": purchase_price,
        "appraised_value": appraised_value,
        "appraisal_gap": appraised_value - purchase_price,
        "ltv_basis": ltv_basis,
        "ltv": ltv,
        "required_repairs": float(prop.get("required_repairs", 0) or 0),
        # Assets (policy 3.1 / 3.3)
        "down_payment": down_payment,
        "down_payment_pct": down_payment_pct,
        "closing_costs": closing_costs,
        "cash_to_close": cash_to_close,
        "liquid_assets": liquid_assets,
        "post_closing_liquid": post_closing_liquid,
        "reserve_months": reserve_months,
        "required_reserve_months": reserve_requirement["months"],
        "reserve_risk_reasons": reserve_requirement["reasons"],
    }


def describe_reserves(metrics: Dict[str, Any]) -> str:
    """Human-readable reserves figure; a negative balance is shown as a cash shortfall."""
    if metrics["post_closing_liquid"] < 0:
        return f"None - ${abs(metrics['post_closing_liquid']):,.0f} short of cash to close"
    return (f"{metrics['reserve_months']:.1f} months "
            f"(policy 3.1 requires {metrics['required_reserve_months']})")
