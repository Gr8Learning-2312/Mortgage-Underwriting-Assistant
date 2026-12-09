"""Schema for a loan application, used to validate uploaded or pasted JSON.

Only the fields the workflow depends on are required; extra fields are kept, so richer records
(credit notes, employment history, deposit explanations) pass through to the agents unchanged.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")


class CreditHistory(_Open):
    bankruptcies: int = 0
    foreclosures: int = 0
    late_payments_12mo: int = 0
    late_payments_24mo: int = 0
    collections: List[Dict[str, Any]] = Field(default_factory=list)
    inquiries_6mo: int = 0
    oldest_tradeline_years: Optional[float] = None
    total_tradelines: Optional[int] = None
    credit_notes: str = ""


class Employment(_Open):
    type: str
    years: float = Field(ge=0)
    monthly_income: float = Field(gt=0)
    income_details: Dict[str, Any] = Field(default_factory=dict)


class Assets(_Open):
    checking: float = Field(default=0, ge=0)
    savings: float = Field(default=0, ge=0)
    recent_deposits: List[Dict[str, Any]] = Field(default_factory=list)


class Loan(_Open):
    amount: float = Field(gt=0)
    down_payment: float = Field(default=0, ge=0)
    closing_costs: float = Field(default=0, ge=0)
    estimated_payment: float = Field(gt=0)


class Property(_Open):
    purchase_price: float = Field(gt=0)
    appraised_value: float = Field(gt=0)
    condition: str = ""
    required_repairs: float = Field(default=0, ge=0)


class LoanApplication(_Open):
    """A mortgage application in the layout of data/mortgage_test_cases.json."""

    case_id: str = Field(min_length=1)
    name: str = ""
    credit_score: int = Field(ge=300, le=850)
    credit_history: CreditHistory = Field(default_factory=CreditHistory)
    employment: Employment
    debts: Dict[str, float] = Field(default_factory=dict)
    assets: Assets
    loan: Loan
    property: Property
