"""Structured-output models returned by the Supervisor, the Critic and the Decision Agent."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

Specialist = Literal["credit", "income", "asset", "collateral"]
SPECIALISTS: List[str] = ["credit", "income", "asset", "collateral"]
Decision = Literal["APPROVED", "CONDITIONAL_APPROVAL", "DENIED"]


class SupervisorPlan(BaseModel):
    """The Supervisor's plan. `steps` drives the routing, so the plan is followed, not decorative."""

    steps: List[Specialist] = Field(
        description="All four specialist analyses, each exactly once, in the order to run them")
    focus: List[str] = Field(
        default_factory=list,
        description="One line per step, same order: what that specialist must check for THIS applicant")
    rationale: str = Field(description="Why this order, given this applicant's profile")


class CriticReview(BaseModel):
    """The Critic's verdict on the four specialist analyses."""

    review: str = Field(description="Critical review and synthesis of the four specialist analyses")
    risk_flags: List[str] = Field(default_factory=list,
                                  description="Key risk factors, most important first")
    policy_violations: List[str] = Field(
        default_factory=list, description="Specific policy requirements the application fails to meet")
    verdict: Literal["pass", "fail"] = Field(
        description="pass = ready for decision; fail = one analysis needs rework")
    rework_target: Optional[Specialist] = Field(
        default=None,
        description="When verdict is fail: exactly one of credit/income/asset/collateral. "
                    "Must be null when verdict is pass.")
    rework_reason: Optional[str] = Field(
        default=None, description="When verdict is fail: the specific gap the specialist must fix")


class UnderwritingDecision(BaseModel):
    """The Decision Agent's final, structured decision."""

    risk_score: int = Field(ge=0, le=100, description="0 = no risk, 100 = extreme risk")
    decision: Decision
    conditions: List[str] = Field(default_factory=list,
                                  description="Conditions for a CONDITIONAL_APPROVAL; empty otherwise")
    credit_memo: str = Field(description="Audit-ready credit memo explaining the rationale")
