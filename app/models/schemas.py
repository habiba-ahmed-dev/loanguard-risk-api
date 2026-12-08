"""
Pydantic models for all API request and response structures.
These serve as the data contract between the client and the system.
"""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator


# -------------------------------------------------------------------
# Enumerations
# -------------------------------------------------------------------

class IncomeStability(str, Enum):
    FIXED = "fixed"
    VARIABLE = "variable"


class CollateralType(str, Enum):
    REAL_ESTATE = "real_estate"
    VEHICLE = "vehicle"
    SAVINGS = "savings"
    NONE = "none"


class LoanDecision(str, Enum):
    APPROVED = "Approved"
    APPROVED_WITH_CONDITIONS = "Approved with Conditions"
    HIGH_RISK = "High Risk"
    REJECTED = "Rejected"


# -------------------------------------------------------------------
# Request Models
# -------------------------------------------------------------------

class LoanApplicationRequest(BaseModel):
    """
    Full loan application submitted by the client.
    All monetary values are in USD/local currency.
    """

    # Personal info
    applicant_name: str = Field(..., min_length=2, max_length=100)
    age: int = Field(..., ge=18, le=100, description="Applicant age in years")
    job_title: Optional[str] = Field(None, max_length=100)
    company: Optional[str] = Field(None, max_length=100)
    address: Optional[str] = Field(None, max_length=200)

    # Financial data
    monthly_income: float = Field(..., gt=0, description="Gross monthly income")
    income_stability: IncomeStability = Field(..., description="Whether income is fixed or variable")
    existing_monthly_debt: float = Field(..., ge=0, description="Total monthly debt obligations")

    # Employment
    employment_years: float = Field(..., ge=0, description="Years at current employer")

    # Credit
    credit_score: int = Field(..., ge=300, le=850, description="Credit bureau score (300–850)")

    # Collateral
    collateral_type: CollateralType = Field(..., description="Type of collateral offered")
    collateral_value: float = Field(0.0, ge=0, description="Estimated collateral value in currency")

    # Loan request
    requested_loan_amount: float = Field(..., gt=0, description="Requested loan principal")
    loan_duration_months: int = Field(..., ge=1, le=360, description="Loan term in months")

    @field_validator("existing_monthly_debt")
    @classmethod
    def debt_cannot_exceed_income(cls, v, info):
        # Sanity check: total debt shouldn't exceed 200% of income (extreme edge case guard)
        if "monthly_income" in info.data and v > info.data["monthly_income"] * 2:
            raise ValueError("Existing monthly debt cannot exceed 200% of monthly income")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "applicant_name": "James Carter",
                "age": 35,
                "job_title": "Software Engineer",
                "company": "TechCorp Inc.",
                "address": "123 Main St, New York, NY",
                "monthly_income": 8000,
                "income_stability": "fixed",
                "existing_monthly_debt": 1200,
                "employment_years": 4.5,
                "credit_score": 720,
                "collateral_type": "real_estate",
                "collateral_value": 250000,
                "requested_loan_amount": 50000,
                "loan_duration_months": 60
            }
        }
    }


# -------------------------------------------------------------------
# Response Models
# -------------------------------------------------------------------

class RiskScoreBreakdown(BaseModel):
    """Granular breakdown of how each factor contributed to the risk score."""
    base_score: float = Field(..., description="Starting score before adjustments")
    dti_impact: float = Field(..., description="Score adjustment from DTI ratio")
    credit_score_impact: float = Field(..., description="Score adjustment from credit score")
    employment_impact: float = Field(..., description="Score adjustment from employment stability")
    collateral_impact: float = Field(..., description="Score adjustment from collateral")
    income_stability_impact: float = Field(..., description="Score adjustment from income stability")
    loan_to_income_impact: float = Field(..., description="Score adjustment from loan size vs income")
    age_impact: float = Field(..., description="Score adjustment based on age")
    final_score: float = Field(..., description="Final computed risk score (0–100)")


class LoanEvaluationResponse(BaseModel):
    """Complete evaluation result returned to the client."""

    applicant_name: str
    decision: LoanDecision
    risk_score: float = Field(..., ge=0, le=100, description="Risk score (higher = less risky)")
    default_probability: float = Field(..., ge=0, le=1, description="Estimated probability of default")
    dti_ratio: float = Field(..., description="Calculated debt-to-income ratio")
    score_breakdown: RiskScoreBreakdown
    explanation: list[str] = Field(..., description="Human-readable reasons for decision")
    conditions: Optional[list[str]] = Field(None, description="Conditions if partially approved")
    recommended_max_loan: Optional[float] = Field(None, description="Max loan amount we'd approve")
    ml_default_probability: Optional[float] = Field(None, description="ML model default probability estimate")

    model_config = {
        "json_schema_extra": {
            "example": {
                "applicant_name": "James Carter",
                "decision": "Approved",
                "risk_score": 74.5,
                "default_probability": 0.10,
                "dti_ratio": 0.15,
                "score_breakdown": {
                    "base_score": 50,
                    "dti_impact": 10,
                    "credit_score_impact": 8,
                    "employment_impact": 5,
                    "collateral_impact": 5,
                    "income_stability_impact": 3,
                    "loan_to_income_impact": -3,
                    "age_impact": 2,
                    "final_score": 74.5
                },
                "explanation": ["DTI ratio is healthy at 0.15", "Strong credit score of 720"],
                "conditions": None,
                "recommended_max_loan": 80000,
                "ml_default_probability": 0.09
            }
        }
    }
