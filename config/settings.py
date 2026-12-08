"""
Configuration file for all risk thresholds and system parameters.
Centralizing these values allows easy tuning without touching business logic.
"""

from pydantic_settings import BaseSettings


class RiskThresholds(BaseSettings):
    # DTI thresholds
    DTI_HIGH_RISK: float = 0.6
    DTI_MODERATE_RISK: float = 0.4
    DTI_LOW_RISK: float = 0.3

    # Credit score thresholds
    CREDIT_SCORE_REJECT: int = 500
    CREDIT_SCORE_RISKY: int = 600
    CREDIT_SCORE_GOOD: int = 700
    CREDIT_SCORE_EXCELLENT: int = 780

    # Employment thresholds (years)
    EMPLOYMENT_RISKY: float = 1.0
    EMPLOYMENT_STABLE: float = 3.0
    EMPLOYMENT_VERY_STABLE: float = 5.0

    # Loan-to-income ratio thresholds (loan amount / annual income)
    LTI_HIGH_RISK: float = 5.0
    LTI_MODERATE: float = 3.0

    # Age constraints
    AGE_MIN: int = 18
    AGE_MAX: int = 70

    # Score buckets for final classification
    SCORE_APPROVED: int = 70
    SCORE_APPROVED_WITH_CONDITIONS: int = 45
    SCORE_HIGH_RISK: int = 30

    # Default probability model
    DEFAULT_PROB_HIGH: float = 0.65
    DEFAULT_PROB_MODERATE: float = 0.35
    DEFAULT_PROB_LOW: float = 0.10

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = RiskThresholds()
