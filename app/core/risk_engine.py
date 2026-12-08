"""
Risk Scoring Engine
===================
Computes a composite risk score (0–100) for a loan application.
Higher score = LESS risky = better for the applicant.

Scoring philosophy:
  - Start at a neutral midpoint (50)
  - Apply positive/negative adjustments per risk factor
  - Clamp final result to [0, 100]

Each factor is isolated in its own method for testability and clarity.
"""

from app.models.schemas import (
    LoanApplicationRequest,
    CollateralType,
    IncomeStability,
    RiskScoreBreakdown,
)
from config.settings import settings


class RiskScoringEngine:
    """
    Stateless scoring engine. Accepts a loan application and returns
    a RiskScoreBreakdown with the final composite score.
    """

    BASE_SCORE = 50.0  # Neutral starting point

    def compute(self, app: LoanApplicationRequest) -> RiskScoreBreakdown:
        """Entry point: orchestrates all individual scoring factors."""

        dti = self._calculate_dti(app)

        dti_impact            = self._score_dti(dti)
        credit_impact         = self._score_credit(app.credit_score)
        employment_impact     = self._score_employment(app.employment_years)
        collateral_impact     = self._score_collateral(app.collateral_type, app.collateral_value, app.requested_loan_amount)
        income_stability_imp  = self._score_income_stability(app.income_stability, app.collateral_type)
        lti_impact            = self._score_loan_to_income(app.requested_loan_amount, app.monthly_income)
        age_impact            = self._score_age(app.age)

        raw_score = (
            self.BASE_SCORE
            + dti_impact
            + credit_impact
            + employment_impact
            + collateral_impact
            + income_stability_imp
            + lti_impact
            + age_impact
        )

        final_score = round(max(0.0, min(100.0, raw_score)), 2)

        return RiskScoreBreakdown(
            base_score=self.BASE_SCORE,
            dti_impact=round(dti_impact, 2),
            credit_score_impact=round(credit_impact, 2),
            employment_impact=round(employment_impact, 2),
            collateral_impact=round(collateral_impact, 2),
            income_stability_impact=round(income_stability_imp, 2),
            loan_to_income_impact=round(lti_impact, 2),
            age_impact=round(age_impact, 2),
            final_score=final_score,
        )

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _calculate_dti(app: LoanApplicationRequest) -> float:
        """DTI = total monthly debt / gross monthly income."""
        return app.existing_monthly_debt / app.monthly_income

    def _score_dti(self, dti: float) -> float:
        """
        DTI is the strongest single predictor of default risk.
        Heavily penalise values above threshold.
        """
        if dti > settings.DTI_HIGH_RISK:        # >60% — dangerous
            return -25.0
        elif dti > settings.DTI_MODERATE_RISK:  # 40–60% — concerning
            return -12.0
        elif dti > settings.DTI_LOW_RISK:        # 30–40% — moderate
            return -4.0
        else:                                    # <30% — healthy
            return +10.0

    def _score_credit(self, score: int) -> float:
        """
        Credit score reflects historical repayment behaviour.
        Linear-ish scale with discrete bands.
        """
        if score >= settings.CREDIT_SCORE_EXCELLENT:   # 780+
            return +15.0
        elif score >= settings.CREDIT_SCORE_GOOD:      # 700–779
            return +8.0
        elif score >= settings.CREDIT_SCORE_RISKY:     # 600–699
            return +0.0
        elif score >= settings.CREDIT_SCORE_REJECT:    # 500–599
            return -10.0
        else:                                           # <500 — hard reject territory
            return -25.0

    def _score_employment(self, years: float) -> float:
        """
        Employment tenure indicates income continuity.
        Short tenure = higher income volatility risk.
        """
        if years >= settings.EMPLOYMENT_VERY_STABLE:   # 5+ years
            return +10.0
        elif years >= settings.EMPLOYMENT_STABLE:      # 3–5 years
            return +5.0
        elif years >= settings.EMPLOYMENT_RISKY:       # 1–3 years
            return +0.0
        else:                                           # <1 year
            return -10.0

    def _score_collateral(
        self,
        collateral: CollateralType,
        collateral_value: float,
        loan_amount: float,
    ) -> float:
        """
        Collateral provides a safety net for the bank.
        Bonus scales with collateral coverage ratio.
        """
        if collateral == CollateralType.NONE:
            return -10.0

        # Coverage ratio: how much of the loan is backed by collateral
        coverage = collateral_value / loan_amount if loan_amount > 0 else 0

        if collateral == CollateralType.REAL_ESTATE:
            base_bonus = 12.0
        elif collateral == CollateralType.SAVINGS:
            base_bonus = 8.0
        elif collateral == CollateralType.VEHICLE:
            base_bonus = 4.0
        else:
            base_bonus = 0.0

        # Scale by coverage: full bonus at 100%+ coverage, half at 50%
        coverage_multiplier = min(coverage, 1.5) / 1.5
        return round(base_bonus * coverage_multiplier, 2)

    def _score_income_stability(
        self,
        stability: IncomeStability,
        collateral: CollateralType,
    ) -> float:
        """
        Variable income with no collateral is the riskiest combination.
        Fixed income earns a small positive boost.
        """
        if stability == IncomeStability.VARIABLE and collateral == CollateralType.NONE:
            return -15.0  # This triggers a hard reject in the decision engine too
        elif stability == IncomeStability.VARIABLE:
            return -5.0
        else:
            return +3.0

    def _score_loan_to_income(self, loan_amount: float, monthly_income: float) -> float:
        """
        Loan-to-income ratio: how many years of income does the loan represent?
        Annual income = monthly_income * 12.
        """
        annual_income = monthly_income * 12
        lti = loan_amount / annual_income if annual_income > 0 else 99

        if lti > settings.LTI_HIGH_RISK:    # >5× annual income
            return -12.0
        elif lti > settings.LTI_MODERATE:   # 3–5× annual income
            return -6.0
        elif lti > 1.0:                      # 1–3× annual income
            return -2.0
        else:                                # <1× annual income — very safe
            return +5.0

    def _score_age(self, age: int) -> float:
        """
        Age affects the repayment horizon and career stability.
        Penalise extremes (very young, close to retirement).
        """
        if age < 22:
            return -5.0
        elif age < 30:
            return +0.0
        elif age <= 55:
            return +3.0
        elif age <= 65:
            return +0.0
        else:
            return -5.0
