"""
Decision Engine
===============
Translates the numeric risk score + hard rule checks into a
final loan decision with a human-readable explanation.

Two-phase process:
  Phase 1 – Hard Rules: Certain conditions result in immediate rejection
             regardless of the composite score.
  Phase 2 – Score Bands: Numeric score maps to decision category.
"""

from app.models.schemas import (
    LoanApplicationRequest,
    LoanEvaluationResponse,
    LoanDecision,
    RiskScoreBreakdown,
    CollateralType,
    IncomeStability,
)
from config.settings import settings


class DecisionEngine:
    """
    Stateless engine that combines hard rules + score thresholds
    to produce the final lending decision.
    """

    def evaluate(
        self,
        app: LoanApplicationRequest,
        breakdown: RiskScoreBreakdown,
        ml_default_prob: float | None = None,
    ) -> LoanEvaluationResponse:
        """Orchestrate all checks and produce the final response."""

        dti = app.existing_monthly_debt / app.monthly_income
        explanation: list[str] = []
        conditions: list[str] | None = None

        # ---------------------------------------------------------------
        # Phase 1: Hard reject rules
        # ---------------------------------------------------------------
        hard_reject_reason = self._check_hard_rejects(app, dti, explanation)
        if hard_reject_reason:
            return LoanEvaluationResponse(
                applicant_name=app.applicant_name,
                decision=LoanDecision.REJECTED,
                risk_score=breakdown.final_score,
                default_probability=settings.DEFAULT_PROB_HIGH,
                dti_ratio=round(dti, 4),
                score_breakdown=breakdown,
                explanation=explanation,
                conditions=None,
                recommended_max_loan=None,
                ml_default_probability=ml_default_prob,
            )

        # ---------------------------------------------------------------
        # Phase 2: Build positive explanation points
        # ---------------------------------------------------------------
        self._build_explanation(app, dti, breakdown, explanation)

        # ---------------------------------------------------------------
        # Phase 3: Map score to decision
        # ---------------------------------------------------------------
        decision, conditions, default_prob = self._map_score_to_decision(
            breakdown.final_score, app, dti
        )

        # ---------------------------------------------------------------
        # Phase 4: Compute recommended maximum loan amount
        # ---------------------------------------------------------------
        recommended_max = self._compute_recommended_max(app, breakdown.final_score)

        return LoanEvaluationResponse(
            applicant_name=app.applicant_name,
            decision=decision,
            risk_score=breakdown.final_score,
            default_probability=default_prob,
            dti_ratio=round(dti, 4),
            score_breakdown=breakdown,
            explanation=explanation,
            conditions=conditions,
            recommended_max_loan=recommended_max,
            ml_default_probability=ml_default_prob,
        )

    # ------------------------------------------------------------------
    # Phase 1: Hard reject checks
    # ------------------------------------------------------------------

    def _check_hard_rejects(
        self,
        app: LoanApplicationRequest,
        dti: float,
        explanation: list[str],
    ) -> bool:
        """
        Returns True and populates explanation if any hard rule is triggered.
        Hard rules override the score — the application is rejected immediately.
        """

        # Rule R1: Credit score below minimum threshold
        if app.credit_score < settings.CREDIT_SCORE_REJECT:
            explanation.append(
                f"REJECT: Credit score {app.credit_score} is below the minimum threshold of "
                f"{settings.CREDIT_SCORE_REJECT}. Historical repayment behaviour indicates "
                f"unacceptable default risk."
            )
            return True

        # Rule R2: Variable income + zero collateral = no safety net
        if (
            app.income_stability == IncomeStability.VARIABLE
            and app.collateral_type == CollateralType.NONE
        ):
            explanation.append(
                "REJECT: Combination of variable/unstable income with no collateral offered "
                "creates an unacceptable risk profile. The bank has no recourse in the event "
                "of income loss."
            )
            return True

        # Rule R3: Age outside acceptable lending window
        if app.age < settings.AGE_MIN:
            explanation.append(f"REJECT: Applicant age {app.age} is below minimum lending age of {settings.AGE_MIN}.")
            return True
        if app.age > settings.AGE_MAX:
            explanation.append(
                f"REJECT: Applicant age {app.age} exceeds maximum lending age of {settings.AGE_MAX}. "
                f"Loan duration extends beyond acceptable repayment horizon."
            )
            return True

        return False

    # ------------------------------------------------------------------
    # Phase 2: Explanation builder
    # ------------------------------------------------------------------

    def _build_explanation(
        self,
        app: LoanApplicationRequest,
        dti: float,
        breakdown: RiskScoreBreakdown,
        explanation: list[str],
    ) -> None:
        """Populate human-readable explanations for each significant factor."""

        # DTI commentary
        if dti > settings.DTI_HIGH_RISK:
            explanation.append(
                f"⚠️  DTI ratio is critically high at {dti:.1%}. Monthly debt obligations "
                f"consume over 60% of gross income, leaving minimal repayment capacity."
            )
        elif dti > settings.DTI_MODERATE_RISK:
            explanation.append(
                f"⚠️  DTI ratio of {dti:.1%} is elevated. Debt service burden is significant."
            )
        elif dti > settings.DTI_LOW_RISK:
            explanation.append(f"ℹ️  DTI ratio of {dti:.1%} is moderate but manageable.")
        else:
            explanation.append(f"✅ Healthy DTI ratio of {dti:.1%} — strong repayment capacity.")

        # Credit score commentary
        cs = app.credit_score
        if cs >= settings.CREDIT_SCORE_EXCELLENT:
            explanation.append(f"✅ Excellent credit score of {cs} — outstanding repayment history.")
        elif cs >= settings.CREDIT_SCORE_GOOD:
            explanation.append(f"✅ Good credit score of {cs} — solid credit history.")
        elif cs >= settings.CREDIT_SCORE_RISKY:
            explanation.append(f"ℹ️  Acceptable credit score of {cs} — some credit blemishes present.")
        else:
            explanation.append(f"⚠️  Below-average credit score of {cs} — elevated default risk.")

        # Employment commentary
        ey = app.employment_years
        if ey < settings.EMPLOYMENT_RISKY:
            explanation.append(
                f"⚠️  Employment tenure of {ey:.1f} years is very short. Income continuity risk is high."
            )
        elif ey < settings.EMPLOYMENT_STABLE:
            explanation.append(f"ℹ️  Employment tenure of {ey:.1f} years — moderate stability.")
        else:
            explanation.append(f"✅ Strong employment tenure of {ey:.1f} years.")

        # Collateral commentary
        if app.collateral_type == CollateralType.NONE:
            explanation.append("⚠️  No collateral offered. Bank has limited recourse in default scenario.")
        else:
            coverage = app.collateral_value / app.requested_loan_amount if app.requested_loan_amount > 0 else 0
            explanation.append(
                f"✅ {app.collateral_type.value.replace('_',' ').title()} collateral provided. "
                f"Coverage ratio: {coverage:.1%} of loan amount."
            )

        # Income stability commentary
        if app.income_stability == IncomeStability.VARIABLE:
            explanation.append("ℹ️  Variable income increases repayment uncertainty.")
        else:
            explanation.append("✅ Fixed income provides reliable repayment capacity.")

        # LTI commentary
        annual_income = app.monthly_income * 12
        lti = app.requested_loan_amount / annual_income
        if lti > settings.LTI_HIGH_RISK:
            explanation.append(
                f"⚠️  Requested loan ({lti:.1f}× annual income) is very large relative to income."
            )
        elif lti > settings.LTI_MODERATE:
            explanation.append(
                f"ℹ️  Loan amount is {lti:.1f}× annual income — above moderate threshold."
            )
        else:
            explanation.append(f"✅ Loan amount is {lti:.1f}× annual income — reasonable request.")

    # ------------------------------------------------------------------
    # Phase 3: Score-to-decision mapping
    # ------------------------------------------------------------------

    def _map_score_to_decision(
        self,
        score: float,
        app: LoanApplicationRequest,
        dti: float,
    ) -> tuple[LoanDecision, list[str] | None, float]:
        """Maps composite score to a decision bucket with default probability."""

        if score >= settings.SCORE_APPROVED:
            return LoanDecision.APPROVED, None, settings.DEFAULT_PROB_LOW

        elif score >= settings.SCORE_APPROVED_WITH_CONDITIONS:
            conditions = self._generate_conditions(app, dti, score)
            return LoanDecision.APPROVED_WITH_CONDITIONS, conditions, settings.DEFAULT_PROB_MODERATE

        elif score >= settings.SCORE_HIGH_RISK:
            conditions = [
                "Application flagged for senior credit committee review.",
                "Additional documentation and guarantors required.",
                "Loan amount reduction to 50% of requested amount may be considered.",
            ]
            return LoanDecision.HIGH_RISK, conditions, settings.DEFAULT_PROB_HIGH

        else:
            return LoanDecision.REJECTED, None, settings.DEFAULT_PROB_HIGH

    def _generate_conditions(
        self, app: LoanApplicationRequest, dti: float, score: float
    ) -> list[str]:
        """Generate context-specific conditions for conditional approval."""
        conditions = []

        if dti > settings.DTI_MODERATE_RISK:
            conditions.append(
                f"Reduce existing monthly debt obligations to bring DTI below "
                f"{settings.DTI_MODERATE_RISK:.0%} before drawdown."
            )

        if app.credit_score < settings.CREDIT_SCORE_GOOD:
            conditions.append("Provide 6 months of recent bank statements as supplementary evidence.")

        if app.employment_years < settings.EMPLOYMENT_STABLE:
            conditions.append("Provide employment contract or letter confirming permanent position.")

        if app.collateral_type == CollateralType.NONE:
            conditions.append("Consider providing collateral or co-signatory to strengthen application.")

        if app.income_stability == IncomeStability.VARIABLE:
            conditions.append("Provide 12 months of income documentation to demonstrate income trend.")

        if not conditions:
            conditions.append("Standard documentation package required. Manager approval needed.")

        return conditions

    # ------------------------------------------------------------------
    # Phase 4: Recommended max loan
    # ------------------------------------------------------------------

    def _compute_recommended_max(self, app: LoanApplicationRequest, score: float) -> float | None:
        """
        Compute the maximum loan amount the bank would comfortably offer.
        Based on disposable income and a risk-adjusted multiplier.
        """
        if score < settings.SCORE_HIGH_RISK:
            return None  # Rejected — no recommended amount

        # Available monthly capacity for new debt (targeting DTI ≤ 40%)
        max_monthly_payment = (settings.DTI_MODERATE_RISK * app.monthly_income) - app.existing_monthly_debt
        if max_monthly_payment <= 0:
            return None

        # Rough loan capacity: available monthly payment × duration
        capacity = max_monthly_payment * app.loan_duration_months

        # Apply risk multiplier: higher score → closer to full capacity
        risk_multiplier = min(score / 100, 0.90)
        recommended = round(capacity * risk_multiplier, -2)  # Round to nearest 100

        return max(0, min(recommended, app.requested_loan_amount))
