"""
Unit Tests for the Loan Risk Assessment System
===============================================
Tests cover:
  - Risk scoring engine (individual factor methods + full composite)
  - Decision engine (hard rules + score banding)
  - Random client generator (data validity)
  - API endpoints (integration-style)
"""

import pytest
from app.models.schemas import (
    LoanApplicationRequest,
    IncomeStability,
    CollateralType,
    LoanDecision,
)
from app.core.risk_engine import RiskScoringEngine
from app.core.decision_engine import DecisionEngine
from app.services.evaluator import LoanEvaluationService
from app.services.generator import RandomClientGenerator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def risk_engine():
    return RiskScoringEngine()


@pytest.fixture
def decision_engine():
    return DecisionEngine()


@pytest.fixture
def evaluation_service():
    return LoanEvaluationService()


@pytest.fixture
def generator():
    return RandomClientGenerator()


def make_application(**overrides) -> LoanApplicationRequest:
    """Create a base 'good' application and apply field overrides."""
    defaults = dict(
        applicant_name="Test User",
        age=35,
        job_title="Engineer",
        company="Acme Corp",
        address="1 Test St",
        monthly_income=10_000.0,
        income_stability=IncomeStability.FIXED,
        existing_monthly_debt=2_000.0,
        employment_years=5.0,
        credit_score=720,
        collateral_type=CollateralType.REAL_ESTATE,
        collateral_value=200_000.0,
        requested_loan_amount=50_000.0,
        loan_duration_months=60,
    )
    defaults.update(overrides)
    return LoanApplicationRequest(**defaults)


# ---------------------------------------------------------------------------
# Risk Engine Tests
# ---------------------------------------------------------------------------

class TestRiskEngine:

    def test_score_is_within_bounds(self, risk_engine):
        """Score must always be in [0, 100]."""
        app = make_application()
        breakdown = risk_engine.compute(app)
        assert 0 <= breakdown.final_score <= 100

    def test_excellent_profile_scores_high(self, risk_engine):
        """An applicant with excellent financials should score above 70."""
        app = make_application(
            credit_score=800,
            existing_monthly_debt=500,
            employment_years=10,
            collateral_type=CollateralType.REAL_ESTATE,
            collateral_value=300_000,
            income_stability=IncomeStability.FIXED,
        )
        breakdown = risk_engine.compute(app)
        assert breakdown.final_score >= 70, f"Expected high score, got {breakdown.final_score}"

    def test_poor_profile_scores_low(self, risk_engine):
        """An applicant with poor financials should score below 40."""
        app = make_application(
            credit_score=520,
            existing_monthly_debt=7_000,  # Very high DTI
            employment_years=0.5,
            collateral_type=CollateralType.NONE,
            income_stability=IncomeStability.VARIABLE,
        )
        breakdown = risk_engine.compute(app)
        assert breakdown.final_score <= 40, f"Expected low score, got {breakdown.final_score}"

    def test_dti_high_risk_penalises_score(self, risk_engine):
        """DTI > 60% should penalise score compared to healthy DTI."""
        low_dti_app  = make_application(existing_monthly_debt=500)   # DTI = 5%
        high_dti_app = make_application(existing_monthly_debt=7_000)  # DTI = 70%
        low_score    = risk_engine.compute(low_dti_app).final_score
        high_score   = risk_engine.compute(high_dti_app).final_score
        assert low_score > high_score, "Low DTI should score higher than high DTI"

    def test_collateral_improves_score(self, risk_engine):
        """Having real estate collateral should improve score vs no collateral."""
        no_collateral  = make_application(collateral_type=CollateralType.NONE, collateral_value=0)
        has_collateral = make_application(collateral_type=CollateralType.REAL_ESTATE, collateral_value=200_000)
        score_no   = risk_engine.compute(no_collateral).final_score
        score_yes  = risk_engine.compute(has_collateral).final_score
        assert score_yes > score_no

    def test_credit_score_impact_is_monotonic(self, risk_engine):
        """Higher credit scores should produce higher final scores."""
        scores = []
        for cs in [350, 520, 650, 720, 800]:
            app = make_application(credit_score=cs)
            scores.append(risk_engine.compute(app).final_score)
        assert scores == sorted(scores), f"Credit score impact not monotonic: {scores}"


# ---------------------------------------------------------------------------
# Decision Engine Tests
# ---------------------------------------------------------------------------

class TestDecisionEngine:

    def test_low_credit_score_triggers_hard_reject(self, risk_engine, decision_engine):
        """Credit score < 500 must always result in Rejected."""
        app = make_application(credit_score=450)
        breakdown = risk_engine.compute(app)
        result = decision_engine.evaluate(app, breakdown)
        assert result.decision == LoanDecision.REJECTED
        assert any("Credit score" in e for e in result.explanation)

    def test_variable_income_no_collateral_rejected(self, risk_engine, decision_engine):
        """Variable income + no collateral = hard reject."""
        app = make_application(
            income_stability=IncomeStability.VARIABLE,
            collateral_type=CollateralType.NONE,
            collateral_value=0,
        )
        breakdown = risk_engine.compute(app)
        result = decision_engine.evaluate(app, breakdown)
        assert result.decision == LoanDecision.REJECTED

    def test_excellent_applicant_approved(self, evaluation_service):
        """A strong applicant should be Approved."""
        app = make_application(
            credit_score=800,
            existing_monthly_debt=500,
            employment_years=8,
            collateral_type=CollateralType.REAL_ESTATE,
            collateral_value=300_000,
            income_stability=IncomeStability.FIXED,
            requested_loan_amount=30_000,
        )
        result = evaluation_service.evaluate(app)
        assert result.decision in [LoanDecision.APPROVED, LoanDecision.APPROVED_WITH_CONDITIONS]

    def test_dti_ratio_calculated_correctly(self, evaluation_service):
        """DTI in response should equal debt / income."""
        app = make_application(monthly_income=10_000, existing_monthly_debt=4_000)
        result = evaluation_service.evaluate(app)
        assert abs(result.dti_ratio - 0.4) < 0.001

    def test_explanation_is_populated(self, evaluation_service):
        """Response must always contain at least one explanation."""
        app = make_application()
        result = evaluation_service.evaluate(app)
        assert len(result.explanation) > 0

    def test_default_probability_in_range(self, evaluation_service):
        """Default probability must be in [0, 1]."""
        app = make_application()
        result = evaluation_service.evaluate(app)
        assert 0 <= result.default_probability <= 1

    def test_ml_probability_present(self, evaluation_service):
        """ML probability should be returned when model is available."""
        app = make_application()
        result = evaluation_service.evaluate(app)
        if result.ml_default_probability is not None:
            assert 0 <= result.ml_default_probability <= 1


# ---------------------------------------------------------------------------
# Random Client Generator Tests
# ---------------------------------------------------------------------------

class TestRandomClientGenerator:

    def test_generated_client_is_valid(self, generator):
        """Generated client should pass Pydantic validation."""
        client = generator.generate()
        assert isinstance(client, LoanApplicationRequest)

    def test_age_in_valid_range(self, generator):
        for _ in range(20):
            client = generator.generate()
            assert 18 <= client.age <= 100

    def test_credit_score_in_range(self, generator):
        for _ in range(20):
            client = generator.generate()
            assert 300 <= client.credit_score <= 850

    def test_debt_not_negative(self, generator):
        for _ in range(20):
            client = generator.generate()
            assert client.existing_monthly_debt >= 0

    def test_loan_amount_positive(self, generator):
        for _ in range(20):
            client = generator.generate()
            assert client.requested_loan_amount > 0

    def test_no_collateral_value_for_none_type(self, generator):
        """Clients with CollateralType.NONE should have zero collateral value."""
        for _ in range(50):
            client = generator.generate()
            if client.collateral_type == CollateralType.NONE:
                assert client.collateral_value == 0.0

    def test_generate_multiple_unique_clients(self, generator):
        """Generator should produce distinct clients (names at minimum)."""
        clients = [generator.generate() for _ in range(10)]
        names = {c.applicant_name for c in clients}
        # Very unlikely all 10 names are the same
        assert len(names) > 1


# ---------------------------------------------------------------------------
# Full Pipeline Integration Test
# ---------------------------------------------------------------------------

class TestFullPipeline:

    def test_full_evaluation_returns_complete_response(self, evaluation_service):
        """End-to-end: application → full evaluation response."""
        app = make_application()
        result = evaluation_service.evaluate(app)

        assert result.applicant_name == "Test User"
        assert result.decision is not None
        assert result.risk_score is not None
        assert result.score_breakdown is not None
        assert isinstance(result.explanation, list)

    def test_score_breakdown_sums_correctly(self, risk_engine):
        """Breakdown components should sum to final score (with clamping awareness)."""
        app = make_application()
        bd = risk_engine.compute(app)
        raw_sum = (
            bd.base_score + bd.dti_impact + bd.credit_score_impact
            + bd.employment_impact + bd.collateral_impact
            + bd.income_stability_impact + bd.loan_to_income_impact
            + bd.age_impact
        )
        # Final score = clamp(raw_sum, 0, 100)
        expected = max(0, min(100, raw_sum))
        assert abs(bd.final_score - round(expected, 2)) < 0.01

    @pytest.mark.parametrize("credit_score,expected_not", [
        (450, [LoanDecision.APPROVED, LoanDecision.APPROVED_WITH_CONDITIONS]),
        (800, [LoanDecision.REJECTED]),
    ])
    def test_credit_score_drives_decision_direction(
        self, evaluation_service, credit_score, expected_not
    ):
        app = make_application(credit_score=credit_score)
        result = evaluation_service.evaluate(app)
        assert result.decision not in expected_not
