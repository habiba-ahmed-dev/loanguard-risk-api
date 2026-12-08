"""
Loan Evaluation Service
========================
Orchestrates the full evaluation pipeline:
  1. Risk Scoring Engine   → compute numeric score
  2. ML Default Model      → estimate default probability
  3. Decision Engine       → translate to decision + explanation
"""

from app.core.risk_engine import RiskScoringEngine
from app.core.decision_engine import DecisionEngine
from app.ml.default_model import get_default_model
from app.models.schemas import LoanApplicationRequest, LoanEvaluationResponse


class LoanEvaluationService:
    """
    Top-level service. Wires risk engine, ML model, and decision engine.
    Can be injected as a FastAPI dependency.
    """

    def __init__(self):
        self.risk_engine    = RiskScoringEngine()
        self.decision_engine = DecisionEngine()

    def evaluate(self, application: LoanApplicationRequest) -> LoanEvaluationResponse:
        """
        Full evaluation pipeline.

        Args:
            application: Validated loan application data.

        Returns:
            LoanEvaluationResponse with decision, score, and explanation.
        """
        # Step 1: Compute risk score breakdown
        breakdown = self.risk_engine.compute(application)

        # Step 2: ML default probability estimate
        try:
            ml_model = get_default_model()
            ml_default_prob = ml_model.predict_default_probability(application)
        except Exception:
            ml_default_prob = None  # Graceful degradation if ML fails

        # Step 3: Make final decision
        result = self.decision_engine.evaluate(application, breakdown, ml_default_prob)

        return result


# FastAPI dependency factory
def get_evaluation_service() -> LoanEvaluationService:
    """Returns a LoanEvaluationService instance for dependency injection."""
    return LoanEvaluationService()
