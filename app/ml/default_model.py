"""
ML Service — Default Probability Estimator
==========================================
Uses a Logistic Regression model trained on synthetically generated data
to estimate the probability of loan default.

This supplements the rule-based risk engine with a statistical perspective.
In a production system, this would be trained on historical loan performance data.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from app.models.schemas import LoanApplicationRequest, CollateralType, IncomeStability


class DefaultProbabilityModel:
    """
    Logistic Regression wrapper that estimates P(default).
    The model is trained once at startup on synthetic data that
    mirrors the risk rules baked into the decision engine.
    """

    def __init__(self):
        self.pipeline: Pipeline | None = None
        self._train()

    def _generate_synthetic_training_data(self, n_samples: int = 5000):
        """
        Generate synthetic training data that mirrors real-world loan default patterns.
        Features: [dti, credit_score_norm, employment_years, collateral_flag,
                   income_stability_flag, lti_ratio, age_norm]
        """
        rng = np.random.default_rng(42)

        # Simulate applicant features
        dti               = rng.uniform(0.05, 0.90, n_samples)
        credit_score      = rng.integers(300, 851, n_samples).astype(float)
        employment_years  = rng.uniform(0, 20, n_samples)
        has_collateral    = rng.integers(0, 2, n_samples).astype(float)  # 1 = has collateral
        fixed_income      = rng.integers(0, 2, n_samples).astype(float)  # 1 = fixed income
        lti               = rng.uniform(0.1, 8.0, n_samples)
        age               = rng.integers(18, 71, n_samples).astype(float)

        X = np.column_stack([
            dti, credit_score, employment_years,
            has_collateral, fixed_income, lti, age
        ])

        # Construct default probability using logistic-style formula
        # Higher DTI, lower credit, shorter tenure → higher default probability
        log_odds = (
            -4.0
            + 5.0  * dti
            - 0.006 * (credit_score - 300)  # Normalise from [300, 850] scale
            - 0.08 * employment_years
            - 0.5  * has_collateral
            - 0.4  * fixed_income
            + 0.3  * lti
            - 0.01 * np.abs(age - 40)       # U-shaped age effect; 40 is sweet spot
        )
        prob_default = 1 / (1 + np.exp(-log_odds))

        # Convert to binary label with some noise to simulate real-world messiness
        noise = rng.normal(0, 0.05, n_samples)
        y = (prob_default + noise > 0.50).astype(int)

        return X, y

    def _train(self):
        """Train the logistic regression pipeline."""
        X, y = self._generate_synthetic_training_data()
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",  # Handle class imbalance
                C=1.0,
                random_state=42,
            )),
        ])
        self.pipeline.fit(X, y)

    def _extract_features(self, app: LoanApplicationRequest) -> np.ndarray:
        """Transform a loan application into the feature vector the model expects."""
        dti              = app.existing_monthly_debt / app.monthly_income
        credit_score     = float(app.credit_score)
        employment_years = app.employment_years
        has_collateral   = 0.0 if app.collateral_type == CollateralType.NONE else 1.0
        fixed_income     = 1.0 if app.income_stability == IncomeStability.FIXED else 0.0
        lti              = app.requested_loan_amount / (app.monthly_income * 12)
        age              = float(app.age)

        return np.array([[dti, credit_score, employment_years,
                          has_collateral, fixed_income, lti, age]])

    def predict_default_probability(self, app: LoanApplicationRequest) -> float:
        """
        Returns the estimated probability of default as a float in [0, 1].
        """
        if self.pipeline is None:
            return 0.5  # Fallback if model failed to train

        features = self._extract_features(app)
        prob = self.pipeline.predict_proba(features)[0][1]  # P(class=1 = default)
        return round(float(prob), 4)


# Singleton instance — trained once at module import
_model_instance: DefaultProbabilityModel | None = None


def get_default_model() -> DefaultProbabilityModel:
    """Lazy singleton accessor. Trains model on first call."""
    global _model_instance
    if _model_instance is None:
        _model_instance = DefaultProbabilityModel()
    return _model_instance
