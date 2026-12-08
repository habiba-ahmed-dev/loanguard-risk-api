"""
Random Client Generator Service
================================
Generates realistic synthetic loan applicants for testing and demo purposes.
Uses the Faker library for personal data and constrained random generators
for financial data to ensure logical consistency.
"""

import random
from faker import Faker

from app.models.schemas import (
    LoanApplicationRequest,
    IncomeStability,
    CollateralType,
)

fake = Faker("en_US")


class RandomClientGenerator:
    """
    Generates a statistically plausible loan applicant.

    Constraints enforced:
      - Debt is proportional to income (realistic DTI range)
      - Loan amount is proportional to income (realistic LTI range)
      - Collateral value scales with collateral type
      - Employment years and age are internally consistent
    """

    # Income bands: (min, max, weight) — reflects a realistic income distribution
    INCOME_BANDS = [
        (2_000,  4_000, 0.20),   # Lower income
        (4_000,  7_000, 0.35),   # Lower-middle income
        (7_000, 12_000, 0.25),   # Middle income
        (12_000, 20_000, 0.12),  # Upper-middle income
        (20_000, 50_000, 0.08),  # High income
    ]

    # Loan purpose buckets that influence amount
    LOAN_PURPOSES = [
        ("Personal Loan",       0.8, 3.0),   # (label, min_lti, max_lti)
        ("Home Renovation",     1.0, 4.0),
        ("Vehicle Purchase",    0.5, 2.5),
        ("Business Expansion",  1.5, 6.0),
        ("Debt Consolidation",  0.5, 2.0),
        ("Education Loan",      0.3, 1.5),
    ]

    def generate(self) -> LoanApplicationRequest:
        """Generate a single realistic loan applicant."""

        # --- Age & employment (correlated) ---
        age = random.randint(21, 65)
        # Max possible employment = age - 18 (started working at 18)
        max_employment = min(age - 18, 30)
        employment_years = round(random.uniform(0, max_employment), 1)

        # --- Income ---
        monthly_income = self._sample_income()

        # --- Income stability (correlated with employment tenure) ---
        if employment_years >= 3:
            income_stability = random.choices(
                [IncomeStability.FIXED, IncomeStability.VARIABLE],
                weights=[0.75, 0.25]
            )[0]
        else:
            income_stability = random.choices(
                [IncomeStability.FIXED, IncomeStability.VARIABLE],
                weights=[0.45, 0.55]
            )[0]

        # --- Debt (realistic DTI: mostly 10–55%) ---
        target_dti = random.triangular(0.05, 0.75, 0.25)  # Mode at 25%
        existing_monthly_debt = round(monthly_income * target_dti, 2)

        # --- Credit score (mildly correlated with income and employment) ---
        base_credit = 580 + (monthly_income / 1000) * 5 + employment_years * 3
        credit_score = int(min(850, max(300, random.gauss(base_credit, 80))))

        # --- Collateral ---
        collateral_type = random.choices(
            list(CollateralType),
            weights=[0.30, 0.20, 0.15, 0.35]  # real_estate, vehicle, savings, none
        )[0]

        collateral_value = self._generate_collateral_value(collateral_type, monthly_income)

        # --- Loan request ---
        purpose_label, min_lti, max_lti = random.choice(self.LOAN_PURPOSES)
        annual_income = monthly_income * 12
        lti = random.uniform(min_lti, max_lti)
        loan_amount = round(annual_income * lti, -2)  # Round to nearest 100
        loan_amount = max(5_000, loan_amount)         # Minimum loan of $5,000

        loan_duration_months = random.choice([12, 24, 36, 48, 60, 84, 120, 180, 240])

        # --- Personal info (Faker) ---
        name = fake.name()
        job_title = fake.job()
        company = fake.company()
        address = fake.address().replace("\n", ", ")

        return LoanApplicationRequest(
            applicant_name=name,
            age=age,
            job_title=job_title,
            company=company,
            address=address,
            monthly_income=round(monthly_income, 2),
            income_stability=income_stability,
            existing_monthly_debt=existing_monthly_debt,
            employment_years=employment_years,
            credit_score=credit_score,
            collateral_type=collateral_type,
            collateral_value=collateral_value,
            requested_loan_amount=round(loan_amount, 2),
            loan_duration_months=loan_duration_months,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _sample_income(self) -> float:
        """Sample from a realistic multi-band income distribution."""
        bands = self.INCOME_BANDS
        weights = [b[2] for b in bands]
        chosen = random.choices(bands, weights=weights)[0]
        return random.uniform(chosen[0], chosen[1])

    def _generate_collateral_value(
        self, collateral_type: CollateralType, monthly_income: float
    ) -> float:
        """Collateral value should be somewhat correlated with income."""
        annual_income = monthly_income * 12

        if collateral_type == CollateralType.NONE:
            return 0.0
        elif collateral_type == CollateralType.REAL_ESTATE:
            # Real estate: typically 3–15× annual income
            return round(annual_income * random.uniform(3, 15), -3)
        elif collateral_type == CollateralType.VEHICLE:
            # Vehicle: typically $5k–$80k
            return round(random.uniform(5_000, 80_000), -2)
        elif collateral_type == CollateralType.SAVINGS:
            # Savings: typically 6–24 months of income
            return round(monthly_income * random.uniform(6, 24), 2)
        return 0.0
