# LoanGuard Risk Assessment API

A FastAPI service that scores a loan application. A rule-based risk engine computes a numeric score, a logistic regression model estimates the probability of default, and a decision engine turns both into a decision with an explanation.

The scoring service for LoanGuard, my solo BSc graduation project.

## Endpoints

| Method | Path | What it does |
| --- | --- | --- |
| POST | `/evaluate-loan` | Score a full loan application and return the decision |
| GET | `/generate-random-client` | Generate a random synthetic applicant |
| POST | `/generate-and-evaluate` | Generate an applicant and evaluate them in one call |
| GET | `/health` | Service health check |

Interactive docs are served at `/docs` and `/redoc`.

## How the decision is made

- Risk engine: a 0 to 100 score from the debt-to-income ratio, credit score, years of employment, collateral, income stability, loan-to-income ratio and age
- Default model: a scikit-learn logistic regression over seven features, trained at startup on 5,000 synthetic samples the service generates itself
- Decision engine: hard rules plus score bands, producing approved, approved with conditions or high risk

Every threshold lives in `config/settings.py` and can be overridden with environment variables (see `.env.example`).

## Stack

Python, FastAPI, Pydantic v2, scikit-learn, numpy, Faker for the synthetic data, pytest for the tests.

## Running it

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open `http://127.0.0.1:8000/docs`.

## Tests

```bash
pytest
```

## Limitations

This was a graduation project, so treat the numbers as a demonstration of the pipeline rather than a credit policy. The default model is trained on synthetic data that the service generates from the same rules it is meant to complement, so its probabilities reflect those rules and not real borrower behaviour. There is no authentication, no persistence between requests and no rate limiting. Before any real use it would need a model trained on historical loan performance, an audit trail of decisions, and access control.

## Licence

No licence file was included with this code.
