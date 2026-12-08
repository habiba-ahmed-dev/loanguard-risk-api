"""
API Router
==========
Defines all REST endpoints for the Loan Eligibility & Risk Assessment System.

Endpoints:
  POST /evaluate-loan          — Evaluate a submitted loan application
  GET  /generate-random-client — Generate a random synthetic applicant
  POST /generate-and-evaluate  — Generate random applicant + evaluate in one call
  GET  /health                 — Service health check
"""

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from app.models.schemas import LoanApplicationRequest, LoanEvaluationResponse
from app.services.evaluator import LoanEvaluationService, get_evaluation_service
from app.services.generator import RandomClientGenerator

router = APIRouter()

# Single shared generator instance (stateless, thread-safe)
_generator = RandomClientGenerator()


# ---------------------------------------------------------------------------
# POST /evaluate-loan
# ---------------------------------------------------------------------------

@router.post(
    "/evaluate-loan",
    response_model=LoanEvaluationResponse,
    summary="Evaluate a loan application",
    description=(
        "Submit a complete loan application and receive a risk assessment, "
        "decision classification, score breakdown, and human-readable explanation."
    ),
    tags=["Loan Evaluation"],
)
async def evaluate_loan(
    application: LoanApplicationRequest,
    service: LoanEvaluationService = Depends(get_evaluation_service),
) -> LoanEvaluationResponse:
    """
    Evaluate a loan application through the full risk assessment pipeline.

    Returns a decision of: Approved | Approved with Conditions | High Risk | Rejected
    """
    try:
        result = service.evaluate(application)
        return result
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal evaluation error: {str(e)}")


# ---------------------------------------------------------------------------
# GET /generate-random-client
# ---------------------------------------------------------------------------

@router.get(
    "/generate-random-client",
    response_model=LoanApplicationRequest,
    summary="Generate a random synthetic loan applicant",
    description=(
        "Returns a realistic synthetic loan application with randomised but "
        "logically consistent financial data. Useful for testing and demos."
    ),
    tags=["Data Generation"],
)
async def generate_random_client() -> LoanApplicationRequest:
    """Generate and return a random synthetic loan applicant (not evaluated)."""
    try:
        client = _generator.generate()
        return client
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate client: {str(e)}")


# ---------------------------------------------------------------------------
# POST /generate-and-evaluate
# ---------------------------------------------------------------------------

class GenerateAndEvaluateResponse:
    pass


from pydantic import BaseModel

class FullGenerateEvaluateResponse(BaseModel):
    """Combined response: generated applicant data + evaluation result."""
    applicant: LoanApplicationRequest
    evaluation: LoanEvaluationResponse


@router.post(
    "/generate-and-evaluate",
    response_model=FullGenerateEvaluateResponse,
    summary="Generate a random applicant and immediately evaluate them",
    description=(
        "One-shot endpoint: generates a random synthetic loan applicant and "
        "runs the full risk evaluation pipeline in a single call."
    ),
    tags=["Data Generation"],
)
async def generate_and_evaluate(
    service: LoanEvaluationService = Depends(get_evaluation_service),
) -> FullGenerateEvaluateResponse:
    """Generate a random applicant, evaluate them, and return both."""
    try:
        applicant = _generator.generate()
        evaluation = service.evaluate(applicant)
        return FullGenerateEvaluateResponse(applicant=applicant, evaluation=evaluation)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generate and evaluate failed: {str(e)}")


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

@router.get(
    "/health",
    summary="Health check",
    tags=["System"],
)
async def health_check():
    """Returns service health status."""
    return JSONResponse({"status": "healthy", "service": "Loan Risk Assessment API", "version": "1.0.0"})
