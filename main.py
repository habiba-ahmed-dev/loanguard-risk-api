"""
Main FastAPI Application
========================
Entry point for the Loan Eligibility & Risk Assessment System.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router

# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    app = FastAPI(
        title="Loan Eligibility & Risk Assessment System",
        description=(
            "A complete loan risk assessment API for banks. "
            "Evaluates loan applications using rule-based risk scoring, "
            "collateral analysis, and ML-powered default probability estimation."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # CORS — adjust origins for production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routes
    app.include_router(router, prefix="/api/v1")

    @app.on_event("startup")
    async def startup_event():
        """Pre-warm the ML model on startup to avoid cold-start latency."""
        from app.ml.default_model import get_default_model
        get_default_model()
        print("✅ ML default probability model loaded.")

    return app


app = create_app()


# ---------------------------------------------------------------------------
# Run directly with: python main.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
