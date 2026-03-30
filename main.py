"""
FTTP Agentic AI Platform — FastAPI Backend
Endpoints: /estimate-cost, /train-model, /health
"""

import os
import sys
import json
import logging
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FTTP-API")

app = FastAPI(
    title="FTTP Network Build Cost Estimation API",
    description="Agentic AI platform for FTTP deployment cost estimation using ML and GIS",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-load orchestrator
_orchestrator = None


def get_orchestrator():
    global _orchestrator
    if _orchestrator is None:
        from agents.orchestrator import OrchestratorAgent
        _orchestrator = OrchestratorAgent()
    return _orchestrator


# ── Pydantic Models ────────────────────────────────────────────────────────────

class CostEstimateRequest(BaseModel):
    site_id: str = Field(..., example="S104", description="Unique site identifier")
    region: str = Field("Urban-Core", example="North")
    premises_count: int = Field(..., ge=1, le=5000, example=200)
    road_type: str = Field("Residential", example="A-Road")
    trenching_type: str = Field("Open-Cut", example="Micro-Trenching")
    duct_available: bool = Field(False, example=False)
    terrain: Optional[str] = Field("Flat", example="Rock")
    latitude: Optional[float] = Field(None, example=28.7041)
    longitude: Optional[float] = Field(None, example=77.1025)
    node_latitude: Optional[float] = Field(28.65, example=28.65)
    node_longitude: Optional[float] = Field(77.05, example=77.05)
    distance_to_node_m: Optional[float] = Field(None, example=1500)
    fibre_length_km: Optional[float] = Field(None, ge=0.01, example=1.5)

    class Config:
        schema_extra = {
            "example": {
                "site_id": "S104",
                "region": "Central",
                "premises_count": 200,
                "road_type": "Residential",
                "trenching_type": "Open-Cut",
                "duct_available": False,
                "terrain": "Rock",
                "latitude": 28.7041,
                "longitude": 77.1025,
                "node_latitude": 28.65,
                "node_longitude": 77.05,
                "distance_to_node_m": 1500,
            }
        }


class TrainModelRequest(BaseModel):
    n_samples: int = Field(2000, ge=100, le=50000, description="Number of training samples to generate")
    force_retrain: bool = Field(False, description="Force retrain even if model exists")


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health_check():
    """Platform health check."""
    model_path = os.path.join(os.path.dirname(__file__), "..", "models", "fttp_cost_model.pkl")
    return {
        "status": "healthy",
        "service": "FTTP Agentic AI Cost Estimation Platform",
        "version": "1.0.0",
        "model_ready": os.path.exists(model_path),
    }


@app.post("/estimate-cost", tags=["Estimation"])
def estimate_cost(request: CostEstimateRequest):
    """
    Run the full agentic AI workflow to estimate FTTP deployment cost.

    Pipeline: DataRetrieval → CostEstimation → QAValidation → Explanation
    """
    try:
        orchestrator = get_orchestrator()
        input_data = request.dict()
        result = orchestrator.run(input_data)

        if not result.get("success"):
            raise HTTPException(status_code=422, detail=result.get("error", "Workflow failed"))

        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Estimation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")


@app.post("/train-model", tags=["Model Management"])
def train_model(request: TrainModelRequest, background_tasks: BackgroundTasks):
    """
    Train or retrain the ML cost estimation model.
    Returns immediately; training runs in background.
    """
    model_path = os.path.join(os.path.dirname(__file__), "..", "models", "fttp_cost_model.pkl")

    if os.path.exists(model_path) and not request.force_retrain:
        return {
            "message": "Model already trained. Set force_retrain=true to retrain.",
            "model_exists": True,
        }

    def _train():
        try:
            from dataset.train_model import load_or_generate_data, train_model as do_train
            from dataset.generate_dataset import generate_dataset
            import os
            csv_path = os.path.join(os.path.dirname(__file__), "..", "dataset", "fttp_cost_dataset.csv")
            df = generate_dataset(request.n_samples)
            df.to_csv(csv_path, index=False)
            do_train(df)
            logger.info(f"Background training complete — {request.n_samples} samples")
        except Exception as e:
            logger.error(f"Background training failed: {e}", exc_info=True)

    background_tasks.add_task(_train)
    return {
        "message": f"Training started in background with {request.n_samples} samples.",
        "model_exists": False,
        "estimated_time_seconds": max(10, request.n_samples // 200),
    }


@app.get("/model-info", tags=["Model Management"])
def model_info():
    """Return current model metadata and performance metrics."""
    meta_path = os.path.join(os.path.dirname(__file__), "..", "models", "model_metadata.json")
    if not os.path.exists(meta_path):
        raise HTTPException(status_code=404, detail="Model not trained yet. POST /train-model first.")
    with open(meta_path) as f:
        return json.load(f)


@app.get("/", tags=["System"])
def root():
    return {
        "service": "FTTP Agentic AI Cost Estimation Platform",
        "docs": "/docs",
        "health": "/health",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)