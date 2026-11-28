import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from app.api.explore import build_explore
from app.core.config import settings
from app.features import IMAGE_SIZE, InvalidImageError, preprocess_upload
from app.model import get_model, get_samples
from app.schemas import PredictionInput, PredictionOutput, Sample, SchemaResponse

REPORTS_DIR = Path(__file__).resolve().parents[1] / "model_artifacts"

api_router = APIRouter()


@lru_cache(maxsize=1)
def _explore() -> dict[str, Any]:
    return json.loads((REPORTS_DIR / "explore.json").read_text())


@lru_cache(maxsize=1)
def _metrics() -> dict[str, Any]:
    return json.loads((REPORTS_DIR / "metrics.json").read_text())


@api_router.get("/schema", response_model=SchemaResponse, tags=["demo"])
def schema() -> dict[str, Any]:
    """What the demo accepts: one square photo of a worker's head."""
    model = get_model()
    return {
        "contract": "ml-demo-kit/v1",
        "title": "Is this worker wearing a hard hat?",
        "description": (
            "Pick a real example from construction-site photos the model never saw, or upload a "
            "close-up of someone's head and shoulders."
        ),
        "task": "image",
        "target": "no_hard_hat",
        "groups": [],
        "fields": [],
        "model_version": model.version,
        "threshold": model.threshold,
        "image": {
            "size": IMAGE_SIZE,
            "max_upload_bytes": 10_000_000,
            "accept": ["image/jpeg", "image/png"],
            "hint": "Works best on a close-up of one person's head, roughly centred.",
        },
    }


@api_router.get("/samples", response_model=list[Sample], tags=["demo"])
def samples() -> list[dict[str, Any]]:
    """Real held-out crops for one-click demo inputs, including a miss and a false alarm."""
    return get_samples()


@api_router.get("/explore", tags=["demo"])
def explore() -> dict[str, Any]:
    """Precomputed chart specs for the interactive Explore panel (ml-demo-kit/v1)."""
    return build_explore(_explore(), _metrics())


@api_router.post("/predict", response_model=PredictionOutput, tags=["demo"])
def predict(payload: PredictionInput) -> dict[str, Any]:
    """Hard hat or not, with a heatmap of where the evidence came from."""
    try:
        _, array = preprocess_upload(payload.image, settings.MAX_IMAGE_BYTES)
    except InvalidImageError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return get_model().predict(array)
