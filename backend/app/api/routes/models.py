"""Native ChrissyGPT readiness endpoint.

A checkpoint is only reported as trained after the same strict loader used by
inference has validated its metadata, tokenizer and weight tensors.
"""
from fastapi import APIRouter

from app.services.chrissy_runtime import (
    MODEL_DIR,
    NativeModelUnavailable,
    load_model,
)

router = APIRouter(prefix="/models", tags=["models"])


@router.get("/status")
async def model_status() -> dict[str, object]:
    try:
        _, _, details, _ = load_model()
    except NativeModelUnavailable as exc:
        return {
            "runtime": "chrissy-native",
            "private_mode": True,
            "configured": False,
            "reachable": False,
            "trained": False,
            "model": None,
            "architecture": None,
            "checkpoint_directory": str(MODEL_DIR),
            "message": str(exc) + " No third-party model is used as fallback.",
        }

    return {
        "runtime": "chrissy-native",
        "private_mode": True,
        "configured": True,
        "reachable": True,
        "trained": True,
        "model": "ChrissyGPT",
        "architecture": details,
        "checkpoint_directory": str(MODEL_DIR),
        "message": "Chrissy's native checkpoint passed metadata, tokenizer and weight validation.",
    }
