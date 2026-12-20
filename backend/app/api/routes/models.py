from pathlib import Path
from fastapi import APIRouter
from app.services.chrissy_runtime import MODEL_DIR

router=APIRouter(prefix="/models",tags=["models"])

@router.get("/status")
async def model_status()->dict[str,object]:
    config=MODEL_DIR/"config.json"; weights=MODEL_DIR/"model.pt"; tokenizer=MODEL_DIR/"tokenizer.json"
    ready=config.is_file() and weights.is_file() and tokenizer.is_file()
    details={}
    if config.is_file():
        import json
        try: details=json.loads(config.read_text(encoding="utf-8"))
        except (OSError,ValueError): details={}
    return {
        "runtime":"chrissy-native",
        "private_mode":True,
        "configured":ready,
        "reachable":ready,
        "trained":ready,
        "model":"ChrissyGPT" if ready else None,
        "architecture":details or None,
        "checkpoint_directory":"models/chrissy-small",
        "message":"Chrissy's own checkpoint is ready." if ready else "Chrissy's proprietary model has not been trained or installed yet. No third-party model is used as fallback."
    }
