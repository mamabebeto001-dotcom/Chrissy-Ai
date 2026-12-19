from fastapi import APIRouter, File, HTTPException, UploadFile
from app.services.file_text import MAX_TEXT_BYTES, extract_document_text

router = APIRouter(prefix="/files", tags=["files"])


@router.post("/extract-text")
async def extract_text(file: UploadFile = File(...)) -> dict[str, str | int]:
    """Extract text from supported files in memory; uploads are never persisted."""
    filename = file.filename or ""
    content = await file.read(MAX_TEXT_BYTES + 1)
    await file.close()
    try:
        extracted = extract_document_text(filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"filename": filename, "characters": len(extracted), "text": extracted}
