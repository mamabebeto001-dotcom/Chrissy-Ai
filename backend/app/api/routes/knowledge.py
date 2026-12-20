import hashlib
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload
from app.api.deps import get_current_user
from app.db.database import get_db
from app.db.models import KnowledgeChunk, KnowledgeDocument, User
from app.schemas.knowledge import DocumentResponse, SearchHit, SearchRequest
from app.services.file_text import MAX_TEXT_BYTES, extract_document_text
from app.services.knowledge import split_document, search_chunks

router = APIRouter(prefix="/knowledge", tags=["knowledge"])

def _document_response(document: KnowledgeDocument) -> DocumentResponse:
    return DocumentResponse(id=document.id, filename=document.filename, character_count=document.character_count, created_at=document.created_at, chunk_count=len(document.chunks))

@router.post("/documents", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def ingest_document(file: UploadFile = File(...), db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    filename = (file.filename or "uploaded-document").replace("\\", "/").split("/")[-1][:255]
    content = await file.read(MAX_TEXT_BYTES + 1)
    await file.close()
    try:
        extracted = extract_document_text(filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    digest = hashlib.sha256(extracted.encode("utf-8")).hexdigest()
    existing = db.scalar(select(KnowledgeDocument).where(KnowledgeDocument.user_id == user.id, KnowledgeDocument.content_hash == digest))
    if existing:
        raise HTTPException(status_code=409, detail={"message": "This document is already in your knowledge base", "document_id": existing.id})
    document = KnowledgeDocument(user_id=user.id, filename=filename, content_hash=digest, character_count=len(extracted))
    document.chunks = [KnowledgeChunk(position=i, content=chunk) for i, chunk in enumerate(split_document(extracted, filename))]
    db.add(document)
    db.commit()
    db.refresh(document)
    return _document_response(document)

@router.get("/documents", response_model=list[DocumentResponse])
def list_documents(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    docs = db.scalars(select(KnowledgeDocument).options(selectinload(KnowledgeDocument.chunks)).where(KnowledgeDocument.user_id == user.id).order_by(KnowledgeDocument.created_at.desc())).all()
    return [_document_response(doc) for doc in docs]

@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    doc = db.scalar(select(KnowledgeDocument).where(KnowledgeDocument.id == document_id, KnowledgeDocument.user_id == user.id))
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")
    db.delete(doc)
    db.commit()

@router.post("/search", response_model=list[SearchHit])
def search_knowledge(payload: SearchRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    query = payload.query.strip()
    if not query or len(query) > 1000:
        raise HTTPException(status_code=422, detail="Query must contain 1-1000 characters")
    limit = min(max(payload.limit, 1), 20)
    rows = db.execute(select(KnowledgeChunk.document_id, KnowledgeDocument.filename, KnowledgeChunk.id, KnowledgeChunk.content)
        .join(KnowledgeDocument, KnowledgeDocument.id == KnowledgeChunk.document_id)
        .where(KnowledgeDocument.user_id == user.id)).all()
    ranked = search_chunks(query, [(r[0], r[1], r[3]) for r in rows])
    ids = {(r[0], r[3]): r[2] for r in rows}
    return [SearchHit(document_id=d, filename=f, chunk_id=ids[(d, c)], content=c, score=s) for d, f, c, s in ranked[:limit]]
