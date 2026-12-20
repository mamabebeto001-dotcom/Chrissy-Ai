import hashlib
import json
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload
from app.api.deps import get_current_user
from app.core.config import get_settings
from app.db.database import get_db
from app.db.models import KnowledgeChunk, KnowledgeDocument, User
from app.schemas.knowledge import DocumentResponse, SearchHit, SearchRequest
from app.services.embeddings import EmbeddingError, embed_texts
from app.services.file_text import MAX_TEXT_BYTES, extract_document_text
from app.services.knowledge import split_document, search_chunks, rank_vector_results, rank_hybrid_results

router = APIRouter(prefix="/knowledge", tags=["knowledge"])\n\nMAX_KNOWLEDGE_SEARCH_CHUNKS = 2_000\nMAX_KNOWLEDGE_DOCUMENTS_LIST = 100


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
    pieces = split_document(extracted, filename)
    if not pieces:
        raise HTTPException(status_code=400, detail="No indexable text was found in this document")
    vectors = None
    embedding_error = False
    try:
        vectors = await embed_texts(pieces, get_settings())
    except EmbeddingError:
        embedding_error = True
    document = KnowledgeDocument(user_id=user.id, filename=filename, content_hash=digest, character_count=len(extracted))
    document.chunks = [KnowledgeChunk(position=i, content=piece, embedding=json.dumps(vectors[i]) if vectors else None) for i, piece in enumerate(pieces)]
    db.add(document)
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise
    db.refresh(document)
    return DocumentResponse(id=document.id, filename=document.filename, character_count=document.character_count, created_at=document.created_at, chunk_count=len(document.chunks), embedding_status="unavailable" if embedding_error else ("indexed" if vectors else "not_configured"))


@router.get("/documents", response_model=list[DocumentResponse])
def list_documents(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    docs = db.scalars(select(KnowledgeDocument).options(selectinload(KnowledgeDocument.chunks)).where(KnowledgeDocument.user_id == user.id).order_by(KnowledgeDocument.created_at.desc()).limit(MAX_KNOWLEDGE_DOCUMENTS_LIST)).all()
    return [_document_response(doc) for doc in docs]


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    doc = db.scalar(select(KnowledgeDocument).where(KnowledgeDocument.id == document_id, KnowledgeDocument.user_id == user.id))
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")
    db.delete(doc)
    db.commit()


@router.post("/search", response_model=list[SearchHit])
async def search_knowledge(payload: SearchRequest, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="Query cannot be empty")
    rows = db.execute(select(KnowledgeChunk.document_id, KnowledgeDocument.filename, KnowledgeChunk.id, KnowledgeChunk.content, KnowledgeChunk.embedding)
        .join(KnowledgeDocument, KnowledgeDocument.id == KnowledgeChunk.document_id)
        .where(KnowledgeDocument.user_id == user.id)\n        .order_by(KnowledgeDocument.created_at.desc(), KnowledgeChunk.position.asc())\n        .limit(MAX_KNOWLEDGE_SEARCH_CHUNKS)).all()
    if not rows:
        return []
    ids = {(r[0], r[3]): r[2] for r in rows}
    if payload.mode == "lexical":
        ranked = search_chunks(query, [(r[0], r[1], r[3]) for r in rows])
        return [SearchHit(document_id=d, filename=f, chunk_id=ids[(d, c)], content=c, score=float(score), retrieval="lexical") for d, f, c, score in ranked[:payload.limit]]
    try:
        query_vector = (await embed_texts([query], get_settings()))[0]
        vector_rows = [(r[0], r[1], r[3], json.loads(r[4]) if r[4] else None) for r in rows]
        if payload.mode == "semantic":
            ranked = rank_vector_results(query_vector, vector_rows, payload.limit)
            return [SearchHit(document_id=d, filename=f, chunk_id=ids[(d, c)], content=c, score=score, retrieval="semantic") for d, f, c, score in ranked]
        ranked_hybrid = rank_hybrid_results(query, query_vector, vector_rows, payload.limit)
        return [SearchHit(document_id=d, filename=f, chunk_id=ids[(d, c)], content=c, score=score, retrieval=method) for d, f, c, score, method in ranked_hybrid]
    except (EmbeddingError, ValueError, TypeError):
        if payload.mode == "semantic":
            raise HTTPException(status_code=503, detail="Local embedding model is unavailable; start Ollama and pull the configured embedding model.")
        ranked = search_chunks(query, [(r[0], r[1], r[3]) for r in rows])
        return [SearchHit(document_id=d, filename=f, chunk_id=ids[(d, c)], content=c, score=float(score), retrieval="lexical") for d, f, c, score in ranked[:payload.limit]]
