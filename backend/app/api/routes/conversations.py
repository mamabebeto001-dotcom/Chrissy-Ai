from typing import Annotated
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload
from app.api.deps import get_current_user
from app.db.database import get_db
from app.db.models import Conversation, StoredMessage, User
from app.schemas.conversations import ConversationCreate, ConversationDetail, ConversationResponse, MessageCreate, MessageResponse

router = APIRouter(prefix="/conversations", tags=["conversations"])

# Keep an individual conversation bounded so detail requests cannot grow without limit.
MAX_STORED_MESSAGES_PER_CONVERSATION = 500
AUTO_TITLE_MAX_CHARACTERS = 64
MAX_CONVERSATIONS_PER_PAGE = 100
MAX_MESSAGES_PER_PAGE = 100


@router.get("", response_model=list[ConversationResponse])
def list_conversations(
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=MAX_CONVERSATIONS_PER_PAGE),
):
    statement = (
        select(Conversation)
        .where(Conversation.user_id == user.id)
        .order_by(Conversation.updated_at.desc())
        .offset(offset)
        .limit(limit)
    )
    return list(db.scalars(statement))


@router.post("", response_model=ConversationResponse, status_code=status.HTTP_201_CREATED)
def create_conversation(payload: ConversationCreate, db: Annotated[Session, Depends(get_db)], user: Annotated[User, Depends(get_current_user)]):
    conversation = Conversation(user_id=user.id, title=payload.title.strip() or "New conversation")
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


def _owned_conversation(db: Session, conversation_id: str, user_id: str) -> Conversation:
    conversation = db.scalar(select(Conversation).options(selectinload(Conversation.messages)).where(Conversation.id == conversation_id, Conversation.user_id == user_id))
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


@router.get("/{conversation_id}/messages", response_model=list[MessageResponse])
def list_conversation_messages(
    conversation_id: str,
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User, Depends(get_current_user)],
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=MAX_MESSAGES_PER_PAGE),
):
    conversation = db.scalar(
        select(Conversation.id).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user.id,
        )
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    statement = (
        select(StoredMessage)
        .where(StoredMessage.conversation_id == conversation_id)
        .order_by(StoredMessage.created_at.asc(), StoredMessage.id.asc())
        .offset(offset)
        .limit(limit)
    )
    return list(db.scalars(statement))


@router.get("/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: str, db: Annotated[Session, Depends(get_db)], user: Annotated[User, Depends(get_current_user)]):
    return _owned_conversation(db, conversation_id, user.id)


@router.post("/{conversation_id}/messages", response_model=MessageResponse, status_code=status.HTTP_201_CREATED)
def add_message(conversation_id: str, payload: MessageCreate, db: Annotated[Session, Depends(get_db)], user: Annotated[User, Depends(get_current_user)]):
    conversation = db.scalar(select(Conversation).where(Conversation.id == conversation_id, Conversation.user_id == user.id))
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    message_count = db.scalar(
        select(func.count()).select_from(StoredMessage).where(StoredMessage.conversation_id == conversation.id)
    ) or 0
    if message_count >= MAX_STORED_MESSAGES_PER_CONVERSATION:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Conversation message limit reached ({MAX_STORED_MESSAGES_PER_CONVERSATION}).",
        )

    message = StoredMessage(conversation_id=conversation.id, role=payload.role, content=payload.content)
    db.add(message)
    db.flush()  # populate the message timestamp before updating its parent

    # Give new conversations a useful title based on their first user message,
    # while preserving any title explicitly chosen by the user.
    if payload.role == "user" and conversation.title == "New conversation":
        prior_user_messages = db.scalar(
            select(func.count()).select_from(StoredMessage).where(
                StoredMessage.conversation_id == conversation.id,
                StoredMessage.role == "user",
                StoredMessage.id != message.id,
            )
        ) or 0
        if prior_user_messages == 0:
            normalized = " ".join(payload.content.split())
            if normalized:
                conversation.title = (
                    normalized[:AUTO_TITLE_MAX_CHARACTERS].rstrip() + ("…" if len(normalized) > AUTO_TITLE_MAX_CHARACTERS else "")
                )

    conversation.updated_at = message.created_at
    db.commit()
    db.refresh(message)
    return message


@router.delete("/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(conversation_id: str, db: Annotated[Session, Depends(get_db)], user: Annotated[User, Depends(get_current_user)]):
    conversation = db.scalar(select(Conversation).where(Conversation.id == conversation_id, Conversation.user_id == user.id))
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    db.delete(conversation)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
