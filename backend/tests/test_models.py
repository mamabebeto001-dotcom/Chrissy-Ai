from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db.database import Base
from app.db.models import Conversation, StoredMessage, User, KnowledgeDocument, KnowledgeChunk


def test_user_conversation_message_relationships() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        user = User(email="test@example.com", password_hash="argon2-placeholder")
        conversation = Conversation(title="Project planning")
        conversation.messages.append(StoredMessage(role="user", content="Muraho Chrissy"))
        user.conversations.append(conversation)
        session.add(user)
        session.commit()

        loaded = session.query(User).filter_by(email="test@example.com").one()
        assert loaded.conversations[0].title == "Project planning"
        assert loaded.conversations[0].messages[0].content == "Muraho Chrissy"
        assert loaded.conversations[0].messages[0].role == "user"


def test_private_knowledge_relationships_and_cascade() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        user = User(email="knowledge@example.com", password_hash="argon2-placeholder")
        document = KnowledgeDocument(filename="notes.txt", content_hash="a" * 64, character_count=20)
        document.chunks.append(KnowledgeChunk(position=0, content="Chrissy private notes"))
        user.documents.append(document)
        session.add(user)
        session.commit()
        loaded = session.query(User).filter_by(email="knowledge@example.com").one()
        assert loaded.documents[0].chunks[0].content == "Chrissy private notes"
