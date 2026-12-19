from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.models.entities import Base, Conversation, StoredMessage, User


def test_user_conversation_message_relationships() -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        user = User(email="test@example.com", password_hash="argon2-placeholder", display_name="Test")
        conversation = Conversation(title="Project planning")
        conversation.messages.append(StoredMessage(role="user", content="Muraho Chrissy"))
        user.conversations.append(conversation)
        session.add(user)
        session.commit()

        loaded = session.query(User).filter_by(email="test@example.com").one()
        assert loaded.conversations[0].title == "Project planning"
        assert loaded.conversations[0].messages[0].content == "Muraho Chrissy"
        assert loaded.conversations[0].messages[0].role == "user"
