"""Add private per-user knowledge documents and text chunks."""
from alembic import op
import sqlalchemy as sa
revision = "0002_knowledge"
down_revision = "0001_initial"
branch_labels = None
depends_on = None

def upgrade() -> None:
    op.create_table("knowledge_documents",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("character_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False))
    op.create_index("ix_knowledge_documents_user_created", "knowledge_documents", ["user_id", "created_at"])
    op.create_index("ix_knowledge_documents_user_hash", "knowledge_documents", ["user_id", "content_hash"], unique=True)
    op.create_table("knowledge_chunks",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("document_id", sa.String(36), sa.ForeignKey("knowledge_documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False))
    op.create_index("ix_knowledge_chunks_document_position", "knowledge_chunks", ["document_id", "position"])

def downgrade() -> None:
    op.drop_index("ix_knowledge_chunks_document_position", table_name="knowledge_chunks")
    op.drop_table("knowledge_chunks")
    op.drop_index("ix_knowledge_documents_user_hash", table_name="knowledge_documents")
    op.drop_index("ix_knowledge_documents_user_created", table_name="knowledge_documents")
    op.drop_table("knowledge_documents")
