"""Persist local embedding vectors for semantic retrieval."""
from alembic import op
import sqlalchemy as sa

revision = "0003_embeddings"
down_revision = "0002_knowledge"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("knowledge_chunks", sa.Column("embedding", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("knowledge_chunks", "embedding")
