"""add_table_row_to_chunktype_enum

Revision ID: 10eb923bcdc8
Revises: fbab700a17ca
Create Date: 2025-12-15 16:28:05.492864

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '10eb923bcdc8'
down_revision: Union[str, None] = 'fbab700a17ca'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Add TABLE_ROW to the chunktype enum
    op.execute("ALTER TYPE chunktype ADD VALUE IF NOT EXISTS 'TABLE_ROW'")


def downgrade() -> None:
    # Note: PostgreSQL doesn't support removing enum values
    # This would require recreating the enum type
    pass
