"""add source-support and judge signals to scans

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-24 23:00:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = '0004'
down_revision: Union[str, None] = '0003'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table('scans', schema=None) as batch_op:
        batch_op.add_column(sa.Column('judge_label', sa.String(length=100), nullable=True))

    with op.batch_alter_table('scan_results', schema=None) as batch_op:
        batch_op.add_column(sa.Column('support_verdict', sa.String(length=20), nullable=True))
        batch_op.add_column(sa.Column('judge_verdict', sa.String(length=10), nullable=True))
        batch_op.add_column(sa.Column('judge_simulated', sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column('judge_manipulation_suspected', sa.Boolean(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table('scan_results', schema=None) as batch_op:
        batch_op.drop_column('judge_manipulation_suspected')
        batch_op.drop_column('judge_simulated')
        batch_op.drop_column('judge_verdict')
        batch_op.drop_column('support_verdict')

    with op.batch_alter_table('scans', schema=None) as batch_op:
        batch_op.drop_column('judge_label')
