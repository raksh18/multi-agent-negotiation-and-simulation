from datetime import datetime, timezone

from sqlalchemy import DateTime, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class NegotiationSession(Base):
    __tablename__ = "negotiation_sessions"

    negotiation_id: Mapped[str] = mapped_column(
        String(36), primary_key=True
    )
    scenario: Mapped[str] = mapped_column(String(255), nullable=False)
    mode: Mapped[str] = mapped_column(String(50), nullable=False)
    status: Mapped[str] = mapped_column(
        String(50), nullable=False, default="active"
    )
    current_round: Mapped[int] = mapped_column(nullable=False)
    max_rounds: Mapped[int] = mapped_column(nullable=False)
    session_data: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

class VendorPricingSession(Base):
    __tablename__ = "vendor_pricing_sessions"

    pricing_session_id: Mapped[str] = mapped_column(
        String(36), primary_key=True
    )
    session_data: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )