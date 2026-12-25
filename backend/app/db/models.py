from sqlalchemy import Column, Integer, String, Text, ForeignKey, Boolean, DateTime
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON
from datetime import datetime
from .session import Base

class CaseScenario(Base):
    __tablename__ = "case_scenarios"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    title: Mapped[str] = mapped_column(String(200))
    case_type: Mapped[str] = mapped_column(String(50))
    style: Mapped[str] = mapped_column(String(50), default="neutral")
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    characters: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    dialogues: Mapped[list["Dialogue"]] = relationship(back_populates="scenario", cascade="all, delete-orphan")

class Dialogue(Base):
    __tablename__ = "dialogues"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    scenario_id: Mapped[int] = mapped_column(ForeignKey("case_scenarios.id", ondelete="CASCADE"))
    status: Mapped[str] = mapped_column(String(20), default="draft")
    meta: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    scenario: Mapped["CaseScenario"] = relationship(back_populates="dialogues")
    messages: Mapped[list["Message"]] = relationship(back_populates="dialogue", cascade="all, delete-orphan")

class Message(Base):
    __tablename__ = "messages"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dialogue_id: Mapped[int] = mapped_column(ForeignKey("dialogues.id", ondelete="CASCADE"))
    speaker: Mapped[str] = mapped_column(String(50))      # "user" / "assistant"
    turn_index: Mapped[int] = mapped_column(Integer, default=0)
    content: Mapped[str] = mapped_column(String)
    meta: Mapped[dict] = mapped_column(JSON, default=dict)
    moderated: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    dialogue: Mapped["Dialogue"] = relationship(back_populates="messages")
