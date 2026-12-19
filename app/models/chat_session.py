import uuid
from sqlalchemy.orm import mapped_column, Mapped
from sqlalchemy import String, Text, DateTime, Integer, func
from app.database import Base


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id:            Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id:       Mapped[str] = mapped_column(String, nullable=False)
    messages_json: Mapped[str] = mapped_column(Text,   nullable=False, default="[]")
    # Migration a06b8d2f4c19. title: the chat's AI title (app/agent/titles.py), first one
    # kept. generation: bumped by each reset; a turn saves only at the one it loaded.
    title:         Mapped[str | None] = mapped_column(Text, nullable=True)
    generation:    Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    created_at                 = mapped_column(DateTime, server_default=func.now())
    updated_at                 = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())
