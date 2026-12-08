from sqlalchemy import String, Integer, ForeignKey, DateTime, Float, JSON
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func
from datetime import datetime
from app.db.database import Base

class Interview(Base):
    __tablename__ = "interviews"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    job_id: Mapped[int] = mapped_column(ForeignKey("job_descriptions.id", ondelete="SET NULL"), nullable=True)
    status: Mapped[str] = mapped_column(String(50), default="in_progress") # in_progress, completed
    overall_score: Mapped[float] = mapped_column(Float, nullable=True)
    
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    user = relationship("User", back_populates="interviews")
    answers = relationship("Answer", back_populates="interview")

class Answer(Base):
    __tablename__ = "answers"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    interview_id: Mapped[int] = mapped_column(ForeignKey("interviews.id", ondelete="CASCADE"))
    question_text: Mapped[str] = mapped_column(String(1000), nullable=False)
    video_path: Mapped[str] = mapped_column(String(500), nullable=True)
    audio_path: Mapped[str] = mapped_column(String(500), nullable=True)
    transcript: Mapped[str] = mapped_column(String, nullable=True)
    
    # Unified Analysis JSON storing NLP, CV, and Speech metrics
    analysis_results: Mapped[dict] = mapped_column(JSON, nullable=True)
    feedback: Mapped[dict] = mapped_column(JSON, nullable=True)
    evaluation_status: Mapped[str] = mapped_column(String(50), default="queued", nullable=True) # queued, processing, completed, partial, failed

    interview = relationship("Interview", back_populates="answers")
    