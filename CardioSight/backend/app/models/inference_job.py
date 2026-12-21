from sqlalchemy import Column, DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.database.db import Base


class InferenceJob(Base):
    __tablename__ = "inference_jobs"
    __table_args__ = (
        Index("ix_inference_jobs_doctor_created", "doctor_id", "created_at"),
    )

    id = Column(String(36), primary_key=True)
    doctor_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    model_key = Column(String(32), nullable=False, index=True)
    status = Column(String(16), nullable=False, default="queued", index=True)
    patient_reference = Column(String(120))
    input_name = Column(String(64), nullable=False)
    result_json = Column(Text)
    error_message = Column(Text)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    started_at = Column(DateTime(timezone=True))
    completed_at = Column(DateTime(timezone=True))

    doctor = relationship("User", back_populates="inference_jobs")
