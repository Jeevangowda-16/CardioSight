from sqlalchemy import Column, Integer, String, Float, Text, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database.db import Base


class ECGAnalysis(Base):
    __tablename__ = "ecg_analyses"
    
    id = Column(Integer, primary_key=True, index=True)
    doctor_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    patient_reference = Column(String)  # Optional patient identifier
    file_name = Column(String)
    file_size = Column(Integer)
    
    # Five output probabilities (SB removed due to low recall ~25%)
    prob_1davb = Column(Float, nullable=False)  # First-degree AV block
    prob_rbbb = Column(Float, nullable=False)   # Right bundle branch block
    prob_lbbb = Column(Float, nullable=False)   # Left bundle branch block
    prob_af = Column(Float, nullable=False)     # Atrial fibrillation
    prob_st = Column(Float, nullable=False)     # Sinus tachycardia
    
    threshold = Column(Float, default=0.5)
    model_version = Column(String)
    inference_duration_ms = Column(Float)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    doctor = relationship("User", back_populates="ecg_analyses")
