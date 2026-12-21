from sqlalchemy import Boolean, Column, Integer, String, DateTime, Enum as SQLEnum
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database.db import Base
import enum


class UserRole(str, enum.Enum):
    SUPER_ADMIN = "super_admin"
    DOCTOR = "doctor"
    PATIENT = "patient"


class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=False)
    role = Column(SQLEnum(UserRole), nullable=False)
    is_active = Column(Boolean, nullable=False, default=True, server_default="1")
    must_change_password = Column(
        Boolean, nullable=False, default=False, server_default="0"
    )
    token_version = Column(Integer, nullable=False, default=0, server_default="0")
    phone = Column(String)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    doctor_profile = relationship("DoctorProfile", back_populates="user", uselist=False)
    patient_profile = relationship("PatientProfile", back_populates="user", uselist=False)
    
    # For doctors
    doctor_appointments = relationship("Appointment", foreign_keys="Appointment.doctor_id", back_populates="doctor")
    ecg_analyses = relationship("ECGAnalysis", back_populates="doctor")
    inference_jobs = relationship("InferenceJob", back_populates="doctor")
    
    # For patients
    patient_appointments = relationship("Appointment", foreign_keys="Appointment.patient_id", back_populates="patient")
