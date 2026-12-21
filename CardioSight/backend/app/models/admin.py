from sqlalchemy import (
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.database.db import Base


class HospitalPatientRecord(Base):
    __tablename__ = "hospital_patient_records"
    __table_args__ = (
        UniqueConstraint(
            "hospital_id",
            "record_number",
            name="unique_hospital_patient_record_number",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)
    hospital_id = Column(Integer, ForeignKey("hospitals.id"), nullable=False)
    record_number = Column(String, nullable=False)
    full_name = Column(String, nullable=False)
    contact_email = Column(String)
    contact_phone = Column(String)
    age = Column(Integer)
    gender = Column(String)
    user_id = Column(Integer, ForeignKey("users.id"), unique=True)
    created_by_user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    hospital = relationship("Hospital")
    user = relationship("User", foreign_keys=[user_id])
    created_by = relationship("User", foreign_keys=[created_by_user_id])
    registration_codes = relationship(
        "PatientRegistrationCode",
        back_populates="patient_record",
        cascade="all, delete-orphan",
    )


class PatientRegistrationCode(Base):
    __tablename__ = "patient_registration_codes"

    id = Column(Integer, primary_key=True, index=True)
    patient_record_id = Column(
        Integer, ForeignKey("hospital_patient_records.id"), nullable=False
    )
    code_hash = Column(String(64), nullable=False, unique=True, index=True)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    used_at = Column(DateTime(timezone=True))
    created_by_user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    patient_record = relationship(
        "HospitalPatientRecord", back_populates="registration_codes"
    )
    created_by = relationship("User")


class DoctorSetupToken(Base):
    __tablename__ = "doctor_setup_tokens"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    token_hash = Column(String(64), nullable=False, unique=True, index=True)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    used_at = Column(DateTime(timezone=True))
    created_by_user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    user = relationship("User", foreign_keys=[user_id])
    created_by = relationship("User", foreign_keys=[created_by_user_id])


class AdminAuditLog(Base):
    __tablename__ = "admin_audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    actor_user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    action = Column(String(100), nullable=False)
    target_type = Column(String(100), nullable=False)
    target_id = Column(Integer)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    actor = relationship("User")
