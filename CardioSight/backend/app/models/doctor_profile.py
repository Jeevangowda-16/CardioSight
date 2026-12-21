from sqlalchemy import Column, Integer, String, Text, ForeignKey
from sqlalchemy.orm import relationship
from app.database.db import Base


class DoctorProfile(Base):
    __tablename__ = "doctor_profiles"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), unique=True, nullable=False)
    hospital_id = Column(Integer, ForeignKey("hospitals.id"), nullable=False)
    specialization = Column(String, nullable=False)
    medical_registration_number = Column(String)  # Optional, demo only
    experience_years = Column(Integer)
    working_days = Column(String)  # Comma-separated days: "Monday,Wednesday,Friday"
    profile_description = Column(Text)
    
    # Relationships
    user = relationship("User", back_populates="doctor_profile")
    hospital = relationship("Hospital", back_populates="doctors")
