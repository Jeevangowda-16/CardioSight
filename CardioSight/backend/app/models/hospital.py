from sqlalchemy import Column, Integer, String, Text
from sqlalchemy.orm import relationship
from app.database.db import Base


class Hospital(Base):
    __tablename__ = "hospitals"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    address = Column(String)
    city = Column(String)
    description = Column(Text)
    
    # Relationships
    doctors = relationship("DoctorProfile", back_populates="hospital")
    appointments = relationship("Appointment", back_populates="hospital")
