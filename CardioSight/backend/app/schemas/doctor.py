from pydantic import BaseModel
from typing import Optional, List
from datetime import date


class DoctorListResponse(BaseModel):
    id: int
    full_name: str
    specialization: str
    experience_years: Optional[int]
    working_days: Optional[str]
    profile_description: Optional[str]
    hospital_name: str
    hospital_id: int
    
    model_config = {"from_attributes": True}


class TimeSlot(BaseModel):
    time: str
    available: bool


class DoctorAvailability(BaseModel):
    doctor_id: int
    date: date
    slots: List[TimeSlot]
