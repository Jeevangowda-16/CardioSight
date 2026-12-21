from pydantic import BaseModel
from typing import Optional
from datetime import date, time, datetime
from app.models.appointment import AppointmentStatus


class AppointmentCreate(BaseModel):
    doctor_id: int
    hospital_id: int
    appointment_date: date
    appointment_time: time
    reason: Optional[str] = None


class AppointmentUpdate(BaseModel):
    status: Optional[AppointmentStatus] = None
    consultation_notes: Optional[str] = None


class AppointmentResponse(BaseModel):
    id: int
    patient_id: int
    doctor_id: int
    hospital_id: int
    appointment_date: date
    appointment_time: time
    status: AppointmentStatus
    reason: Optional[str]
    consultation_notes: Optional[str]
    created_at: datetime
    
    # Additional fields populated from relationships
    patient_name: Optional[str] = None
    doctor_name: Optional[str] = None
    doctor_specialization: Optional[str] = None
    hospital_name: Optional[str] = None
    has_prescription: bool = False
    
    model_config = {"from_attributes": True}


class DashboardStats(BaseModel):
    total_appointments: int
    today_appointments: int
    pending_appointments: int
    confirmed_appointments: int
    completed_appointments: int
    upcoming_appointments: int
