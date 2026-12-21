from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import List
from datetime import date, datetime, timedelta, time as dt_time
from app.database.db import get_db
from app.models import User, DoctorProfile, Appointment, AppointmentStatus
from app.schemas.doctor import DoctorListResponse, DoctorAvailability, TimeSlot
import pytz

router = APIRouter(prefix="/api/doctors", tags=["Doctors"])

# Time slots
TIME_SLOTS = [
    "09:00", "09:30", "10:00", "10:30", "11:00", "11:30",
    "14:00", "14:30", "15:00", "15:30", "16:00", "16:30"
]

# Day mapping
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@router.get("", response_model=List[DoctorListResponse])
def list_doctors(db: Session = Depends(get_db)):
    """Get all doctors at CardioSight Medical Centre"""
    doctors = (
        db.query(User)
        .join(DoctorProfile)
        .filter(User.role == "doctor", User.is_active.is_(True))
        .all()
    )
    
    result = []
    for doctor in doctors:
        profile = doctor.doctor_profile
        hospital = profile.hospital
        result.append(DoctorListResponse(
            id=doctor.id,
            full_name=doctor.full_name,
            specialization=profile.specialization,
            experience_years=profile.experience_years,
            working_days=profile.working_days,
            profile_description=profile.profile_description,
            hospital_name=hospital.name,
            hospital_id=profile.hospital_id,
        ))
    
    return result


@router.get("/{doctor_id}", response_model=DoctorListResponse)
def get_doctor(doctor_id: int, db: Session = Depends(get_db)):
    """Get doctor details"""
    doctor = db.query(User).filter(
        User.id == doctor_id,
        User.role == "doctor",
        User.is_active.is_(True),
    ).first()
    
    if not doctor:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Doctor not found"
        )
    
    profile = doctor.doctor_profile
    hospital = profile.hospital
    
    return DoctorListResponse(
        id=doctor.id,
        full_name=doctor.full_name,
        specialization=profile.specialization,
        experience_years=profile.experience_years,
        working_days=profile.working_days,
        profile_description=profile.profile_description,
        hospital_name=hospital.name,
        hospital_id=profile.hospital_id,
    )


@router.get("/{doctor_id}/availability")
def get_doctor_availability(
    doctor_id: int,
    date_str: str,
    db: Session = Depends(get_db)
):
    """Get doctor availability for a specific date"""
    doctor = db.query(User).filter(
        User.id == doctor_id,
        User.role == "doctor",
        User.is_active.is_(True),
    ).first()
    
    if not doctor:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Doctor not found"
        )
    
    # Parse date
    try:
        appointment_date = datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid date format. Use YYYY-MM-DD"
        )
    
    # Check if date is in the past
    today = date.today()
    if appointment_date < today:
        return DoctorAvailability(
            doctor_id=doctor_id,
            date=appointment_date,
            slots=[]
        )
    
    # Get doctor's working days
    profile = doctor.doctor_profile
    working_days = profile.working_days.split(",") if profile.working_days else []
    
    # Get day name
    day_name = DAY_NAMES[appointment_date.weekday()]
    
    # If not a working day, return empty slots
    if day_name not in working_days:
        return DoctorAvailability(
            doctor_id=doctor_id,
            date=appointment_date,
            slots=[]
        )
    
    # Get existing appointments for this doctor on this date
    existing_appointments = db.query(Appointment).filter(
        Appointment.doctor_id == doctor_id,
        Appointment.appointment_date == appointment_date,
        Appointment.status.in_([AppointmentStatus.PENDING, AppointmentStatus.CONFIRMED])
    ).all()
    
    booked_times = {appt.appointment_time.strftime("%H:%M") for appt in existing_appointments}
    
    # For today, filter out past time slots
    ist = pytz.timezone('Asia/Kolkata')
    now = datetime.now(ist)
    current_time = now.time() if appointment_date == today else dt_time(0, 0)
    
    slots = []
    for slot_time_str in TIME_SLOTS:
        slot_time = datetime.strptime(slot_time_str, "%H:%M").time()
        
        # Skip past time slots for today
        if appointment_date == today and slot_time <= current_time:
            continue
        
        slots.append(TimeSlot(
            time=slot_time_str,
            available=slot_time_str not in booked_times
        ))
    
    return DoctorAvailability(
        doctor_id=doctor_id,
        date=appointment_date,
        slots=slots
    )
