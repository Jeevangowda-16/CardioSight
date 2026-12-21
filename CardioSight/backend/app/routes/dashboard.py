from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func
from datetime import date
from app.database.db import get_db
from app.models import User, Appointment, AppointmentStatus
from app.schemas.appointment import DashboardStats
from app.auth.dependencies import get_current_user

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("/doctor", response_model=DashboardStats)
def get_doctor_dashboard(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get doctor dashboard statistics"""
    if current_user.role != "doctor":
        return DashboardStats(
            total_appointments=0,
            today_appointments=0,
            pending_appointments=0,
            confirmed_appointments=0,
            completed_appointments=0,
            upcoming_appointments=0
        )
    
    today = date.today()
    
    # Total appointments
    total = db.query(func.count(Appointment.id)).filter(
        Appointment.doctor_id == current_user.id
    ).scalar()
    
    # Today's appointments
    today_count = db.query(func.count(Appointment.id)).filter(
        Appointment.doctor_id == current_user.id,
        Appointment.appointment_date == today
    ).scalar()
    
    # Pending appointments
    pending = db.query(func.count(Appointment.id)).filter(
        Appointment.doctor_id == current_user.id,
        Appointment.status == AppointmentStatus.PENDING
    ).scalar()
    
    # Confirmed appointments
    confirmed = db.query(func.count(Appointment.id)).filter(
        Appointment.doctor_id == current_user.id,
        Appointment.status == AppointmentStatus.CONFIRMED
    ).scalar()
    
    # Completed appointments
    completed = db.query(func.count(Appointment.id)).filter(
        Appointment.doctor_id == current_user.id,
        Appointment.status == AppointmentStatus.COMPLETED
    ).scalar()
    
    # Upcoming appointments (future confirmed)
    upcoming = db.query(func.count(Appointment.id)).filter(
        Appointment.doctor_id == current_user.id,
        Appointment.status == AppointmentStatus.CONFIRMED,
        Appointment.appointment_date >= today
    ).scalar()
    
    return DashboardStats(
        total_appointments=total or 0,
        today_appointments=today_count or 0,
        pending_appointments=pending or 0,
        confirmed_appointments=confirmed or 0,
        completed_appointments=completed or 0,
        upcoming_appointments=upcoming or 0
    )


@router.get("/patient", response_model=DashboardStats)
def get_patient_dashboard(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get patient dashboard statistics"""
    if current_user.role != "patient":
        return DashboardStats(
            total_appointments=0,
            today_appointments=0,
            pending_appointments=0,
            confirmed_appointments=0,
            completed_appointments=0,
            upcoming_appointments=0
        )
    
    today = date.today()
    
    # Total appointments
    total = db.query(func.count(Appointment.id)).filter(
        Appointment.patient_id == current_user.id
    ).scalar()
    
    # Today's appointments
    today_count = db.query(func.count(Appointment.id)).filter(
        Appointment.patient_id == current_user.id,
        Appointment.appointment_date == today
    ).scalar()
    
    # Pending appointments
    pending = db.query(func.count(Appointment.id)).filter(
        Appointment.patient_id == current_user.id,
        Appointment.status == AppointmentStatus.PENDING
    ).scalar()
    
    # Confirmed appointments
    confirmed = db.query(func.count(Appointment.id)).filter(
        Appointment.patient_id == current_user.id,
        Appointment.status == AppointmentStatus.CONFIRMED
    ).scalar()
    
    # Completed appointments
    completed = db.query(func.count(Appointment.id)).filter(
        Appointment.patient_id == current_user.id,
        Appointment.status == AppointmentStatus.COMPLETED
    ).scalar()
    
    # Upcoming appointments (future confirmed or pending)
    upcoming = db.query(func.count(Appointment.id)).filter(
        Appointment.patient_id == current_user.id,
        Appointment.status.in_([AppointmentStatus.CONFIRMED, AppointmentStatus.PENDING]),
        Appointment.appointment_date >= today
    ).scalar()
    
    return DashboardStats(
        total_appointments=total or 0,
        today_appointments=today_count or 0,
        pending_appointments=pending or 0,
        confirmed_appointments=confirmed or 0,
        completed_appointments=completed or 0,
        upcoming_appointments=upcoming or 0
    )
