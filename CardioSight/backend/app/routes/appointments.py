from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from sqlalchemy import and_, or_
from sqlalchemy.exc import IntegrityError
from typing import List
from datetime import date, datetime, time as dt_time
from app.database.db import get_db
from app.models import User, Appointment, AppointmentStatus, Hospital
from app.schemas.appointment import (
    AppointmentCreate,
    AppointmentUpdate,
    AppointmentResponse,
    DashboardStats
)
from app.auth.dependencies import get_current_user, get_current_doctor, get_current_patient

router = APIRouter(prefix="/api/appointments", tags=["Appointments"])


def _find_booked_slot(
    doctor_id: int,
    appointment_date: date,
    appointment_time: dt_time,
    db: Session,
) -> Appointment | None:
    return db.query(Appointment).filter(
        Appointment.doctor_id == doctor_id,
        Appointment.appointment_date == appointment_date,
        Appointment.appointment_time == appointment_time,
        Appointment.status.in_([AppointmentStatus.PENDING, AppointmentStatus.CONFIRMED])
    ).first()


def populate_appointment_details(appointment: Appointment, db: Session) -> AppointmentResponse:
    """Helper to populate appointment response with related data"""
    patient = db.query(User).filter(User.id == appointment.patient_id).first()
    doctor = db.query(User).filter(User.id == appointment.doctor_id).first()
    hospital = db.query(Hospital).filter(Hospital.id == appointment.hospital_id).first()
    
    response = AppointmentResponse.model_validate(appointment)
    response.patient_name = patient.full_name if patient else None
    response.doctor_name = doctor.full_name if doctor else None
    
    if doctor and doctor.doctor_profile:
        response.doctor_specialization = doctor.doctor_profile.specialization
    
    response.hospital_name = hospital.name if hospital else None
    response.has_prescription = appointment.prescription is not None
    
    return response


@router.post("", response_model=AppointmentResponse)
def create_appointment(
    appointment_data: AppointmentCreate,
    current_user: User = Depends(get_current_patient),
    db: Session = Depends(get_db)
):
    """Patient creates an appointment"""
    
    # Validate doctor exists
    doctor = db.query(User).filter(
        User.id == appointment_data.doctor_id,
        User.role == "doctor",
        User.is_active.is_(True),
    ).first()
    
    if not doctor:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Doctor not found"
        )
    if doctor.doctor_profile is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Doctor is not linked to a hospital.",
        )
    
    # Validate date is not in the past
    if appointment_data.appointment_date < date.today():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot book appointments in the past"
        )
    
    # Check if slot is already booked
    existing = _find_booked_slot(
        appointment_data.doctor_id,
        appointment_data.appointment_date,
        appointment_data.appointment_time,
        db,
    )
    
    if existing:
        if existing.patient_id == current_user.id:
            return populate_appointment_details(existing, db)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This time slot is already booked"
        )
    
    # Create appointment
    appointment = Appointment(
        patient_id=current_user.id,
        doctor_id=appointment_data.doctor_id,
        hospital_id=doctor.doctor_profile.hospital_id,
        appointment_date=appointment_data.appointment_date,
        appointment_time=appointment_data.appointment_time,
        reason=appointment_data.reason,
        status=AppointmentStatus.PENDING
    )
    
    db.add(appointment)
    try:
        db.commit()
    except IntegrityError as error:
        db.rollback()
        existing = _find_booked_slot(
            appointment_data.doctor_id,
            appointment_data.appointment_date,
            appointment_data.appointment_time,
            db,
        )
        if existing:
            if existing.patient_id == current_user.id:
                return populate_appointment_details(existing, db)
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This time slot is already booked",
            ) from error
        raise
    db.refresh(appointment)
    
    return populate_appointment_details(appointment, db)


@router.get("/my", response_model=List[AppointmentResponse])
def get_my_appointments(
    current_user: User = Depends(get_current_patient),
    db: Session = Depends(get_db)
):
    """Get patient's appointments"""
    appointments = db.query(Appointment).filter(
        Appointment.patient_id == current_user.id
    ).order_by(Appointment.appointment_date.desc(), Appointment.appointment_time.desc()).all()
    
    return [populate_appointment_details(appt, db) for appt in appointments]


@router.get("/doctor", response_model=List[AppointmentResponse])
def get_doctor_appointments(
    status_filter: str = None,
    current_user: User = Depends(get_current_doctor),
    db: Session = Depends(get_db)
):
    """Get doctor's appointments"""
    query = db.query(Appointment).filter(Appointment.doctor_id == current_user.id)
    
    if status_filter:
        try:
            status_enum = AppointmentStatus(status_filter)
            query = query.filter(Appointment.status == status_enum)
        except ValueError:
            pass
    
    appointments = query.order_by(
        Appointment.appointment_date.desc(),
        Appointment.appointment_time.desc()
    ).all()
    
    return [populate_appointment_details(appt, db) for appt in appointments]


@router.get("/{appointment_id}", response_model=AppointmentResponse)
def get_appointment(
    appointment_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get appointment details"""
    appointment = db.query(Appointment).filter(Appointment.id == appointment_id).first()
    
    if not appointment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Appointment not found"
        )
    
    # Authorization: patient can only see their own, doctor can only see their own
    if current_user.role == "patient" and appointment.patient_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied"
        )
    
    if current_user.role == "doctor" and appointment.doctor_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied"
        )
    
    return populate_appointment_details(appointment, db)


@router.patch("/{appointment_id}/status", response_model=AppointmentResponse)
def update_appointment_status(
    appointment_id: int,
    update_data: AppointmentUpdate,
    current_user: User = Depends(get_current_doctor),
    db: Session = Depends(get_db)
):
    """Doctor updates appointment status"""
    appointment = db.query(Appointment).filter(
        Appointment.id == appointment_id,
        Appointment.doctor_id == current_user.id
    ).first()
    
    if not appointment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Appointment not found"
        )
    
    # Update status
    if update_data.status:
        appointment.status = update_data.status
    
    if update_data.consultation_notes:
        appointment.consultation_notes = update_data.consultation_notes
    
    db.commit()
    db.refresh(appointment)
    
    return populate_appointment_details(appointment, db)


@router.patch("/{appointment_id}/notes", response_model=AppointmentResponse)
def update_consultation_notes(
    appointment_id: int,
    update_data: AppointmentUpdate,
    current_user: User = Depends(get_current_doctor),
    db: Session = Depends(get_db)
):
    """Doctor adds consultation notes"""
    appointment = db.query(Appointment).filter(
        Appointment.id == appointment_id,
        Appointment.doctor_id == current_user.id
    ).first()
    
    if not appointment:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Appointment not found"
        )
    
    if update_data.consultation_notes:
        appointment.consultation_notes = update_data.consultation_notes
    
    db.commit()
    db.refresh(appointment)
    
    return populate_appointment_details(appointment, db)
