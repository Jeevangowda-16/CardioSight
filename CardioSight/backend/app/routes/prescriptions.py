import json

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_doctor, get_current_patient
from app.database.db import get_db
from app.models import (
    Appointment,
    AppointmentStatus,
    Prescription,
    PrescriptionMedication,
    User,
)
from app.routes.cardioguide import _proxy_request
from app.schemas.prescription import PrescriptionCreate, PrescriptionResponse
from app.services.prescription_pdf import build_safety_instructions_pdf

router = APIRouter(prefix="/api/appointments", tags=["Prescriptions"])


@router.post(
    "/{appointment_id}/prescription",
    response_model=PrescriptionResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_prescription(
    appointment_id: int,
    prescription_data: PrescriptionCreate,
    current_user: User = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> Prescription:
    appointment = (
        db.query(Appointment)
        .filter(
            Appointment.id == appointment_id,
            Appointment.doctor_id == current_user.id,
        )
        .first()
    )
    if appointment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Appointment not found.",
        )
    if appointment.status not in {
        AppointmentStatus.CONFIRMED,
        AppointmentStatus.COMPLETED,
    }:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A prescription can be written only for a confirmed or completed appointment.",
        )
    if appointment.prescription is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A prescription already exists for this appointment.",
        )

    prescription = Prescription(
        appointment_id=appointment.id,
        doctor_id=current_user.id,
        patient_id=appointment.patient_id,
        status="prescribed",
        medications_json=json.dumps(
            [
                medication.model_dump()
                for medication in prescription_data.medications
            ]
        ),
        patient_context_json=json.dumps(
            prescription_data.patient_context.model_dump(exclude_none=True)
        ),
        notes=prescription_data.notes,
        medications=[
            PrescriptionMedication(**medication.model_dump())
            for medication in prescription_data.medications
        ],
    )
    try:
        db.add(prescription)
        db.commit()
        db.refresh(prescription)
    except IntegrityError as error:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A prescription already exists for this appointment.",
        ) from error
    except Exception:
        db.rollback()
        raise
    return prescription


@router.get("/{appointment_id}/safety-instructions.pdf")
async def download_safety_instructions(
    appointment_id: int,
    current_user: User = Depends(get_current_patient),
    db: Session = Depends(get_db),
) -> Response:
    appointment = (
        db.query(Appointment)
        .filter(
            Appointment.id == appointment_id,
            Appointment.patient_id == current_user.id,
        )
        .first()
    )
    if appointment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Appointment not found.",
        )
    prescription = appointment.prescription
    if prescription is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No prescription is available for this appointment.",
        )

    upstream = await run_in_threadpool(
        _proxy_request,
        "/safety-instructions",
        {
            "drug_names": [
                medication.drug_name for medication in prescription.medications
            ]
        },
    )
    if upstream.status_code != status.HTTP_200_OK:
        return upstream

    try:
        retrieval_result = json.loads(upstream.body)
    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="CardioGuide returned an invalid label-retrieval response.",
        ) from error
    if not isinstance(retrieval_result, dict) or not isinstance(
        retrieval_result.get("items"), list
    ):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="CardioGuide returned an invalid label-retrieval response.",
        )

    pdf_content = build_safety_instructions_pdf(
        prescription,
        retrieval_result["items"],
    )
    return Response(
        content=pdf_content,
        media_type="application/pdf",
        headers={
            "Content-Disposition": (
                f'attachment; filename="cardioguide-safety-{appointment.id}.pdf"'
            )
        },
    )
