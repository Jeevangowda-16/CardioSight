from datetime import datetime, timedelta, timezone
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_super_admin
from app.auth.security import create_one_time_token, get_password_hash
from app.core.config import settings
from app.database.db import get_db
from app.models import (
    AdminAuditLog,
    DoctorProfile,
    DoctorSetupToken,
    Hospital,
    HospitalPatientRecord,
    PatientRegistrationCode,
    User,
    UserRole,
)
from app.schemas.admin import (
    DoctorAdminSummary,
    DoctorProvisionRequest,
    DoctorProvisioned,
    DoctorSetupLink,
    DoctorStatusUpdate,
    PatientRecordCreate,
    PatientRecordIssued,
    PatientRecordSummary,
)
from app.schemas.hospital import HospitalResponse

router = APIRouter(prefix="/api/admin", tags=["Super Admin"])


def _setup_url(token: str) -> str:
    return (
        f"{settings.FRONTEND_BASE_URL.rstrip('/')}/doctor/setup"
        f"#token={quote(token, safe='')}"
    )


def _doctor_summary(user: User) -> DoctorAdminSummary:
    profile = user.doctor_profile
    return DoctorAdminSummary(
        user_id=user.id,
        full_name=user.full_name,
        email=user.email,
        phone=user.phone,
        specialization=profile.specialization,
        medical_registration_number=profile.medical_registration_number,
        experience_years=profile.experience_years,
        hospital_id=profile.hospital_id,
        is_active=user.is_active,
        setup_pending=user.must_change_password,
        created_at=user.created_at,
    )


def _patient_record_summary(
    record: HospitalPatientRecord,
    code_expires_at: datetime | None,
) -> PatientRecordSummary:
    return PatientRecordSummary(
        id=record.id,
        hospital_id=record.hospital_id,
        record_number=record.record_number,
        full_name=record.full_name,
        contact_email=record.contact_email,
        contact_phone=record.contact_phone,
        age=record.age,
        gender=record.gender,
        linked_to_account=record.user_id is not None,
        registration_code_expires_at=code_expires_at,
        created_at=record.created_at,
    )


def _audit(
    db: Session,
    actor_id: int,
    action: str,
    target_type: str,
    target_id: int,
) -> None:
    db.add(
        AdminAuditLog(
            actor_user_id=actor_id,
            action=action,
            target_type=target_type,
            target_id=target_id,
        )
    )


@router.get("/hospitals", response_model=list[HospitalResponse])
def list_hospitals(
    _: User = Depends(get_current_super_admin),
    db: Session = Depends(get_db),
) -> list[Hospital]:
    return db.query(Hospital).order_by(Hospital.name).all()


@router.post(
    "/patient-records",
    response_model=PatientRecordIssued,
    status_code=status.HTTP_201_CREATED,
)
def create_patient_record(
    record_data: PatientRecordCreate,
    admin: User = Depends(get_current_super_admin),
    db: Session = Depends(get_db),
) -> PatientRecordIssued:
    hospital = db.query(Hospital).filter(Hospital.id == record_data.hospital_id).first()
    if hospital is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Hospital not found.",
        )

    now = datetime.now(timezone.utc)
    record = HospitalPatientRecord(
        hospital_id=hospital.id,
        record_number=record_data.record_number,
        full_name=record_data.full_name,
        contact_email=(
            str(record_data.contact_email).lower()
            if record_data.contact_email
            else None
        ),
        contact_phone=record_data.contact_phone,
        age=record_data.age,
        gender=record_data.gender,
        created_by_user_id=admin.id,
    )
    token, token_hash = create_one_time_token()
    expires_at = now + timedelta(
        hours=settings.PATIENT_REGISTRATION_CODE_TTL_HOURS
    )
    try:
        db.add(record)
        db.flush()
        db.add(
            PatientRegistrationCode(
                patient_record_id=record.id,
                code_hash=token_hash,
                expires_at=expires_at,
                created_by_user_id=admin.id,
            )
        )
        _audit(
            db,
            admin.id,
            "patient_record.created_registration_code.issued",
            "hospital_patient_record",
            record.id,
        )
        db.commit()
        db.refresh(record)
    except IntegrityError as error:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="That hospital record number is already in use.",
        ) from error
    except Exception:
        db.rollback()
        raise

    return PatientRecordIssued(
        **_patient_record_summary(record, expires_at).model_dump(),
        registration_code=token,
    )


@router.get("/patient-records", response_model=list[PatientRecordSummary])
def list_patient_records(
    _: User = Depends(get_current_super_admin),
    db: Session = Depends(get_db),
) -> list[PatientRecordSummary]:
    now = datetime.now(timezone.utc)
    records = (
        db.query(HospitalPatientRecord)
        .order_by(HospitalPatientRecord.created_at.desc())
        .all()
    )
    result: list[PatientRecordSummary] = []
    for record in records:
        code = (
            db.query(PatientRegistrationCode)
            .filter(
                PatientRegistrationCode.patient_record_id == record.id,
                PatientRegistrationCode.used_at.is_(None),
                PatientRegistrationCode.expires_at > now,
            )
            .order_by(PatientRegistrationCode.id.desc())
            .first()
        )
        result.append(
            _patient_record_summary(record, code.expires_at if code else None)
        )
    return result


@router.post(
    "/patient-records/{record_id}/registration-code",
    response_model=PatientRecordIssued,
)
def issue_patient_registration_code(
    record_id: int,
    admin: User = Depends(get_current_super_admin),
    db: Session = Depends(get_db),
) -> PatientRecordIssued:
    record = (
        db.query(HospitalPatientRecord)
        .filter(HospitalPatientRecord.id == record_id)
        .first()
    )
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Hospital patient record not found.",
        )
    if record.user_id is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This hospital patient record is already linked to an account.",
        )

    now = datetime.now(timezone.utc)
    token, token_hash = create_one_time_token()
    expires_at = now + timedelta(
        hours=settings.PATIENT_REGISTRATION_CODE_TTL_HOURS
    )
    try:
        db.query(PatientRegistrationCode).filter(
            PatientRegistrationCode.patient_record_id == record.id,
            PatientRegistrationCode.used_at.is_(None),
        ).update(
            {PatientRegistrationCode.used_at: now},
            synchronize_session=False,
        )
        db.add(
            PatientRegistrationCode(
                patient_record_id=record.id,
                code_hash=token_hash,
                expires_at=expires_at,
                created_by_user_id=admin.id,
            )
        )
        _audit(
            db,
            admin.id,
            "patient_record.registration_code.reissued",
            "hospital_patient_record",
            record.id,
        )
        db.commit()
        db.refresh(record)
    except Exception:
        db.rollback()
        raise

    return PatientRecordIssued(
        **_patient_record_summary(record, expires_at).model_dump(),
        registration_code=token,
    )


@router.post(
    "/doctors",
    response_model=DoctorProvisioned,
    status_code=status.HTTP_201_CREATED,
)
def provision_doctor(
    doctor_data: DoctorProvisionRequest,
    admin: User = Depends(get_current_super_admin),
    db: Session = Depends(get_db),
) -> DoctorProvisioned:
    email = str(doctor_data.email).lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account already exists for that email.",
        )
    if db.query(Hospital).filter(Hospital.id == doctor_data.hospital_id).first() is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Hospital not found.",
        )

    now = datetime.now(timezone.utc)
    token, token_hash = create_one_time_token()
    expires_at = now + timedelta(hours=settings.DOCTOR_SETUP_TOKEN_TTL_HOURS)
    try:
        user = User(
            full_name=doctor_data.full_name,
            email=email,
            phone=doctor_data.phone,
            password_hash=get_password_hash(create_one_time_token()[0]),
            role=UserRole.DOCTOR,
            is_active=True,
            must_change_password=True,
        )
        db.add(user)
        db.flush()
        profile = DoctorProfile(
            user_id=user.id,
            hospital_id=doctor_data.hospital_id,
            specialization=doctor_data.specialization,
            medical_registration_number=doctor_data.medical_registration_number,
            experience_years=doctor_data.experience_years,
        )
        db.add(profile)
        db.add(
            DoctorSetupToken(
                user_id=user.id,
                token_hash=token_hash,
                expires_at=expires_at,
                created_by_user_id=admin.id,
            )
        )
        _audit(db, admin.id, "doctor.account_provisioned", "user", user.id)
        db.commit()
        db.refresh(user)
    except IntegrityError as error:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The doctor account could not be created.",
        ) from error
    except Exception:
        db.rollback()
        raise

    summary = _doctor_summary(user)
    return DoctorProvisioned(
        **summary.model_dump(),
        setup_url=_setup_url(token),
        setup_expires_at=expires_at,
    )


@router.get("/doctors", response_model=list[DoctorAdminSummary])
def list_doctors(
    _: User = Depends(get_current_super_admin),
    db: Session = Depends(get_db),
) -> list[DoctorAdminSummary]:
    doctors = (
        db.query(User)
        .join(DoctorProfile)
        .filter(User.role == UserRole.DOCTOR)
        .order_by(User.created_at.desc())
        .all()
    )
    return [_doctor_summary(doctor) for doctor in doctors]


@router.patch("/doctors/{doctor_id}/status", response_model=DoctorAdminSummary)
def update_doctor_status(
    doctor_id: int,
    status_data: DoctorStatusUpdate,
    admin: User = Depends(get_current_super_admin),
    db: Session = Depends(get_db),
) -> DoctorAdminSummary:
    doctor = (
        db.query(User)
        .filter(User.id == doctor_id, User.role == UserRole.DOCTOR)
        .first()
    )
    if doctor is None or doctor.doctor_profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Doctor account not found.",
        )

    doctor.is_active = status_data.is_active
    if not status_data.is_active:
        doctor.token_version += 1
        db.query(DoctorSetupToken).filter(
            DoctorSetupToken.user_id == doctor.id,
            DoctorSetupToken.used_at.is_(None),
        ).update(
            {DoctorSetupToken.used_at: datetime.now(timezone.utc)},
            synchronize_session=False,
        )
    _audit(
        db,
        admin.id,
        "doctor.account_enabled" if doctor.is_active else "doctor.account_disabled",
        "user",
        doctor.id,
    )
    db.commit()
    db.refresh(doctor)
    return _doctor_summary(doctor)


@router.post(
    "/doctors/{doctor_id}/setup-link",
    response_model=DoctorSetupLink,
)
def issue_doctor_setup_link(
    doctor_id: int,
    admin: User = Depends(get_current_super_admin),
    db: Session = Depends(get_db),
) -> DoctorSetupLink:
    doctor = (
        db.query(User)
        .filter(User.id == doctor_id, User.role == UserRole.DOCTOR)
        .first()
    )
    if doctor is None or doctor.doctor_profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Doctor account not found.",
        )

    now = datetime.now(timezone.utc)
    token, token_hash = create_one_time_token()
    expires_at = now + timedelta(hours=settings.DOCTOR_SETUP_TOKEN_TTL_HOURS)
    try:
        db.query(DoctorSetupToken).filter(
            DoctorSetupToken.user_id == doctor.id,
            DoctorSetupToken.used_at.is_(None),
        ).update(
            {DoctorSetupToken.used_at: now},
            synchronize_session=False,
        )
        doctor.must_change_password = True
        doctor.token_version += 1
        db.add(
            DoctorSetupToken(
                user_id=doctor.id,
                token_hash=token_hash,
                expires_at=expires_at,
                created_by_user_id=admin.id,
            )
        )
        _audit(db, admin.id, "doctor.password_setup_link.issued", "user", doctor.id)
        db.commit()
    except Exception:
        db.rollback()
        raise

    return DoctorSetupLink(setup_url=_setup_url(token), expires_at=expires_at)
