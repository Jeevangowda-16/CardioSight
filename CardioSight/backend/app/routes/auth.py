from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_user
from app.auth.security import (
    create_access_token,
    get_password_hash,
    hash_one_time_token,
    verify_password,
)
from app.database.db import get_db
from app.models import (
    AdminAuditLog,
    DoctorSetupToken,
    HospitalPatientRecord,
    PatientProfile,
    PatientRegistrationCode,
    User,
    UserRole,
)
from app.schemas.user import (
    DoctorSetupRequest,
    PatientRegister,
    Token,
    UserLogin,
    UserWithProfileResponse,
)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


def _token_for_user(user: User) -> Token:
    access_token = create_access_token(
        data={
            "sub": str(user.id),
            "role": user.role.value,
            "tv": user.token_version,
        }
    )
    return Token(
        access_token=access_token,
        token_type="bearer",
        role=user.role,
        user_id=user.id,
        full_name=user.full_name,
    )


@router.post("/register/doctor", status_code=status.HTTP_403_FORBIDDEN)
def register_doctor() -> None:
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Doctor accounts must be provisioned by a hospital administrator.",
    )


@router.post("/register/patient", response_model=Token)
def register_patient(
    patient_data: PatientRegister,
    db: Session = Depends(get_db),
) -> Token:
    email = str(patient_data.email).lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account already exists for that email.",
        )

    now = datetime.now(timezone.utc)
    registration_code = (
        db.query(PatientRegistrationCode)
        .filter(
            PatientRegistrationCode.code_hash
            == hash_one_time_token(patient_data.registration_code),
            PatientRegistrationCode.used_at.is_(None),
            PatientRegistrationCode.expires_at > now,
        )
        .first()
    )
    if registration_code is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Registration code is invalid, expired, or already used.",
        )

    patient_record = (
        db.query(HospitalPatientRecord)
        .filter(
            HospitalPatientRecord.id == registration_code.patient_record_id,
            HospitalPatientRecord.user_id.is_(None),
        )
        .first()
    )
    if patient_record is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Registration code is invalid, expired, or already used.",
        )

    consumed = (
        db.query(PatientRegistrationCode)
        .filter(
            PatientRegistrationCode.id == registration_code.id,
            PatientRegistrationCode.used_at.is_(None),
            PatientRegistrationCode.expires_at > now,
        )
        .update(
            {PatientRegistrationCode.used_at: now},
            synchronize_session=False,
        )
    )
    if consumed != 1:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Registration code is invalid, expired, or already used.",
        )

    try:
        user = User(
            full_name=patient_record.full_name,
            email=email,
            password_hash=get_password_hash(patient_data.password),
            role=UserRole.PATIENT,
            phone=patient_data.phone or patient_record.contact_phone,
            is_active=True,
        )
        db.add(user)
        db.flush()
        patient_record.user_id = user.id
        db.add(
            PatientProfile(
                user_id=user.id,
                age=patient_record.age,
                gender=patient_record.gender,
            )
        )
        db.add(
            AdminAuditLog(
                actor_user_id=user.id,
                action="patient.registration_completed",
                target_type="hospital_patient_record",
                target_id=patient_record.id,
            )
        )
        db.commit()
        db.refresh(user)
    except IntegrityError as error:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The account could not be linked. Check the email and hospital record.",
        ) from error
    except Exception:
        db.rollback()
        raise

    return _token_for_user(user)


@router.post("/doctor/setup")
def complete_doctor_setup(
    setup_data: DoctorSetupRequest,
    db: Session = Depends(get_db),
) -> dict[str, str]:
    now = datetime.now(timezone.utc)
    setup_token = (
        db.query(DoctorSetupToken)
        .filter(
            DoctorSetupToken.token_hash
            == hash_one_time_token(setup_data.setup_token),
            DoctorSetupToken.used_at.is_(None),
            DoctorSetupToken.expires_at > now,
        )
        .first()
    )
    if setup_token is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Setup link is invalid, expired, or already used.",
        )

    doctor = (
        db.query(User)
        .filter(User.id == setup_token.user_id, User.role == UserRole.DOCTOR)
        .first()
    )
    if doctor is None or not doctor.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Setup link is invalid, expired, or already used.",
        )

    consumed = (
        db.query(DoctorSetupToken)
        .filter(
            DoctorSetupToken.id == setup_token.id,
            DoctorSetupToken.used_at.is_(None),
            DoctorSetupToken.expires_at > now,
        )
        .update({DoctorSetupToken.used_at: now}, synchronize_session=False)
    )
    if consumed != 1:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Setup link is invalid, expired, or already used.",
        )

    try:
        doctor.password_hash = get_password_hash(setup_data.new_password)
        doctor.must_change_password = False
        doctor.token_version += 1
        db.add(
            AdminAuditLog(
                actor_user_id=doctor.id,
                action="doctor.password_setup_completed",
                target_type="user",
                target_id=doctor.id,
            )
        )
        db.commit()
    except Exception:
        db.rollback()
        raise

    return {"message": "Password set. You can now sign in."}


@router.post("/login", response_model=Token)
def login(credentials: UserLogin, db: Session = Depends(get_db)) -> Token:
    email = str(credentials.email).lower()
    user = db.query(User).filter(User.email == email).first()

    if user is None or not verify_password(credentials.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This account is disabled. Contact the hospital administrator.",
        )
    if user.must_change_password:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Complete password setup using your hospital-issued link.",
        )

    return _token_for_user(user)


@router.get("/me", response_model=UserWithProfileResponse)
def get_current_user_info(
    current_user: User = Depends(get_current_user),
) -> User:
    return current_user
