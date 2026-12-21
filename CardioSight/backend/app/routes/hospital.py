from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from typing import List
from app.database.db import get_db
from app.models import Hospital
from app.schemas.hospital import HospitalResponse

router = APIRouter(prefix="/api/hospital", tags=["Hospital"])


@router.get("", response_model=HospitalResponse)
def get_hospital(db: Session = Depends(get_db)):
    """Get the CardioSight Medical Centre hospital"""
    hospital = db.query(Hospital).first()
    return hospital
