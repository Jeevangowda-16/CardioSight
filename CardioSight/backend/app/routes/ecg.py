from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_doctor
from app.database.db import get_db
from app.models import ECGAnalysis, User
from app.schemas.ecg import ECGAnalysisResponse


router = APIRouter(prefix="/api/ecg", tags=["ECG Analysis"])


@router.post("/analyze", status_code=status.HTTP_410_GONE)
async def legacy_analyze_ecg(
    _: User = Depends(get_current_doctor),
) -> None:
    raise HTTPException(
        status_code=status.HTTP_410_GONE,
        detail="Use POST /api/inference/ecg for verified six-condition ECG inference.",
    )


@router.get("/history", response_model=List[ECGAnalysisResponse])
def get_ecg_history(
    current_user: User = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> list[ECGAnalysisResponse]:
    analyses = (
        db.query(ECGAnalysis)
        .filter(ECGAnalysis.doctor_id == current_user.id)
        .order_by(ECGAnalysis.created_at.desc())
        .all()
    )
    result = []
    for analysis in analyses:
        response = ECGAnalysisResponse.model_validate(analysis)
        response.doctor_name = current_user.full_name
        result.append(response)
    return result


@router.get("/history/{analysis_id}", response_model=ECGAnalysisResponse)
def get_ecg_analysis(
    analysis_id: int,
    current_user: User = Depends(get_current_doctor),
    db: Session = Depends(get_db),
) -> ECGAnalysisResponse:
    analysis = (
        db.query(ECGAnalysis)
        .filter(
            ECGAnalysis.id == analysis_id,
            ECGAnalysis.doctor_id == current_user.id,
        )
        .first()
    )
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    response = ECGAnalysisResponse.model_validate(analysis)
    response.doctor_name = current_user.full_name
    return response
