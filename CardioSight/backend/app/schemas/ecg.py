from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class ECGAnalysisResult(BaseModel):
    prob_1davb: float
    prob_rbbb: float
    prob_lbbb: float
    prob_af: float
    prob_st: float
    threshold: float = 0.5
    model_version: str
    inference_duration_ms: float


class ECGAnalysisResponse(ECGAnalysisResult):
    id: int
    doctor_id: int
    patient_reference: Optional[str]
    file_name: Optional[str]
    file_size: Optional[int]
    created_at: datetime
    doctor_name: Optional[str] = None
    
    model_config = {"from_attributes": True}


class ECGConditionResult(BaseModel):
    condition: str
    abbreviation: str
    probability: float
    threshold: float
    positive: bool
