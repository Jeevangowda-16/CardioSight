import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


LOCAL_APP_DATA = Path(
    os.environ.get(
        "LOCALAPPDATA",
        str(Path.home() / "AppData" / "Local"),
    )
)


class Settings(BaseSettings):
    DATABASE_URL: str = "sqlite:///./cardiosight.db"
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440
    PATIENT_REGISTRATION_CODE_TTL_HOURS: int = Field(default=168, ge=1, le=720)
    DOCTOR_SETUP_TOKEN_TTL_HOURS: int = Field(default=24, ge=1, le=168)
    FRONTEND_BASE_URL: str = "http://localhost:5173"
    ECG_MODEL_PATH: str = "../models/pretrained_ecg_model.hdf5"
    MODEL_VERSION: str = "1.0.0"
    ECG_PYTHON_PATH: Path = (
        LOCAL_APP_DATA / "CardioOraculum" / "ecg-venv" / "Scripts" / "python.exe"
    )
    TORCH_PYTHON_PATH: Path = (
        LOCAL_APP_DATA / "CardioOraculum" / "pulse-venv" / "Scripts" / "python.exe"
    )
    CARDIOGUIDE_API_BASE_URL: str = "http://127.0.0.1:8001"
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
