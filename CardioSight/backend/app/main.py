import asyncio
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.ml.pipeline_runner import MODEL_SPECS, recover_interrupted_jobs
from app.routes import (
    admin,
    appointments,
    auth,
    cardioguide,
    dashboard,
    doctors,
    ecg,
    hospital,
    inference,
    prescriptions,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="CardioSight API",
    description="Cardiac decision-support, model inference, and care coordination.",
    version="2.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(auth.router)
app.include_router(admin.router)
app.include_router(hospital.router)
app.include_router(doctors.router)
app.include_router(appointments.router)
app.include_router(ecg.router)
app.include_router(dashboard.router)
app.include_router(inference.router)
app.include_router(cardioguide.router)
app.include_router(prescriptions.router)


@app.on_event("startup")
async def startup_event():
    logger.info("Starting CardioSight API...")
    app.state.inference_semaphore = asyncio.Semaphore(1)
    app.state.inference_tasks = set()
    recovered_jobs = recover_interrupted_jobs()
    logger.info(
        "Inference runners configured for on-demand execution: %s",
        ", ".join(MODEL_SPECS),
    )
    if recovered_jobs:
        logger.warning("Marked %s interrupted inference job(s) as failed.", recovered_jobs)


@app.get("/")
def root():
    return {
        "message": "CardioSight API",
        "version": "2.0.0",
        "hospital": "CardioSight Medical Centre, Bengaluru, Karnataka, India",
        "model_execution": "isolated subprocesses; one job at a time",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "models_loaded_on_demand": True,
        "configured_models": list(MODEL_SPECS),
    }
