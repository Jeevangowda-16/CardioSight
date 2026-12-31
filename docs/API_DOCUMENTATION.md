# API Documentation

## CardioSight API

Start from `CardioSight/backend/app/main.py`. Public smoke endpoints:

- `GET /`: service identity and version.
- `GET /health`: configured model names and job status.

Authenticated routers include `/auth`, `/admin`, `/hospital`, `/doctors`, `/appointments`, `/dashboard`, `/ecg`, `/inference`, `/cardioguide`, and `/prescriptions`.

Authentication uses JWT bearer tokens. Request and response bodies are Pydantic-validated through `app/schemas/`. Default development CORS origins are `localhost:5173` and `localhost:3000`.

## Inference contract

`POST` requests on inference routes use model-specific multipart uploads:

| Model | Accepted input |
|---|---|
| ECG | CSV or ZIP in configured route |
| CheXNet | PNG/JPEG/TIFF/BMP |
| PULSE | NIfTI `.nii` or `.nii.gz` |
| AI-CAC | ZIP containing DICOM study |
| EchoNet-Dynamic | AVI |

Job responses include a job identifier and status. Status and artifacts are read through authenticated inference routes. Missing checkpoints return a configured-missing-assets error instead of attempting downloads.

## CardioGuide API

- `GET /`: service name/version.
- `GET /health`: answer engine and retrieval component status.
- `POST /ask`: JSON `{ "question": "..." }`; structured answer or retrieval-only fallback.
- `POST /safety-instructions`: JSON containing `drug_names`; retrieves local drug-label safety passages.

Provider failures can return fallback result content with HTTP 502/504 according to the route implementation.
