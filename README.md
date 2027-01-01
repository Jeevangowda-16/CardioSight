# CardioSight

CardioSight is a research and final-year project prototype that combines a
React web application, a FastAPI service, five independent cardiac model
pipelines, and the CardioGuide retrieval-augmented generation (RAG) service.
It is not a medical device and must not be used to diagnose, treat, or make
clinical decisions.

## Architecture

- **Web application:** React 18, TypeScript, Vite, Tailwind CSS, and Axios.
  Doctor, patient, and administrator workflows include authentication,
  appointments, prescriptions, inference history, and CardioGuide chat.
- **CardioSight API:** Python 3.10+, FastAPI, SQLAlchemy, SQLite for local
  development, and JWT-based authentication. It handles application APIs,
  access-controlled asynchronous inference jobs, and the CardioGuide proxy.
- **CardioGuide:** a separate FastAPI RAG service with evidence retrieval,
  safety rules, and optional language-model providers. Its source and
  data-building scripts are in `CARDIO_GUIDE/`; its evidence corpus, search
  index, embeddings, and provider credentials are not included.
- **Model runners:** independent Python programs under
  `standalone_pipelines/`. The API launches these existing runners in their
  configured Python environments.

| Pipeline | Purpose |
| --- | --- |
| ECG | Six-output ECG classification |
| CheXNet | Fourteen-label chest X-ray scoring |
| PULSE | Cardiac MRI segmentation |
| AI-CAC | Coronary calcium CT segmentation and scoring |
| EchoNet-Dynamic | Echocardiogram video ejection-fraction estimation and LV segmentation |

Model outputs are experimental results, not clinically validated findings.
Inputs and results should be treated as sensitive health information. Do not
use real patient data with this prototype.

## Repository layout

```text
CardioSight/
  backend/                 FastAPI application, schemas, tests, and API requirements
  frontend/                React/TypeScript application and npm lockfile
  start_*.ps1              Local PowerShell launch scripts
CARDIO_GUIDE/
  api/                     CardioGuide FastAPI service
  tests/                   CardioGuide tests
  *.py                     RAG engine and data/index-building tools
standalone_pipelines/
  ai_cac/
  chexnet/
  ecg/
  echonet/
  pulse/
```

Generated databases, logs, caches, virtual environments, build output,
credentials, datasets, model weights, medical images, videos, and PDFs are
intentionally excluded.

## Prerequisites

- Windows PowerShell
- Python 3.10 or later
- Node.js 18 or later with npm
- Separately obtained model checkpoints and, where required, datasets

## Local setup

### 1. Configure and install the CardioSight API

From the repository root:

```powershell
Set-Location .\CardioSight\backend
py -3.10 -m venv venv
.\venv\Scripts\python.exe -m pip install -r .\requirements-api.txt
Copy-Item .\.env.example .\.env
```

Edit `backend\.env` locally and replace the placeholder `SECRET_KEY` with a
private random value. For example, generate one with:

```powershell
py -c "import secrets; print(secrets.token_urlsafe(32))"
```

Never commit `.env` files or paste secrets into source files. The default
database is a local SQLite file created when the backend starts.

### 2. Configure CardioGuide

The CardioGuide launcher expects its Python environment at
`%LOCALAPPDATA%\CardioOraculum\pulse-venv`. From the repository root:

```powershell
$guideEnv = Join-Path $env:LOCALAPPDATA 'CardioOraculum\pulse-venv'
py -3.10 -m venv $guideEnv
& (Join-Path $guideEnv 'Scripts\python.exe') -m pip install -r .\CARDIO_GUIDE\requirements.txt
```

The RAG service also needs its evidence inputs, embeddings, and FAISS index.
They are deliberately not included. Obtain source documents with appropriate
rights and build the local evidence artifacts using the scripts and instructions
in `CARDIO_GUIDE\README.md`. Provider API keys are optional; if used, keep them
only in a private local `CARDIO_GUIDE\.env`.

### 3. Install frontend dependencies

From the repository root:

```powershell
Set-Location .\CardioSight\frontend
npm ci
```

### 4. Start the services

Open separate PowerShell terminals at the repository root and start each
service:

```powershell
.\CardioSight\start_cardioguide.ps1
```

```powershell
.\CardioSight\start_backend.ps1
```

```powershell
.\CardioSight\start_frontend.ps1
```

The services bind to loopback addresses for local development. The backend
initializes the database schema at startup. Create the first administrator
from another terminal:

```powershell
Set-Location .\CardioSight\backend
.\venv\Scripts\python.exe -m app.create_super_admin --email admin@example.test
```

The password is entered interactively. The database initializer creates the
hospital record and schema but does not create demo user accounts.

## Model checkpoints and data

No model weights, training data, demo inputs, or medical records are stored in
this repository. Obtain artifacts only from the original project authors or
other authorized sources, review their licenses and terms, and place them at
the paths expected by `CardioSight\backend\app\ml\pipeline_runner.py`:

| Pipeline | Checkpoint path expected by the current integration |
| --- | --- |
| ECG | `model.zip` at the repository root |
| CheXNet | `..\x-ray data\densenet121_14cls.pth` |
| PULSE | `..\pulse\best_model.pth` and `best_model (1).pth` through `best_model (4).pth` |
| AI-CAC | `..\CA CALCIUM\va_non_gated_ai_cac_model.pth` |
| EchoNet-Dynamic | `..\Echo_50_Demo\r2plus1d_18_32_2_pretrained.pt` and `deeplabv3_resnet50_random.pt` |

The paths containing `..` refer to folders alongside the repository's parent
workspace, matching the current integration. Dataset-based workflows also
require separately obtained compatible inputs; EchoNet-Dynamic additionally
uses training videos for its normalization statistics. The individual
`standalone_pipelines/*/README.md` files describe runner inputs, runtimes,
preprocessing assumptions, and upstream references. Runner-specific Python
packages are separate from `backend\requirements-api.txt`.

Until the required checkpoints and compatible inputs are installed, the
application UI and non-model API features can be explored, but affected
inference jobs will report missing runtime assets.

## Safety and licensing

This software and all model outputs are for research and demonstration only.
They are not clinical advice, a diagnosis, or a substitute for a qualified
health professional. Do not submit identifiable patient records.

No repository-wide license is provided. Before reusing or redistributing this
code, verify the rights and attribution requirements for all included project
and upstream-derived components.

## Documentation index

- [Master project context](MASTER_PROJECT_CONTEXT.md)
- [System architecture](docs/SYSTEM_ARCHITECTURE.md)
- [File architecture](docs/FILE_ARCHITECTURE.md)
- [Model architecture](docs/MODEL_ARCHITECTURE.md)
- [Model weight inventory](docs/MODEL_WEIGHTS.md)
- [Model retraining guide](docs/MODEL_RETRAINING_GUIDE.md)
- [Dataset guide](docs/DATASET_GUIDE.md)
- [API documentation](docs/API_DOCUMENTATION.md)
- [RAG documentation](docs/RAG_DOCUMENTATION.md)
- [Model integration guide](docs/MODEL_INTEGRATION_GUIDE.md)
- [Known issues](docs/KNOWN_ISSUES.md)
- [Collaborator tasks](docs/COLLABORATOR_TASKS.md)
- [Contributing](CONTRIBUTING.md)
