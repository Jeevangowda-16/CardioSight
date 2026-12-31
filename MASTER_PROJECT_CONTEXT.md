# Master Project Context

## 1. Project overview

CardioSight is a Windows-oriented cardiac research and final-year prototype combining a React/TypeScript frontend, a FastAPI application, SQLite persistence, five standalone cardiac model pipelines, and a separate CardioGuide RAG service. It is not a clinically validated medical device.

## 2. Problem statement

The project provides role-based demo workflows for patients, doctors, and administrators; ECG, chest-X-ray, cardiac-MRI, coronary-calcium, and echocardiogram inference; evidence-grounded cardiac drug/label information; appointments, prescriptions, and inference history.

## 3. Actual architecture

```mermaid
flowchart LR
  Browser[React + Vite frontend] -->|JWT, HTTP| API[CardioSight FastAPI]
  API --> SQLite[(SQLite)]
  API --> Jobs[Async inference jobs]
  Jobs --> ECG[ECG runner]
  Jobs --> Xray[CheXNet runner]
  Jobs --> MRI[PULSE runner]
  Jobs --> CAC[AI-CAC runner]
  Jobs --> Echo[EchoNet-Dynamic runner]
  Browser -->|CardioGuide requests| Guide[CardioGuide FastAPI]
  Guide --> Retrieval[FAISS + BM25 + reranker]
  Guide --> LLM[Optional OpenAI, Anthropic, or Google provider]
```

## 4. Technology stack

- Frontend: React 18, TypeScript, Vite, Tailwind CSS, Axios.
- API: Python, FastAPI, Pydantic, SQLAlchemy, JWT/password hashing.
- Database: SQLite.
- ML: TensorFlow/Keras and PyTorch, with MONAI, Torchvision, NumPy, OpenCV, nibabel, pydicom, FAISS, and Sentence Transformers in individual environments.
- RAG: FastAPI, FAISS, BM25-style ranking, cross-encoder reranking, optional HTTP LLM providers.

## 5. Repository layout

```text
CardioSight/backend/       FastAPI API, database models, routes, schemas, tests
CardioSight/frontend/      React application
CARDIO_GUIDE/              RAG engine, retrieval scripts, API, tests, evidence pipeline
standalone_pipelines/      ECG, CheXNet, PULSE, AI-CAC, EchoNet-Dynamic runners
ecg_demo/                  Tracked ECG demo metadata and examples
docs/                      Collaborator handover documents
```

## 6. Implemented workflows

The frontend authenticates users, shows role dashboards, manages appointments and doctor setup, invokes model analysis, presents inference history, and opens CardioGuide. The backend persists users, hospital/doctor/patient profiles, appointments, prescriptions, and inference jobs.

Inference requests are submitted to FastAPI, stored as jobs, and executed in isolated subprocesses. The runner validates inputs and checkpoints, writes outputs to `backend/storage/inference_jobs/<job-id>/`, and the API exposes authorized artifact downloads.

CardioGuide accepts questions through `/ask`, retrieves local evidence using dense and BM25 candidates, reranks it, and optionally sends evidence-grounded context to a configured LLM provider.

## 7. API overview

Primary CardioSight routers: `/auth/*`, `/admin/*`, `/doctors/*`, `/hospital/*`, `/appointments/*`, `/dashboard/*`, `/ecg/*`, `/inference/*`, `/cardioguide/*`, and `/prescriptions/*`.

See [API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md).

## 8. Database

SQLAlchemy models cover users, admins, hospitals, doctor profiles, patient profiles, appointments, prescriptions, ECG analysis, and inference jobs. The default SQLite database is ignored and initialized at runtime.

## 9. Model status

Five standalone pipelines are implemented and integrated through the backend runner. ECG also contains a legacy `ECGModelService`; the current standalone runner is the implemented HDF5/ZIP pipeline. Weight files and datasets are external to Git for licensing/size/privacy reasons unless explicitly authorized.

See [MODEL_ARCHITECTURE.md](docs/MODEL_ARCHITECTURE.md), [MODEL_WEIGHTS.md](docs/MODEL_WEIGHTS.md), and [MODEL_RETRAINING_GUIDE.md](docs/MODEL_RETRAINING_GUIDE.md).

## 10. RAG status

CardioGuide source is implemented. Its evidence corpus, FAISS index, embeddings, and mapping are excluded. Retrieval combines FAISS dense search and BM25, followed by cross-encoder reranking. Safety rules and structured answer validation are implemented. LLM generation is optional.

See [RAG_DOCUMENTATION.md](docs/RAG_DOCUMENTATION.md).

## 11. Setup

Use [README.md](README.md). Create private `.env` files from the checked-in examples. Install backend and frontend dependencies. Acquire only licensed model artifacts and datasets, place them at documented paths, then run relevant smoke tests.

## 12. Known limitations

- No repository-wide license.
- No model weights or datasets are guaranteed redistributable.
- The prototype is not clinically validated.
- SQLite is local-development persistence.
- CORS is limited to local frontend origins.
- The RAG evidence index is external.
- External provider credentials are optional and must remain local.
