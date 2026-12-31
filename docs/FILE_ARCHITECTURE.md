# File Architecture

## Top-level

- `README.md`: setup and navigation.
- `MASTER_PROJECT_CONTEXT.md`: complete implementation context.
- `CONTRIBUTING.md`: collaborator workflow.
- `CardioSight/`: frontend, backend, launch scripts, architecture assets.
- `CARDIO_GUIDE/`: RAG implementation and evidence-building scripts.
- `standalone_pipelines/`: model runners and verification reports.
- `ecg_demo/`: sample ECG metadata/examples.
- `docs/`: handover documentation.

## Backend

- `app/main.py`: FastAPI startup and router registration.
- `app/core/config.py`: environment settings.
- `app/database/db.py`: SQLAlchemy initialization.
- `app/models/`: persistence entities.
- `app/routes/`: API endpoints.
- `app/schemas/`: request/response validation.
- `app/ml/pipeline_runner.py`: five model job specifications and subprocess execution.
- `app/ml/model_service.py`: legacy ECG TensorFlow service.
- `app/services/prescription_pdf.py`: PDF generation.

## Frontend

- `src/App.tsx`: route composition.
- `src/context/AuthContext.tsx`: authentication state.
- `src/lib/api.ts`: API transport.
- `src/pages/`: role-specific application pages.
- `src/components/`: layout and artifact components.

## CardioGuide

- `answer_engine.py`: retrieval, answer synthesis, provider abstraction, and safety.
- `hybrid_retrieval.py`: dense/BM25 fusion and reranking.
- `rerank_retrieval.py`: reranker utilities.
- `generate_embeddings.py` and `build_faiss_index.py`: evidence index generation.
- `api/routes.py`: HTTP endpoints.
- `safety_rules.py`: safety classification and overrides.
