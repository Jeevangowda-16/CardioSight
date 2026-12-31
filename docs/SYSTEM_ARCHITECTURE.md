# System Architecture

```mermaid
flowchart TD
  FE[React frontend] --> API[CardioSight FastAPI]
  API --> DB[(SQLite)]
  API --> AUTH[JWT authentication]
  API --> JOB[Inference job service]
  JOB --> P1[ECG runner]
  JOB --> P2[CheXNet runner]
  JOB --> P3[PULSE runner]
  JOB --> P4[AI-CAC runner]
  JOB --> P5[EchoNet-Dynamic runner]
  FE --> CG[CardioGuide API]
  CG --> RET[Dense + BM25 + reranking]
  CG --> LLM[Optional external LLM]
```

The CardioSight API starts inference tasks under a one-job semaphore and launches runners as subprocesses. Model weights are loaded on demand by each runner. The API stores job state and artifacts independently of the model process.

## Service ports

- Frontend: Vite default `5173`.
- CardioSight API: existing local scripts.
- CardioGuide: `8001` in existing launcher scripts.

## Security boundaries

- Browser requests use JWT authorization.
- Local inference artifacts are protected through job routes.
- CardioGuide provider URLs are validated and HTTP is limited to loopback.
- Sensitive request fields are redacted in upstream error handling.
- `.env` files and private databases are excluded from Git.
