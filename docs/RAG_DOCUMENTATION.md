# RAG Documentation

## Implementation status

CardioGuide is implemented. Its evidence corpus, FAISS index, embeddings, and some retrieval evaluation artifacts are external/ignored.

## Ingestion

The scripts support collecting DailyMed labels, extracting PDFs/text, chunking documents, and creating a unified evidence JSONL. Supported source material includes PDF and XML/text label sources. Exact ingestion commands are in `CARDIO_GUIDE/README.md`.

## Retrieval

- Dense embeddings: `BAAI/bge-small-en-v1.5`.
- Reranker: `BAAI/bge-reranker-base`.
- FAISS index type: `IndexFlatIP`.
- Candidate pool: 30 per retriever by default.
- RRF constant: 60.
- Final result count: 10 in existing retrieval scripts.
- BM25 parameters: `k1=1.5`, `b=0.75`.
- Final answer evidence count: 8 in `answer_engine.py`.

Similarity thresholds are `UNKNOWN — REQUIRES VERIFICATION`; no separate public threshold is documented by the evidence files.

## Answer generation

Optional providers are OpenAI, Anthropic, Google, or an auto selection. Provider settings are loaded from environment variables. Generation temperature defaults to `0.1`, max output to 800 tokens, and timeout to 45 seconds.

## Restrictions

The code enforces provider URL, request length, input sanitization, structured output, evidence retrieval availability, and upstream credential/error redaction. Safety rules can override answers. A provider is not permitted to make arbitrary direct HTTP calls because the provider base URL is validated.

The user-facing corpus is intended to be evidence-grounded, and the answer engine includes source/citation fields, but external knowledge is not cryptographically excluded at every provider path. Do not claim a hard prohibition not enforced by code. If evidence retrieval fails, the API reports retrieval unavailable.

## No-RAG clarification

This is a RAG implementation; the service is not a generic no-RAG chat endpoint.
