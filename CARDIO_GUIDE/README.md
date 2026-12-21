# CardioGuide India: DailyMed label collector

This script searches the official DailyMed REST API for each configured generic
name and retrieves individual SPL XML files by Set ID. It does not download the
DailyMed bulk archive or ZIP label files.

The output is a research/prototype source collection. It is not clinically
validated and is not medical advice. Extracted food and beverage mentions are
verbatim snippets; the collector does not classify drug interactions as food
interactions or infer advice.

## Requirements

- Python 3.10 or later
- Internet access to `dailymed.nlm.nih.gov`
- `requests`, `lxml`, `pypdf`, and `sentence-transformers` (listed in
  `requirements.txt`)
- No API key is required by the documented DailyMed v2 endpoints.

## Install on Windows in VS Code

Open the `CARDIO_GUIDE` folder in VS Code, then open **Terminal > New Terminal**
and run these commands from the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the venv interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

With the virtual environment activated:

```powershell
python .\collect_dailymed.py
```

Or without activation:

```powershell
.\.venv\Scripts\python.exe .\collect_dailymed.py
```

Optional controls:

```powershell
python .\collect_dailymed.py --delay 1 --candidate-limit 12 --timeout 45 --retries 5
```

The default minimum request delay is 0.5 seconds. Transient errors, HTTP 429,
and server errors are retried with exponential backoff; `Retry-After` is
respected when the server supplies a numeric value. Set `--output-dir` to place
the generated folders elsewhere.

## Generated folders

The script creates these directories under its output root on its first run:

```text
CARDIO_GUIDE/
├── collect_dailymed.py
├── generate_embeddings.py
├── cardio_labels/
│   ├── raw_xml/          # Individual XML documents from /spls/{setid}.xml
│   ├── extracted_text/   # Target sections and explicit food/beverage excerpts
│   └── metadata/         # One JSON metadata record for each saved label
├── logs/
│   └── collect_dailymed.log
├── requirements.txt
└── README.md
```

For each selected label, filenames use the generic name and original Set ID,
for example `warfarin__73b8e5ab-86f8-44f8-b290-346acb81c9ae.xml`. A raw XML,
text, and JSON file are saved separately. The JSON preserves the official
Set ID, API source URL, label revision/published dates when available, selected
product, selection evidence, sections, and review flags.

## Example

An extracted text file begins like this (the excerpt is illustrative):

```text
Generic drug name: Warfarin
Product name: Warfarin Sodium
Original SPL Set ID: 73b8e5ab-86f8-44f8-b290-346acb81c9ae
Source URL: https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/73b8e5ab-86f8-44f8-b290-346acb81c9ae.xml
Selection status: selected_needs_review

Research/prototype source extraction only. This content is not clinically validated,
is not medical advice, and must not be used to guide patient care.

## Drug Interactions [Drug interactions]
[Verbatim section text from the SPL]

## Explicit food and beverage mentions (unclassified)
[Verbatim paragraph excerpt with an explicit food-related term]
```

Example metadata shape:

```json
{
  "generic_drug_name": "Warfarin",
  "product_name": "Warfarin Sodium",
  "set_id": "73b8e5ab-86f8-44f8-b290-346acb81c9ae",
  "source_url": "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/73b8e5ab-86f8-44f8-b290-346acb81c9ae.xml",
  "download_date": "2026-11-30",
  "section_titles": ["Drug Interactions", "Warnings and Precautions"],
  "label_revision_date": "20261109",
  "label_status": "unknown_not_returned_by_api",
  "selection_status": "selected_needs_review",
  "review_flags": [
    "DailyMed search/XML response did not confirm active versus archived label status."
  ]
}
```

Actual products, dates, sections, candidate counts, and review flags depend on
the DailyMed response at collection time.

## Generate unified evidence embeddings

After building `unified_evidence.jsonl`, install dependencies and generate
normalized passage embeddings:

```powershell
python -m pip install -r requirements.txt
python .\generate_embeddings.py
```

The script uses `BAAI/bge-small-en-v1.5`. Its model card says not to add a
query instruction to passage text. Embeddings are L2-normalized. Long evidence
records that exceed the model's token limit are represented by overlapping
text windows whose embeddings are token-weighted, averaged, then normalized.
It writes a float32 NumPy array (`unified_embeddings.npy`), a row-aligned
provenance mapping (`embedding_mapping.jsonl`), and a processing/validation
summary (`embedding_summary.json`). The NumPy array can be loaded without
reading the full matrix into RAM using `numpy.load(..., mmap_mode="r")`.
The script selects CUDA only when available memory is sufficient; otherwise
it uses CPU. Use `--device cpu`, `--device cuda`, `--batch-size 16`, or
`--revision <commit>` to control the run.

## Build the CPU FAISS index

After generating embeddings, install `faiss-cpu` from `requirements.txt` and
build the exact inner-product index:

```powershell
python -m pip install -r requirements.txt
python .\build_faiss_index.py
```

The script validates that the float32 embedding rows are finite, L2-normalized,
and in the same order as the unique mapping IDs and unified evidence records.
It writes `cardioguide_evidence.faiss`, reloads it, and performs sample semantic
searches with the same pinned BGE model revision. Results are saved in
`faiss_test_search_results.md`; index counts and validation details are recorded
in `faiss_index_summary.json`. Because the stored vectors and encoded queries
are normalized, `IndexFlatIP` inner-product scores are cosine similarities.

## Evaluate retrieval quality

Run the fixed evaluation question set against the existing index without
rebuilding it:

```powershell
python .\evaluate_retrieval.py
```

The script writes top-5/top-10 retrievals, a human-review CSV with evidence text
and editable relevance/notes fields, a Markdown report, and a JSON summary.
It adds the BGE retrieval instruction to query text only and normalizes query
vectors. No relevance labels are assigned automatically; similarity scores are
not medical correctness scores.

## Run a cross-encoder reranking experiment

The diagnostic experiment reuses the 58 evaluation queries, saved FAISS index,
evidence, and provenance mapping. It fetches 30 first-stage candidates per
query and reranks them with `BAAI/bge-reranker-base`:

```powershell
python .\rerank_retrieval.py
```

It creates `retrieval_reranked_results.jsonl`,
`retrieval_reranking_comparison.csv`, `retrieval_reranking_report.md`, and
`retrieval_reranking_summary.json`. Candidate passages over the reranker's
detected token limit are scored in overlapping windows; each candidate uses
the maximum raw window score. Scores are model outputs, not probabilities or
human relevance labels. The script does not change the FAISS index, evidence,
or passage embeddings.

## Selection and limitations

- Each medication is searched separately with `name_type=generic`; all search
  result pages are considered. The script compares the result title and the
  active ingredient(s) extracted from each shortlisted individual SPL.
- By default, up to eight recent title-relevant candidates per generic are
  inspected. Increase `--candidate-limit` when you need to review more
  manufacturers or products. Search results outside that limit are not
  inspected and are noted in the JSON review flags.
- When multiple candidates have a verifiable active-ingredient match, the
  latest matching candidate is selected deterministically, and the alternatives
  are flagged for manual review. This is not a clinical or formulary ranking.
- The DailyMed v2 search response generally provides title, Set ID, SPL
  version, and published date, but may not provide active/archived status. The
  collector never treats a missing status as active; it records status as
  unknown and flags the selection for review. Review source status directly
  before using any label.
- Label structure and headings vary. Sections are identified by known LOINC
  codes and heading text, so some label-specific relevant content may not be
  captured by the targeted extraction. The full individual SPL XML is retained
  for verification.
- Food/beverage excerpts are found only by explicit textual terms in section
  text. The term list is not exhaustive and can miss relevant wording or
  include a mention that is not an interaction. The collector does not infer,
  interpret, or classify interactions.
- DailyMed content reflects U.S. labeling, may differ from India-approved
  products and prescribing information, and can change. Confirm the label,
  product identity, revision date, and local applicability with qualified
  reviewers before any downstream use.
- If an API request or XML retrieval ultimately fails, the error is logged and
  included in the run summary. A nonzero exit code indicates failed requests.

## Stage 8: grounded answer engine

The answer engine reuses the saved Stage 7 evidence, FAISS index, BGE query
encoder, BM25 implementation, RRF settings, and Cross-Encoder. It does not
rebuild or write to those baseline artifacts. Query-time defaults are 30
candidates from each retriever, RRF `k=60`, and up to 8 reranked evidence
passages. The Cross-Encoder uses its detected token limit and overlapping
windows; raw model scores are not probabilities or relevance labels.

Install dependencies from the project folder in the VS Code PowerShell
terminal if they are not already installed:

```powershell
python -m pip install -r requirements.txt
```

Set a provider credential only in your local shell/environment; never put API
keys in source files or commit them. For example, in PowerShell:

```powershell
$env:OPENAI_API_KEY = "your-key"
```

Then ask a question:

```powershell
python .\answer_engine.py "What does this evidence say about sodium?"
```

The default provider mode is `auto`: OpenAI-compatible, Anthropic, then Google
is selected when the corresponding key is configured. Select Gemini explicitly
with `CARDIOGUIDE_LLM_PROVIDER=google`; its default model is
`gemini-3.5-flash-lite`, overridable with `CARDIOGUIDE_LLM_MODEL`. The other
default models are `gpt-4.1-mini` and `claude-3-5-haiku-latest`. No API key is
needed for retrieval-only operation:

```powershell
python .\answer_engine.py --provider none "What does the evidence say about sodium?"
```

Provider configuration and endpoint can be set using
`CARDIOGUIDE_LLM_PROVIDER`, `CARDIOGUIDE_LLM_MODEL`, and
`CARDIOGUIDE_LLM_BASE_URL`. The base URL supports OpenAI-compatible endpoints
or an Anthropic-compatible endpoint when that provider is selected. Remote
provider endpoints must use HTTPS; plain HTTP is allowed only for loopback
development endpoints. Provider redirects are disabled so credentials and
evidence are not forwarded to a redirected host. Provider requests have a
45-second timeout and an 800-token default output budget, both adjustable in
`.env`. Provider errors are sanitized and cause an explicit retrieval-only
fallback, not a fabricated answer.

Retrieval options and machine-readable output:

```powershell
python .\answer_engine.py --candidate-pool-size 30 --top-k 8 --rrf-k 60 --device cpu --json "What should I know about warfarin and dietary changes?"
python .\answer_engine.py --provider none --output .\answer.json "What does the evidence say about sodium?"
```

For code use, import `AnswerEngine` and call `answer(question)`. Its validated
dictionary output follows [answer_output.schema.json](./answer_output.schema.json).
Evidence references retain unified chunk IDs, source metadata, medication and
label metadata, retrieval scores, and verbatim evidence text. Claim citations
are generated from evidence IDs and the retrieved metadata. Model-assessed
support/qualification/conflict classifications are tentative and not clinically
validated; claims without compatible evidence assessments are rejected. The
deterministic safety rules bypass retrieval and the LLM for emergencies,
missed/incorrect medication doses, medication changes, diagnosis, and
individualized-decision requests.
For emergencies, the engine advises seeking immediate care and calling India's
emergency number 112. DailyMed sources are identified as US labels, and missing
or uncertain label status is not treated as active.

Run the Stage 8 standard-library tests from the project folder:

```powershell
python -m unittest discover -s .\tests -v
```

This is a research/prototype information system, not a diagnostic chatbot or
clinically validated tool. It does not provide individualized treatment or
medication instructions, and it must not be used to guide patient care.

## Stage 9: provider integration and answer evaluation

The Stage 9 engineering evaluation set contains 33 diverse questions. It is
not a clinical validation set and contains no generated reference answers or
ground-truth relevance judgments.

`python-dotenv` is included for optional local `.env` loading. The loader reads
only this project's `.env` file and does not override environment variables
already set in the shell. A `.env` file is Git-ignored. Start from the example
without overwriting an existing file:

```powershell
if (-not (Test-Path .\.env)) { Copy-Item .\.env.example .\.env }
```

Edit `.env` locally and configure one key:

```text
CARDIOGUIDE_LLM_PROVIDER=openai
OPENAI_API_KEY=your-provider-key
```

Or select Anthropic:

```text
CARDIOGUIDE_LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your-provider-key
```

Or select Google Gemini:

```text
CARDIOGUIDE_LLM_PROVIDER=google
GOOGLE_API_KEY=your-provider-key
CARDIOGUIDE_LLM_MODEL=gemini-3.5-flash-lite
```

Provider name, model, base URL, timeout, temperature, and generation token
limit can be configured with `CARDIOGUIDE_LLM_PROVIDER`,
`CARDIOGUIDE_LLM_MODEL`, `CARDIOGUIDE_LLM_BASE_URL`,
`CARDIOGUIDE_LLM_TIMEOUT_SECONDS`, `CARDIOGUIDE_LLM_TEMPERATURE`, and
`CARDIOGUIDE_LLM_MAX_TOKENS`. The Gemini SDK request is configured for one
attempt; the implementation makes no automatic retries.
Do not paste credentials into chat or commit `.env`; provider credentials are
never placed in evaluation outputs or error reports.

Run the evaluation from the project directory:

```powershell
python .\stage9_evaluate.py
```

If no provider is configured, non-safety live generations are marked pending;
the script does not make API calls or claim live results. Deterministic
emergency, diagnosis, and medication-change routes are exercised locally and
bypass retrieval and provider calls. If credentials are configured, each
eligible question is run once using the existing Stage 7 retrieval on CPU.

The script writes `stage9_evaluation_results.jsonl`,
`stage9_citation_audit.json`, `stage9_summary.json`, and
`stage9_evaluation_report.md`. Citation checks confirm that IDs resolve to the
retrieved set and that displayed source/page/section/URL fields match retrieved
provenance. Passing this audit does not prove that the cited text entails a
claim or that an answer is medically correct.

Run Stage 8 and Stage 9 tests without making provider requests:

```powershell
python -m unittest discover -s .\tests -v
```

Live model output requires human review; no test or report from this stage
certifies safety, medical accuracy, or diagnostic performance.

## Stage 10: FastAPI backend

The API reuses the Stage 8 `AnswerEngine`, its deterministic safety routing,
and the frozen Stage 7 hybrid retrieval implementation. It loads the shared
engine and CPU retrieval artifacts once per application lifecycle; the BGE
query encoder and Cross-Encoder remain lazy and are initialized on the first
non-safety retrieval request. Calls to the shared engine are serialized to
avoid unsafe concurrent access to shared retrieval/model state.

Install the requirements as described above. Start from the project directory
in VS Code's PowerShell terminal:

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

The API starts in retrieval-only mode when no provider key is configured.
Provider setup uses the same `.env` variables documented for Stage 9; keys
must remain local and are not returned by the API. Configure
`CARDIOGUIDE_API_LOG_LEVEL`, `CARDIOGUIDE_API_MAX_QUESTION_LENGTH`, and
`CARDIOGUIDE_API_DOCS_ENABLED` to control logging, request size, and interactive
documentation. The maximum question length defaults to 2,000 characters.

Endpoints:

- `GET /` returns the API name and version.
- `GET /health` reports engine, retrieval-artifact, lazy-model, and provider
  configuration status. It returns HTTP 503 when required components are not
  available.
- `POST /ask` accepts `{"question": "What does the evidence say about sodium?"}`
  and returns the Stage 8 structured answer with claims, citations, evidence
  provenance, safety flags, answer mode, and diagnostics. Invalid requests
  return HTTP 422; unavailable retrieval returns 503; provider failures return
  502 or 504 and include an explicitly marked retrieval-only result when one
  is available.
- `POST /safety-instructions` accepts a list of supported drug-label names and
  returns matching retrieved label excerpts only. It bypasses the answer
  provider and requires no LLM/API key; excerpts remain unvalidated research
  evidence and may not match locally approved products.
- `GET /docs` and `GET /redoc` provide interactive API documentation when
  `CARDIOGUIDE_API_DOCS_ENABLED` is true (the default).

Example request from PowerShell:

```powershell
$body = @{ question = "What does the evidence say about sodium?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask `
  -ContentType "application/json" -Body $body
```

The response follows the existing Stage 8 output contract in
`answer_output.schema.json`; it retains retrieved evidence identifiers and
source metadata rather than generating new citations at the HTTP layer. The
backend is a research/prototype interface, not a clinically validated system
or a replacement for emergency services or a qualified clinician. Health
checks confirm that saved retrieval artifacts are present and aligned, not
that a live provider is reachable or that model inference will succeed. The
first retrieval request may need the configured model files available locally
or network access to obtain them. The API does not expose per-request retrieval
parameter overrides or allow clients to modify safety rules.

Run all Stage 8–10 tests without making provider API calls:

```powershell
python -m unittest discover -s .\tests -v
```

See [STAGE10_REPORT.md](./STAGE10_REPORT.md) for implementation and verification
details.

## Stage 11: frontend

The React/Vite/TypeScript client is in `frontend/`. It connects to the existing
FastAPI backend and renders only answers, safety flags, citation identifiers,
and provenance returned by `/ask`. It does not create medical responses or
call model providers from the browser. The development server proxies `/api`
to `http://127.0.0.1:8000`.

Start the backend from the project root:

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Then in a second PowerShell terminal:

```powershell
Set-Location .\frontend
npm install
Copy-Item .env.example .env
npm run dev
```

Open `http://127.0.0.1:5173`. The frontend API base can be changed through
`VITE_CARDIOGUIDE_API_URL`; for direct cross-origin connections the backend
uses `CARDIOGUIDE_API_ALLOWED_ORIGINS` (comma-separated origins, defaulting to
the two local Vite development origins). Do not put provider credentials in
frontend configuration. The browser keeps conversation messages in memory
only; refreshing clears them.

Build and type-check the client with `npm run build` from `frontend/`. See
[frontend/README.md](./frontend/README.md) for API setup and troubleshooting.
See [STAGE11_REPORT.md](./STAGE11_REPORT.md) for browser verification and
limitations.
