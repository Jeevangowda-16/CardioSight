"""Run dense + BM25 Reciprocal Rank Fusion and CrossEncoder reranking."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

import rerank_retrieval as reranker_utils


PROJECT_FOLDER = Path(__file__).resolve().parent
EVIDENCE_FILE = PROJECT_FOLDER / "unified_evidence.jsonl"
INDEX_FILE = PROJECT_FOLDER / "cardioguide_evidence.faiss"
MAPPING_FILE = PROJECT_FOLDER / "embedding_mapping.jsonl"
EMBEDDINGS_FILE = PROJECT_FOLDER / "unified_embeddings.npy"
EMBEDDING_SUMMARY_FILE = PROJECT_FOLDER / "embedding_summary.json"
INDEX_SUMMARY_FILE = PROJECT_FOLDER / "faiss_index_summary.json"
QUESTIONS_FILE = PROJECT_FOLDER / "retrieval_eval_questions.json"
FAISS_BASELINE_FILE = PROJECT_FOLDER / "retrieval_eval_results.jsonl"
RERANKED_BASELINE_FILE = PROJECT_FOLDER / "retrieval_reranked_results.jsonl"
BM25_AUDIT_FILE = PROJECT_FOLDER / "retrieval_coverage_results.jsonl"
RERANKING_SUMMARY_FILE = PROJECT_FOLDER / "retrieval_reranking_summary.json"

RESULTS_FILE = PROJECT_FOLDER / "hybrid_retrieval_results.jsonl"
COMPARISON_FILE = PROJECT_FOLDER / "hybrid_retrieval_comparison.csv"
REPORT_FILE = PROJECT_FOLDER / "hybrid_retrieval_report.md"
SUMMARY_FILE = PROJECT_FOLDER / "hybrid_retrieval_summary.json"
SCORING_CACHE_FILE = PROJECT_FOLDER / "hybrid_retrieval_scoring_cache.jsonl"

RETRIEVAL_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-base"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

DEFAULT_CANDIDATE_POOL_SIZE = 30
DEFAULT_RRF_K = 60
DEFAULT_FAISS_WEIGHT = 1.0
DEFAULT_BM25_WEIGHT = 1.0
DEFAULT_FINAL_K = 10
BM25_K1 = 1.5
BM25_B = 0.75
QUERY_BATCH_SIZE = 16
SCORE_TOLERANCE = 1e-5

MAPPING_FIELDS = reranker_utils.MAPPING_FIELDS
FOCUS_QUERY_IDS = (
    "sodium-salt-02",
    "administration-02",
    "warfarin-01",
    "warnings-01",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fuse CardioGuide FAISS and BM25 candidates, then rerank."
    )
    parser.add_argument(
        "--candidate-pool-size",
        type=int,
        default=DEFAULT_CANDIDATE_POOL_SIZE,
        help="Independent top-N from each retriever (default: 30).",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_RRF_K,
        help="Reciprocal Rank Fusion rank constant (default: 60).",
    )
    parser.add_argument(
        "--faiss-weight",
        type=float,
        default=DEFAULT_FAISS_WEIGHT,
        help="Positive FAISS contribution weight in RRF (default: 1.0).",
    )
    parser.add_argument(
        "--bm25-weight",
        type=float,
        default=DEFAULT_BM25_WEIGHT,
        help="Positive BM25 contribution weight in RRF (default: 1.0).",
    )
    parser.add_argument(
        "--final-k",
        type=int,
        default=DEFAULT_FINAL_K,
        help="Number of hybrid reranked results per query (default: 10).",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.candidate_pool_size < 1:
        raise ValueError("--candidate-pool-size must be at least 1.")
    if args.rrf_k < 1:
        raise ValueError("--rrf-k must be at least 1.")
    if args.final_k < 1:
        raise ValueError("--final-k must be at least 1.")
    if not math.isfinite(args.faiss_weight) or args.faiss_weight <= 0:
        raise ValueError("--faiss-weight must be a finite positive number.")
    if not math.isfinite(args.bm25_weight) or args.bm25_weight <= 0:
        raise ValueError("--bm25-weight must be a finite positive number.")


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read valid JSON from {path.name}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object.")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    raise ValueError(f"{path.name} line {line_number} is blank.")
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"{path.name} line {line_number} is invalid JSON: {error}"
                    ) from error
                if not isinstance(value, dict):
                    raise ValueError(
                        f"{path.name} line {line_number} must be a JSON object."
                    )
                records.append(value)
    except OSError as error:
        raise ValueError(f"Could not read {path.name}: {error}") from error
    return records


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_files() -> tuple[Path, ...]:
    return (
        EVIDENCE_FILE,
        INDEX_FILE,
        MAPPING_FILE,
        EMBEDDINGS_FILE,
        EMBEDDING_SUMMARY_FILE,
        INDEX_SUMMARY_FILE,
        QUESTIONS_FILE,
        FAISS_BASELINE_FILE,
        RERANKED_BASELINE_FILE,
        BM25_AUDIT_FILE,
        RERANKING_SUMMARY_FILE,
    )


def load_inputs() -> dict[str, Any]:
    for path in input_files():
        if not path.is_file():
            raise FileNotFoundError(f"Required input is missing: {path}")

    hashes = {path.name: sha256_file(path) for path in input_files()}
    evidence = read_jsonl(EVIDENCE_FILE)
    mapping = read_jsonl(MAPPING_FILE)
    faiss_baseline = read_jsonl(FAISS_BASELINE_FILE)
    reranked_baseline = read_jsonl(RERANKED_BASELINE_FILE)
    audit_records = read_jsonl(BM25_AUDIT_FILE)
    embedding_summary = read_json(EMBEDDING_SUMMARY_FILE)
    index_summary = read_json(INDEX_SUMMARY_FILE)
    reranking_summary = read_json(RERANKING_SUMMARY_FILE)
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))

    if not isinstance(questions, list) or len(questions) != 58:
        raise ValueError("Expected exactly 58 evaluation queries.")
    if len(evidence) != 1422 or len(mapping) != len(evidence):
        raise ValueError("Expected 1,422 aligned evidence and mapping records.")
    if len(faiss_baseline) != len(questions) or len(reranked_baseline) != len(questions):
        raise ValueError("Existing retrieval outputs do not match the query count.")
    if len(audit_records) != len(questions) + 2:
        raise ValueError("Coverage audit JSONL has an unexpected record count.")
    if audit_records[0].get("record_type") != "audit_metadata":
        raise ValueError("Coverage audit metadata record is missing.")
    if embedding_summary.get("model_name") != RETRIEVAL_MODEL:
        raise ValueError("Unexpected passage embedding model.")
    revision = embedding_summary.get("resolved_revision")
    if not isinstance(revision, str) or not revision:
        raise ValueError("Embedding summary has no resolved model revision.")
    if index_summary.get("index_type") != "faiss.IndexFlatIP":
        raise ValueError("Existing FAISS index is not IndexFlatIP.")
    if index_summary.get("model_revision") != revision:
        raise ValueError("FAISS index and embedding revisions differ.")
    score_activation = reranking_summary.get("reranker_score_activation", "")
    if "Identity" not in score_activation:
        raise ValueError(
            "Saved reranker baseline scores are not confirmed as raw pre-sigmoid logits."
        )

    if any(not isinstance(item, dict) for item in questions):
        raise ValueError("Evaluation query file contains a non-object record.")
    question_ids = [item.get("query_id") for item in questions]
    if (
        any(not isinstance(item.get("query"), str) or not item["query"].strip()
               for item in questions)
        or len(question_ids) != len(set(question_ids))
        or question_ids != [item.get("query_id") for item in faiss_baseline]
        or question_ids != [item.get("query_id") for item in reranked_baseline]
    ):
        raise ValueError("Question IDs or query text do not align across saved outputs.")

    if len(audit_records[2:]) != len(questions) or [
        item.get("query_id") for item in audit_records[2:]
    ] != question_ids:
        raise ValueError("BM25 audit records do not align with evaluation questions.")

    ids = [row.get("unified_chunk_id") for row in mapping]
    if ids != [row.get("unified_chunk_id") for row in evidence]:
        raise ValueError("Mapping row order does not match unified evidence.")
    if len(ids) != len(set(ids)) or any(not isinstance(value, str) for value in ids):
        raise ValueError("Mapping IDs are missing, malformed, or duplicated.")
    for row_index, (mapped, source) in enumerate(zip(mapping, evidence)):
        if any(mapped.get(field) != source.get(field) for field in MAPPING_FIELDS):
            raise ValueError(f"Mapping provenance mismatch at row {row_index}.")
        if not isinstance(source.get("text"), str) or not source["text"].strip():
            raise ValueError(f"Evidence text is empty at row {row_index}.")
    for position, (question, dense_saved, reranked_saved, bm25_saved) in enumerate(
        zip(questions, faiss_baseline, reranked_baseline, audit_records[2:])
    ):
        if any(
            saved.get("query_id") != question["query_id"]
            or saved.get("query") != question["query"]
            for saved in (dense_saved, reranked_saved, bm25_saved)
        ):
            raise ValueError(
                f"Saved query text/ID mismatch at question position {position}."
            )
        if (
            len(dense_saved.get("top_10", [])) != 10
            or len(reranked_saved.get("reranked_top_10", [])) != 10
        ):
            raise ValueError(f"{question['query_id']} baseline top-10 is incomplete.")
        for expected_rank, hit in enumerate(dense_saved.get("top_10", []), start=1):
            row = hit.get("row_index")
            if (
                not isinstance(row, int)
                or not 0 <= row < len(mapping)
                or hit.get("rank") != expected_rank
                or hit.get("unified_chunk_id") != mapping[row]["unified_chunk_id"]
                or hit.get("evidence_text") != evidence[row]["text"]
                or any(
                    hit.get(field) != mapping[row].get(field)
                    for field in MAPPING_FIELDS
                )
            ):
                raise ValueError(
                    f"{question['query_id']} baseline FAISS provenance mismatch."
                )
        saved_candidates = reranked_saved.get("candidate_results", [])
        if len(saved_candidates) != 30:
            raise ValueError(
                f"{question['query_id']} existing reranker candidate count is not 30."
            )
        saved_by_id: dict[str, dict[str, Any]] = {}
        for candidate in saved_candidates:
            row = candidate.get("row_index")
            chunk_id = candidate.get("unified_chunk_id")
            score = candidate.get("reranker_score")
            if (
                not isinstance(row, int)
                or not 0 <= row < len(mapping)
                or chunk_id != mapping[row]["unified_chunk_id"]
                or candidate.get("evidence_text") != evidence[row]["text"]
                or chunk_id in saved_by_id
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or any(
                    candidate.get(field) != mapping[row].get(field)
                    for field in MAPPING_FIELDS
                )
            ):
                raise ValueError(
                    f"{question['query_id']} saved reranker candidate is invalid."
                )
            saved_by_id[chunk_id] = candidate
        for rank, hit in enumerate(reranked_saved.get("reranked_top_10", []), start=1):
            candidate = saved_by_id.get(hit.get("unified_chunk_id"))
            if (
                candidate is None
                or hit.get("reranked_rank") != rank
                or hit.get("row_index") != candidate.get("row_index")
                or hit.get("evidence_text") != candidate.get("evidence_text")
            ):
                raise ValueError(
                    f"{question['query_id']} existing reranked top-10 mapping mismatch."
                )

    try:
        index = faiss.read_index(str(INDEX_FILE))
    except Exception as error:
        raise ValueError(f"Could not load persisted FAISS index: {error}") from error
    if not isinstance(index, faiss.IndexFlatIP):
        raise ValueError(f"Expected IndexFlatIP, got {type(index).__name__}.")
    dimension = int(embedding_summary.get("embedding_dimension", -1))
    if index.ntotal != len(mapping) or index.d != dimension:
        raise ValueError("FAISS index dimensions or rows do not match its mapping.")
    embeddings = np.load(EMBEDDINGS_FILE, mmap_mode="r", allow_pickle=False)
    if (
        embeddings.shape != (len(mapping), dimension)
        or embeddings.dtype != np.float32
    ):
        raise ValueError("Embedding matrix shape/dtype does not match the validated corpus.")
    for start in range(0, embeddings.shape[0], 256):
        batch = np.asarray(embeddings[start : start + 256])
        if not np.isfinite(batch).all():
            raise ValueError(f"Embedding matrix has non-finite values near row {start}.")
        if not np.allclose(
            np.linalg.norm(batch, axis=1), 1.0, atol=1e-4, rtol=1e-4
        ):
            raise ValueError(f"Embedding matrix is not normalized near row {start}.")

    return {
        "index": index,
        "mapping": mapping,
        "evidence": evidence,
        "questions": questions,
        "faiss_baseline": faiss_baseline,
        "reranked_baseline": reranked_baseline,
        "reranking_summary": reranking_summary,
        "bm25_audit": audit_records[2:],
        "bm25_audit_metadata": audit_records[0],
        "embedding_summary": embedding_summary,
        "index_summary": index_summary,
        "input_hashes": hashes,
    }


def encode_queries(
    questions: list[dict[str, Any]], revision: str, dimension: int
) -> np.ndarray:
    model = SentenceTransformer(RETRIEVAL_MODEL, revision=revision, device="cpu")
    query_texts = [QUERY_INSTRUCTION + item["query"] for item in questions]
    vectors = model.encode(
        query_texts,
        batch_size=QUERY_BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
        precision="float32",
    )
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if vectors.shape != (len(questions), dimension):
        raise ValueError(
            f"Query embedding shape {vectors.shape}; expected "
            f"({len(questions)}, {dimension})."
        )
    if not np.isfinite(vectors).all():
        raise ValueError("Query embeddings contain non-finite values.")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4, rtol=1e-4):
        raise ValueError("Query embeddings are not L2-normalized.")
    return vectors


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


class BM25Index:
    """BM25 Okapi scorer matching the existing coverage audit implementation."""

    def __init__(
        self, documents: list[str], k1: float = BM25_K1, b: float = BM25_B
    ) -> None:
        self.k1 = k1
        self.b = b
        self.document_terms = [Counter(tokenize(text)) for text in documents]
        self.document_lengths = [sum(counts.values()) for counts in self.document_terms]
        self.document_count = len(documents)
        self.average_length = (
            sum(self.document_lengths) / self.document_count
            if self.document_count
            else 0.0
        )
        document_frequency: Counter[str] = Counter()
        for counts in self.document_terms:
            document_frequency.update(counts.keys())
        self.idf = {
            term: math.log(
                1.0
                + (self.document_count - frequency + 0.5) / (frequency + 0.5)
            )
            for term, frequency in document_frequency.items()
        }

    def search(self, query: str, limit: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        if not self.average_length:
            return []
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for row_index, counts in enumerate(self.document_terms):
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                length_norm = (
                    1.0
                    - self.b
                    + self.b
                    * self.document_lengths[row_index]
                    / self.average_length
                )
                scores[row_index] += (
                    idf
                    * frequency
                    * (self.k1 + 1.0)
                    / (frequency + self.k1 * length_norm)
                )
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [(row, score) for row, score in ranked[:limit] if score > 0]


def validate_saved_bm25(
    query_id: str,
    actual: list[tuple[int, float]],
    audit_record: dict[str, Any],
    mapping: list[dict[str, Any]],
) -> None:
    expected = audit_record.get("bm25_top_30", [])
    comparison_count = min(len(actual), len(expected))
    for rank, ((row, score), stored) in enumerate(
        zip(actual[:comparison_count], expected[:comparison_count]), start=1
    ):
        if (
            stored.get("row_index") != row
            or stored.get("unified_chunk_id") != mapping[row]["unified_chunk_id"]
            or stored.get("rank") != rank
            or abs(float(stored.get("score")) - score) > SCORE_TOLERANCE
        ):
            raise ValueError(
                f"{query_id} BM25 retrieval differs from saved coverage audit at rank {rank}."
            )


def make_candidate(
    row_index: int,
    mapping: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    hit = {field: mapping[row_index].get(field) for field in MAPPING_FIELDS}
    hit.update(
        {
            "row_index": row_index,
            "evidence_text": evidence[row_index]["text"],
            "faiss_rank": None,
            "faiss_score": None,
            "bm25_rank": None,
            "bm25_score": None,
            "rrf_score": 0.0,
            "cross_encoder_score": None,
            "reranked_rank": None,
        }
    )
    return hit


def build_retrieval_candidates(
    inputs: dict[str, Any],
    vectors: np.ndarray,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    index = inputs["index"]
    mapping = inputs["mapping"]
    evidence = inputs["evidence"]
    questions = inputs["questions"]
    dimension = int(inputs["embedding_summary"]["embedding_dimension"])
    if vectors.shape != (len(questions), dimension):
        raise ValueError("Query embeddings have unexpected dimensions.")

    bm25 = BM25Index(
        [record["text"] for record in evidence],
        k1=BM25_K1,
        b=BM25_B,
    )
    dense_scores, dense_rows = index.search(
        vectors, min(args.candidate_pool_size, index.ntotal)
    )
    query_results: list[dict[str, Any]] = []
    fused_candidate_count = 0
    for query_index, question in enumerate(questions):
        faiss_hits: list[dict[str, Any]] = []
        faiss_by_row: dict[int, tuple[int, float]] = {}
        for rank, (score_value, row_value) in enumerate(
            zip(dense_scores[query_index], dense_rows[query_index]), start=1
        ):
            row = int(row_value)
            if not 0 <= row < len(mapping):
                raise ValueError(f"FAISS returned invalid row {row}.")
            score = float(score_value)
            if not math.isfinite(score):
                raise ValueError(f"FAISS returned non-finite score for {question['query_id']}.")
            faiss_by_row[row] = (rank, score)
            hit = make_candidate(row, mapping, evidence)
            hit["faiss_rank"] = rank
            hit["faiss_score"] = score
            faiss_hits.append(hit)

        saved_faiss_candidates = sorted(
            inputs["reranked_baseline"][query_index]["candidate_results"],
            key=lambda hit: hit["original_faiss_rank"],
        )
        if len(saved_faiss_candidates) != min(30, index.ntotal):
            raise ValueError(
                f"{question['query_id']} saved FAISS candidate baseline has "
                f"{len(saved_faiss_candidates)} rows."
            )
        fresh_order = [
            (int(row), float(score))
            for row, score in zip(
                dense_rows[query_index], dense_scores[query_index]
            )
        ]
        for rank, ((row, score), stored) in enumerate(
            zip(fresh_order[: len(saved_faiss_candidates)], saved_faiss_candidates),
            start=1,
        ):
            if (
                stored.get("row_index") != row
                or stored.get("original_faiss_rank") != rank
                or stored.get("unified_chunk_id") != mapping[row]["unified_chunk_id"]
                or abs(float(stored.get("original_faiss_score")) - score)
                > SCORE_TOLERANCE
            ):
                raise ValueError(
                    f"{question['query_id']} fresh FAISS candidate differs from "
                    f"saved reranking baseline at rank {rank}."
                )

        bm25_ranked = bm25.search(question["query"], args.candidate_pool_size)
        validate_saved_bm25(
            question["query_id"],
            bm25_ranked,
            inputs["bm25_audit"][query_index],
            mapping,
        )
        bm25_by_row = {
            row: (rank, float(score))
            for rank, (row, score) in enumerate(bm25_ranked, start=1)
        }
        candidate_rows = set(faiss_by_row) | set(bm25_by_row)
        candidates: list[dict[str, Any]] = []
        for row in candidate_rows:
            hit = make_candidate(row, mapping, evidence)
            dense = faiss_by_row.get(row)
            lexical = bm25_by_row.get(row)
            if dense:
                hit["faiss_rank"], hit["faiss_score"] = dense
                hit["rrf_score"] += args.faiss_weight / (args.rrf_k + dense[0])
            if lexical:
                hit["bm25_rank"], hit["bm25_score"] = lexical
                hit["rrf_score"] += args.bm25_weight / (args.rrf_k + lexical[0])
            candidates.append(hit)
        candidates.sort(
            key=lambda hit: (
                -hit["rrf_score"],
                hit["faiss_rank"] if hit["faiss_rank"] is not None else 10**9,
                hit["bm25_rank"] if hit["bm25_rank"] is not None else 10**9,
                hit["unified_chunk_id"],
            )
        )
        for fusion_rank, hit in enumerate(candidates, start=1):
            hit["fusion_rank"] = fusion_rank
        if len({hit["unified_chunk_id"] for hit in candidates}) != len(candidates):
            raise ValueError(f"{question['query_id']} has duplicate fused chunk IDs.")
        fused_candidate_count += len(candidates)

        query_results.append(
            {
                **question,
                "faiss_candidate_count": len(faiss_hits),
                "bm25_candidate_count": len(bm25_ranked),
                "fused_candidate_count": len(candidates),
                "faiss_candidates": faiss_hits,
                "bm25_candidates": [
                    {
                        **make_candidate(row, mapping, evidence),
                        "rank": rank,
                        "bm25_rank": rank,
                        "bm25_score": float(score),
                    }
                    for rank, (row, score) in enumerate(bm25_ranked, start=1)
                ],
                "fused_candidates": candidates,
            }
        )
    return query_results, {
        "fused_candidate_count_total": fused_candidate_count,
        "candidate_pool_size": args.candidate_pool_size,
        "rrf_k": args.rrf_k,
        "faiss_weight": args.faiss_weight,
        "bm25_weight": args.bm25_weight,
        "bm25_k1": BM25_K1,
        "bm25_b": BM25_B,
        "bm25_implementation": "Okapi BM25 matching retrieval_coverage_audit.py",
    }


def rerank_fused_candidates(
    query_results: list[dict[str, Any]],
    reranked_baseline: list[dict[str, Any]],
    expected_reranker_revision: str | None,
    args: argparse.Namespace,
    device: str,
    batch_size: int,
    warnings_out: list[str],
) -> dict[str, Any]:
    model = CrossEncoder(RERANKER_MODEL, device=device)
    model_limit, limit_evidence = reranker_utils.detect_actual_max_length(model)
    pairs: list[tuple[str, str]] = []
    owners: list[tuple[int, int]] = []
    window_counts: dict[tuple[int, int], int] = {}
    windowed_count = 0
    reused_candidate_count = 0
    reused_window_count = 0
    new_candidate_count = 0
    cached_scores: dict[tuple[int, int], tuple[float, list[float]]] = {}
    if expected_reranker_revision and getattr(
        model.model.config, "_commit_hash", None
    ) != expected_reranker_revision:
        raise ValueError("Loaded Cross-Encoder revision differs from saved reranking run.")
    model_revision = getattr(model.model.config, "_commit_hash", None)
    resumable_scores: dict[tuple[str, str], dict[str, Any]] = {}
    if SCORING_CACHE_FILE.is_file():
        for item in read_jsonl(SCORING_CACHE_FILE):
            key = (item.get("query_id"), item.get("unified_chunk_id"))
            if (
                item.get("model_revision") != model_revision
                or not isinstance(key[0], str)
                or not isinstance(key[1], str)
                or key in resumable_scores
            ):
                raise ValueError("Scoring cache contains a revision mismatch or duplicate key.")
            resumable_scores[key] = item
    for query_index, (result, baseline) in enumerate(
        zip(query_results, reranked_baseline)
    ):
        existing_by_id = {
            candidate["unified_chunk_id"]: candidate
            for candidate in baseline["candidate_results"]
        }
        for candidate_index, candidate in enumerate(result["fused_candidates"]):
            cached = existing_by_id.get(candidate["unified_chunk_id"])
            if cached is None:
                cached = resumable_scores.get(
                    (result["query_id"], candidate["unified_chunk_id"])
                )
                if cached is not None and (
                    cached.get("query") != result["query"]
                    or cached.get("evidence_text_sha256")
                    != hashlib.sha256(
                        candidate["evidence_text"].encode("utf-8")
                    ).hexdigest()
                ):
                    raise ValueError(
                        f"{result['query_id']} resumable score cache text mismatch."
                    )
            if cached is None:
                continue
            cached_row = cached.get("row_index")
            if cached_row is None:
                cached_row = candidate["row_index"]
            if cached_row != candidate["row_index"] or (
                cached.get("evidence_text") is not None
                and cached.get("evidence_text") != candidate["evidence_text"]
            ):
                raise ValueError(
                    f"{result['query_id']} cached reranker candidate provenance mismatch."
                )
            window_scores = cached.get(
                "reranker_window_scores", cached.get("cross_encoder_window_scores")
            )
            score = cached.get("reranker_score", cached.get("cross_encoder_score"))
            cached_window_count = cached.get(
                "reranker_window_count", cached.get("cross_encoder_window_count")
            )
            if (
                not isinstance(window_scores, list)
                or not window_scores
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or any(
                    not isinstance(value, (int, float)) or not math.isfinite(value)
                    for value in window_scores
                )
                or len(window_scores) != cached_window_count
                or abs(max(window_scores) - score) > SCORE_TOLERANCE
            ):
                raise ValueError(
                    f"{result['query_id']} cached reranker score is invalid."
                )
            cached_scores[(query_index, candidate_index)] = (
                float(score),
                [float(value) for value in window_scores],
            )
            window_counts[(query_index, candidate_index)] = len(window_scores)
            reused_candidate_count += 1
            reused_window_count += len(window_scores)
            if len(window_scores) > 1:
                windowed_count += 1
            candidate["cross_encoder_score"] = float(score)
            candidate["cross_encoder_window_count"] = len(window_scores)
            candidate["cross_encoder_window_scores"] = [
                float(value) for value in window_scores
            ]

    window_total = reused_window_count
    for query_index, result in enumerate(query_results):
        for candidate_index, candidate in enumerate(result["fused_candidates"]):
            if (query_index, candidate_index) in cached_scores:
                continue
            windows = reranker_utils.split_passage_windows(
                result["query"],
                candidate["evidence_text"],
                model.tokenizer,
                model_limit,
            )
            window_counts[(query_index, candidate_index)] = len(windows)
            window_total += len(windows)
            new_candidate_count += 1
            if len(windows) > 1:
                windowed_count += 1
            for window in windows:
                pairs.append((result["query"], window))
                owners.append((query_index, candidate_index))

    scores, active_device, effective_batch_size, batch_sizes = (
        reranker_utils.score_pairs_safely(
            model, pairs, batch_size, device, warnings_out
        ) if pairs else (
            np.asarray([], dtype=np.float32),
            device,
            batch_size,
            [],
        )
    )
    by_owner: dict[tuple[int, int], list[float]] = defaultdict(list)
    for owner, score in zip(owners, scores):
        by_owner[owner].append(float(score))

    cache_entries = list(resumable_scores.values())
    candidate_by_owner = {
        (query_index, candidate_index): candidate
        for query_index, result in enumerate(query_results)
        for candidate_index, candidate in enumerate(result["fused_candidates"])
    }
    for owner, window_scores in by_owner.items():
        query_index, candidate_index = owner
        result = query_results[query_index]
        candidate = candidate_by_owner[owner]
        cache_entries.append(
            {
                "query_id": result["query_id"],
                "query": result["query"],
                "unified_chunk_id": candidate["unified_chunk_id"],
                "row_index": candidate["row_index"],
                "evidence_text_sha256": hashlib.sha256(
                    candidate["evidence_text"].encode("utf-8")
                ).hexdigest(),
                "model_revision": model_revision,
                "cross_encoder_score": max(window_scores),
                "cross_encoder_window_count": len(window_scores),
                "cross_encoder_window_scores": window_scores,
            }
        )
    with SCORING_CACHE_FILE.open("w", encoding="utf-8", newline="\n") as file:
        for item in cache_entries:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")

    for query_index, result in enumerate(query_results):
        ranked = result["fused_candidates"]
        for candidate_index, candidate in enumerate(ranked):
            if (query_index, candidate_index) in cached_scores:
                continue
            window_scores = by_owner[(query_index, candidate_index)]
            expected = window_counts[(query_index, candidate_index)]
            if len(window_scores) != expected or not window_scores:
                raise ValueError(
                    f"{result['query_id']} candidate lacks one or more scored windows."
                )
            candidate["cross_encoder_score"] = max(window_scores)
            candidate["cross_encoder_window_count"] = expected
            candidate["cross_encoder_window_scores"] = window_scores
        ranked.sort(
            key=lambda hit: (
                -hit["cross_encoder_score"],
                -hit["rrf_score"],
                hit["unified_chunk_id"],
            )
        )
        for rank, candidate in enumerate(ranked, start=1):
            candidate["reranked_rank"] = rank
        result["hybrid_reranked_top_10"] = ranked[: args.final_k]

    return {
        "model_name": RERANKER_MODEL,
        "model_revision": model_revision,
        "score_type": "raw pre-sigmoid cross-encoder logit; not a probability or relevance label",
        "device_requested": device,
        "device_used": active_device,
        "token_limit": model_limit,
        "token_limit_evidence": limit_evidence,
        "candidate_pairs_scored": sum(
            len(result["fused_candidates"]) for result in query_results
        ),
        "candidate_pairs_scored_this_run": len(
            {
                (query_index, candidate_index)
                for query_index, candidate_index in owners
            }
        ),
        "candidate_pairs_reused_from_existing_reranking": reused_candidate_count,
        "candidate_pairs_reused_from_scoring_cache": sum(
            1
            for result in query_results
            for candidate in result["fused_candidates"]
            if (result["query_id"], candidate["unified_chunk_id"])
            in resumable_scores
        ),
        "windowed_candidate_pairs": windowed_count,
        "scored_passage_windows": window_total,
        "scored_passage_windows_this_run": len(pairs),
        "window_overlap_tokens": reranker_utils.WINDOW_OVERLAP_TOKENS,
        "pair_tokenization_safety_margin": reranker_utils.PAIR_TOKENIZATION_SAFETY_MARGIN,
        "window_score_aggregation": "maximum raw pre-sigmoid score over overlapping windows",
        "initial_batch_size": batch_size,
        "effective_batch_size": effective_batch_size,
        "batch_sizes_used": batch_sizes,
        "warnings": warnings_out,
    }


def validate_fused_results(
    query_results: list[dict[str, Any]],
    mapping: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    candidate_pool_size: int,
    final_k: int,
) -> list[str]:
    failures: list[str] = []
    for result in query_results:
        fused = result["fused_candidates"]
        ids = [candidate.get("unified_chunk_id") for candidate in fused]
        expected_unique = {
            candidate.get("unified_chunk_id")
            for candidate in result["faiss_candidates"]
        } | {
            candidate.get("unified_chunk_id")
            for candidate in result["bm25_candidates"]
        }
        if len(ids) != len(set(ids)) or set(ids) != expected_unique:
            failures.append(f"{result['query_id']} fusion deduplication/set mismatch.")
        if len(result["faiss_candidates"]) != min(candidate_pool_size, len(mapping)):
            failures.append(f"{result['query_id']} FAISS pool size mismatch.")
        if len(result["bm25_candidates"]) > candidate_pool_size:
            failures.append(f"{result['query_id']} BM25 pool exceeds requested size.")
        if len(result["hybrid_reranked_top_10"]) != min(final_k, len(fused)):
            failures.append(f"{result['query_id']} final result count mismatch.")
        seen_rows: set[int] = set()
        fusion_ranks = [candidate.get("fusion_rank") for candidate in fused]
        for expected_rank, hit in enumerate(fused, start=1):
            row = hit.get("row_index")
            if not isinstance(row, int) or not 0 <= row < len(mapping):
                failures.append(f"{result['query_id']} invalid evidence row {row}.")
                continue
            if row in seen_rows:
                failures.append(f"{result['query_id']} duplicated candidate row {row}.")
            seen_rows.add(row)
            if hit.get("unified_chunk_id") != mapping[row].get("unified_chunk_id"):
                failures.append(f"{result['query_id']} candidate ID mismatch.")
            if any(hit.get(field) != mapping[row].get(field) for field in MAPPING_FIELDS):
                failures.append(f"{result['query_id']} candidate provenance mismatch.")
            if hit.get("evidence_text") != evidence[row].get("text"):
                failures.append(f"{result['query_id']} candidate text mismatch.")
            for score_field in ("rrf_score", "cross_encoder_score"):
                value = hit.get(score_field)
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    failures.append(f"{result['query_id']} invalid {score_field}.")
        if sorted(fusion_ranks) != list(range(1, len(fused) + 1)):
            failures.append(f"{result['query_id']} invalid RRF fusion ranks.")
        final_ids = [
            hit.get("unified_chunk_id")
            for hit in result["hybrid_reranked_top_10"]
        ]
        if len(final_ids) != len(set(final_ids)):
            failures.append(f"{result['query_id']} final results contain duplicates.")
    return failures


def top_n(hits: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    return hits[:n]


def rank_map(hits: list[dict[str, Any]], id_key: str = "unified_chunk_id") -> dict[str, int]:
    return {hit[id_key]: hit["rank"] for hit in hits}


def build_comparison(
    query_results: list[dict[str, Any]],
    faiss_baseline: list[dict[str, Any]],
    reranked_baseline: list[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "query_count": len(query_results),
        "hybrid_top1_changed_vs_faiss_count": 0,
        "hybrid_top1_changed_vs_existing_reranked_count": 0,
        "hybrid_top10_result_count": 0,
        "focus_queries": {},
    }
    for result, baseline, reranked in zip(
        query_results, faiss_baseline, reranked_baseline
    ):
        qid = result["query_id"]
        methods = {
            "faiss_only": [
                {
                    **hit,
                    "rank": hit["rank"],
                    "comparison_score": hit["similarity_score"],
                    "score_type": "BGE-small cosine similarity via IndexFlatIP",
                }
                for hit in baseline["top_10"]
            ],
            "faiss_plus_existing_reranker": [
                {
                    **hit,
                    "rank": hit["reranked_rank"],
                    "comparison_score": hit["reranker_score"],
                    "score_type": "raw CrossEncoder pre-sigmoid logit",
                }
                for hit in reranked["reranked_top_10"]
            ],
            "bm25_only": [
                {
                    **hit,
                    "rank": hit["rank"],
                    "comparison_score": hit["bm25_score"],
                    "score_type": "Okapi BM25 score",
                }
                for hit in result["bm25_candidates"][: args.final_k]
            ],
            "hybrid_plus_reranker": [
                {
                    **hit,
                    "rank": hit["reranked_rank"],
                    "comparison_score": hit["cross_encoder_score"],
                    "score_type": "raw CrossEncoder pre-sigmoid logit",
                }
                for hit in result["hybrid_reranked_top_10"]
            ],
        }
        for method_name, hits in methods.items():
            for hit in hits:
                if method_name == "hybrid_plus_reranker":
                    compared_faiss_rank = hit.get("faiss_rank")
                    compared_faiss_score = hit.get("faiss_score")
                elif method_name == "faiss_only":
                    compared_faiss_rank = hit["rank"]
                    compared_faiss_score = hit["similarity_score"]
                elif method_name == "faiss_plus_existing_reranker":
                    compared_faiss_rank = hit.get("original_faiss_rank")
                    compared_faiss_score = hit.get("original_faiss_score")
                else:
                    compared_faiss_rank = None
                    compared_faiss_score = None
                rows.append(
                    {
                        "query_id": qid,
                        "query": result["query"],
                        "category": result.get("category"),
                        "retrieval_method": method_name,
                        "rank": hit["rank"],
                        "score": hit["comparison_score"],
                        "score_type": hit["score_type"],
                        "unified_chunk_id": hit["unified_chunk_id"],
                        "original_chunk_id": hit.get("original_chunk_id"),
                        "source_type": hit.get("source_type"),
                        "source_document_name": hit.get("source_document_name"),
                        "source_section": hit.get("source_section"),
                        "page_numbers": hit.get("page_numbers"),
                        "generic_drug_names": hit.get("generic_drug_names"),
                        "active_ingredients": hit.get("active_ingredients"),
                        "product_name": hit.get("product_name"),
                        "set_id": hit.get("set_id"),
                        "source_url": hit.get("source_url"),
                        "faiss_rank": compared_faiss_rank,
                        "faiss_score": compared_faiss_score,
                        "bm25_rank": hit.get("bm25_rank"),
                        "bm25_score": hit.get("bm25_score"),
                        "rrf_score": (
                            hit.get("rrf_score")
                            if method_name == "hybrid_plus_reranker"
                            else None
                        ),
                        "cross_encoder_score": hit.get("cross_encoder_score")
                        if method_name.startswith("hybrid")
                        else hit.get("reranker_score"),
                        "evidence_text": hit.get("evidence_text"),
                    }
                )

        faiss_ids = [hit["unified_chunk_id"] for hit in methods["faiss_only"]]
        existing_rerank_ids = [
            hit["unified_chunk_id"]
            for hit in methods["faiss_plus_existing_reranker"]
        ]
        hybrid_hits = methods["hybrid_plus_reranker"]
        hybrid_ids = [hit["unified_chunk_id"] for hit in hybrid_hits]
        summary["hybrid_top10_result_count"] += len(hybrid_ids)
        if faiss_ids and hybrid_ids and faiss_ids[0] != hybrid_ids[0]:
            summary["hybrid_top1_changed_vs_faiss_count"] += 1
        if (
            existing_rerank_ids
            and hybrid_ids
            and existing_rerank_ids[0] != hybrid_ids[0]
        ):
            summary["hybrid_top1_changed_vs_existing_reranked_count"] += 1
        if qid in FOCUS_QUERY_IDS:
            summary["focus_queries"][qid] = {
                "query": result["query"],
                "top_results": {
                    method: [
                        {
                            "rank": hit["rank"],
                            "unified_chunk_id": hit["unified_chunk_id"],
                            "source_document_name": hit.get("source_document_name"),
                            "source_section": hit.get("source_section"),
                            "page_numbers": hit.get("page_numbers"),
                            "score": hit["comparison_score"],
                            "score_type": hit["score_type"],
                            "faiss_rank": (
                                hit["rank"]
                                if method == "faiss_only"
                                else hit.get("original_faiss_rank")
                                if method == "faiss_plus_existing_reranker"
                                else hit.get("faiss_rank")
                                if method == "hybrid_plus_reranker"
                                else None
                            ),
                            "bm25_rank": (
                                hit["rank"]
                                if method == "bm25_only"
                                else hit.get("bm25_rank")
                                if method == "hybrid_plus_reranker"
                                else None
                            ),
                            "rrf_score": (
                                hit.get("rrf_score")
                                if method == "hybrid_plus_reranker"
                                else None
                            ),
                        }
                        for hit in hits[:5]
                    ]
                    for method, hits in methods.items()
                },
            }
    return rows, summary


def write_comparison_csv(rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("No comparison rows to write.")
    with COMPARISON_FILE.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_results_jsonl(
    query_results: list[dict[str, Any]],
    configuration: dict[str, Any],
    reranker_summary: dict[str, Any],
    comparisons: dict[str, Any],
    validation_failures: list[str],
    processing_seconds: float,
) -> None:
    with RESULTS_FILE.open("w", encoding="utf-8", newline="\n") as file:
        file.write(
            json.dumps(
                {
                    "record_type": "processing_summary",
                    "configuration": configuration,
                    "reranker": reranker_summary,
                    "comparison": comparisons,
                    "processing_time_seconds": round(processing_seconds, 3),
                    "validation_failures": validation_failures,
                    "human_relevance_labels_assigned": False,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        for result in query_results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")


def build_report(
    query_results: list[dict[str, Any]],
    comparisons: dict[str, Any],
    configuration: dict[str, Any],
    reranker_summary: dict[str, Any],
    failures: list[str],
) -> str:
    lines = [
        "# CardioGuide hybrid retrieval experiment",
        "",
        "## Run configuration",
        "",
        f"- Queries: **{len(query_results)}**",
        f"- Corpus records: **1,422**",
        f"- Independent candidate pool per retriever: **{configuration['candidate_pool_size']}**",
        f"- BM25 candidates: **{configuration['bm25_candidate_count_total']}**",
        f"- FAISS candidates: **{configuration['faiss_candidate_count_total']}**",
        f"- Fused candidates: **{configuration['fused_candidate_count_total']}**",
        f"- RRF: `score = w_faiss/(k + FAISS rank) + w_bm25/(k + BM25 rank)`, "
        f"`k={configuration['rrf_k']}`, weights FAISS={configuration['faiss_weight']}, "
        f"BM25={configuration['bm25_weight']}",
        f"- Final results per query: **{configuration['final_k']}**",
        f"- Cross-Encoder: `{reranker_summary['model_name']}` "
        f"(revision `{reranker_summary['model_revision']}`)",
        f"- Device: **{reranker_summary['device_used']}**",
        f"- Reranker max pair token length: **{reranker_summary['token_limit']}**",
        f"- Fused candidate pairs scored: **{reranker_summary['candidate_pairs_scored']}**; "
        f"passage windows: **{reranker_summary['scored_passage_windows']}**",
        "",
        "RRF scores, BM25 scores, dense similarity scores, and Cross-Encoder logits are on different scales and are not directly comparable. Cross-Encoder outputs are raw pre-sigmoid scores, not probabilities. This experiment assigns no relevance labels and reports no validated precision, recall, MRR, or nDCG.",
        "",
        "## Automated ranking observations",
        "",
        f"- Hybrid top-1 differed from FAISS-only top-1 for "
        f"**{comparisons['hybrid_top1_changed_vs_faiss_count']} / {comparisons['query_count']}** queries.",
        f"- Hybrid top-1 differed from the existing FAISS + Cross-Encoder top-1 for "
        f"**{comparisons['hybrid_top1_changed_vs_existing_reranked_count']} / {comparisons['query_count']}** queries.",
        "- These counts describe rank changes only; they do not establish relevance improvements.",
        "",
        "## Focus query comparisons",
        "",
    ]
    for query_id in FOCUS_QUERY_IDS:
        item = comparisons["focus_queries"].get(query_id)
        if item is None:
            lines.extend([f"### {query_id}", "", "Query result unavailable.", ""])
            continue
        lines.extend(
            [
                f"### {query_id}",
                "",
                f"Query: {item['query']}",
                "",
                "| Method | Rank | Evidence ID | Source | Section / pages | Score | Score type | FAISS rank | BM25 rank | RRF |",
                "|---|---:|---|---|---|---:|---|---:|---:|---:|",
            ]
        )
        for method, hits in item["top_results"].items():
            for hit in hits:
                source = hit.get("source_document_name") or "—"
                section = hit.get("source_section") or ""
                pages = hit.get("page_numbers")
                location = section or (f"pages {pages}" if pages else "—")
                rrf_value = (
                    f"{hit['rrf_score']:.6f}"
                    if hit["rrf_score"] is not None
                    else "—"
                )
                lines.append(
                    f"| {method} | {hit['rank']} | `{hit['unified_chunk_id']}` | "
                    f"{source} | {location} | {hit['score']:.6f} | "
                    f"{hit['score_type']} | "
                    f"{hit['faiss_rank'] if hit['faiss_rank'] is not None else '—'} | "
                    f"{hit['bm25_rank'] if hit['bm25_rank'] is not None else '—'} | "
                    f"{rrf_value} |"
                )
        lines.append("")

    lines.extend(
        [
            "## Method and validation",
            "",
            "- FAISS and BM25 retrieved their candidate lists independently from the same 1,422 evidence records.",
            "- Candidate lists were merged by `unified_chunk_id`; each fused record retains both retriever ranks/scores when present and has `null` values for an absent retriever.",
            "- RRF ordering used only ranks and configured weights; BM25 and cosine scores were not added directly.",
            "- The fused candidate union was reranked with `BAAI/bge-reranker-base`; long passages used the existing overlapping token-window strategy and maximum window logit.",
            "- Existing FAISS top-10, FAISS + Cross-Encoder top-10, and BM25 top-10 are included as comparison baselines.",
            "- The saved BM25 audit rankings and scores were checked against this run.",
            f"- Validation failures: **{len(failures)}**.",
            "- Unified corpus, embeddings, mapping, and FAISS index remained read-only; their hashes are checked before/after execution.",
            "",
            "## Limitations",
            "",
            "- No human relevance labels exist; rank changes are not quality metrics.",
            "- BM25 uses lowercase alphanumeric tokenization without stemming, stopword removal, or synonym expansion.",
            "- RRF depends on the chosen candidate pool, rank constant, and retriever weights; only one configured experiment is reported per run.",
            "- The Cross-Encoder can only rerank candidates retrieved by either FAISS or BM25.",
            "- US DailyMed labeling may not match products and approved instructions in India. Source and label-status uncertainty remain in provenance.",
            "",
        ]
    )
    lines.extend(
        [f"- {failure}" for failure in failures]
        if failures
        else ["All configured validation checks passed."]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    started = time.perf_counter()
    warnings_out: list[str] = []
    try:
        args = parse_args()
        validate_args(args)
        inputs = load_inputs()
        hashes_before = inputs["input_hashes"]
        query_vectors = encode_queries(
            inputs["questions"],
            inputs["embedding_summary"]["resolved_revision"],
            int(inputs["embedding_summary"]["embedding_dimension"]),
        )
        query_results, configuration = build_retrieval_candidates(
            inputs, query_vectors, args
        )
        device, device_note, batch_size = reranker_utils.choose_device()
        reranker_summary = rerank_fused_candidates(
            query_results,
            inputs["reranked_baseline"],
            inputs["reranking_summary"].get("reranker_revision"),
            args,
            device,
            batch_size,
            warnings_out,
        )
        failures = validate_fused_results(
            query_results,
            inputs["mapping"],
            inputs["evidence"],
            args.candidate_pool_size,
            args.final_k,
        )
        if len(query_results) != 58:
            failures.append(f"Expected 58 query results, found {len(query_results)}.")

        baseline_rows, comparisons = build_comparison(
            query_results,
            inputs["faiss_baseline"],
            inputs["reranked_baseline"],
            args,
        )
        configuration["faiss_candidate_count_total"] = sum(
            result["faiss_candidate_count"] for result in query_results
        )
        configuration["bm25_candidate_count_total"] = sum(
            result["bm25_candidate_count"] for result in query_results
        )
        configuration["final_k"] = args.final_k
        configuration["device_note"] = device_note
        configuration["query_embedding_model"] = RETRIEVAL_MODEL
        configuration["query_embedding_revision"] = inputs[
            "embedding_summary"
        ]["resolved_revision"]

        elapsed = time.perf_counter() - started
        write_results_jsonl(
            query_results,
            configuration,
            reranker_summary,
            comparisons,
            failures,
            elapsed,
        )
        write_comparison_csv(baseline_rows)
        REPORT_FILE.write_text(
            build_report(
                query_results,
                comparisons,
                configuration,
                reranker_summary,
                failures,
            ),
            encoding="utf-8",
        )

        hashes_after = {
            path.name: sha256_file(path) for path in input_files()
        }
        if hashes_before != hashes_after:
            failures.append("One or more protected input files changed during the run.")
        if failures:
            raise ValueError("; ".join(failures))

        summary = {
            "experiment": "FAISS + BM25 RRF + CrossEncoder",
            "configuration": configuration,
            "reranker": reranker_summary,
            "comparison": comparisons,
            "query_count": len(query_results),
            "comparison_csv_rows": len(baseline_rows),
            "processing_time_seconds": round(time.perf_counter() - started, 3),
            "human_relevance_labels_assigned": False,
            "validation": {
                "all_58_queries_processed": len(query_results) == 58,
                "fusion_deduplicated_by_unified_chunk_id": True,
                "provenance_and_evidence_text_validated": True,
                "scores_finite": True,
                "bm25_matches_saved_coverage_audit": True,
                "protected_input_hashes_unchanged": hashes_before == hashes_after,
                "failures": [],
            },
            "protected_input_sha256": hashes_after,
            "warnings": warnings_out,
        }
        SUMMARY_FILE.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if SCORING_CACHE_FILE.exists():
            SCORING_CACHE_FILE.unlink()
        print(
            f"Processed {len(query_results)} queries; "
            f"FAISS={configuration['faiss_candidate_count_total']}, "
            f"BM25={configuration['bm25_candidate_count_total']}, "
            f"fused={configuration['fused_candidate_count_total']} candidates."
        )
        print(
            f"Cross-Encoder: {reranker_summary['device_used']}, "
            f"{reranker_summary['candidate_pairs_scored']} candidate pairs, "
            f"{reranker_summary['scored_passage_windows']} windows."
        )
        print(
            "Hybrid top-1 changed: "
            f"{comparisons['hybrid_top1_changed_vs_faiss_count']}/58 vs FAISS; "
            f"{comparisons['hybrid_top1_changed_vs_existing_reranked_count']}/58 "
            "vs existing reranked."
        )
        print("Validation: passed.")
        print(f"Results: {RESULTS_FILE}")
        print(f"Comparison: {COMPARISON_FILE}")
        print(f"Report: {REPORT_FILE}")
        print(f"Summary: {SUMMARY_FILE}")
        return 0
    except Exception as error:
        print(f"Hybrid retrieval experiment failed: {error}", file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
