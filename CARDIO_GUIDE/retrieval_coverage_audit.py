"""Compare saved dense/reranked retrieval with BM25 and audit corpus terminology."""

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
from sentence_transformers import SentenceTransformer


PROJECT_FOLDER = Path(__file__).resolve().parent
EVIDENCE_FILE = PROJECT_FOLDER / "unified_evidence.jsonl"
INDEX_FILE = PROJECT_FOLDER / "cardioguide_evidence.faiss"
MAPPING_FILE = PROJECT_FOLDER / "embedding_mapping.jsonl"
EMBEDDINGS_FILE = PROJECT_FOLDER / "unified_embeddings.npy"
EMBEDDING_SUMMARY_FILE = PROJECT_FOLDER / "embedding_summary.json"
INDEX_SUMMARY_FILE = PROJECT_FOLDER / "faiss_index_summary.json"
QUESTIONS_FILE = PROJECT_FOLDER / "retrieval_eval_questions.json"
RERANKED_FILE = PROJECT_FOLDER / "retrieval_reranked_results.jsonl"
RERANKING_REPORT_FILE = PROJECT_FOLDER / "retrieval_reranking_report.md"

RESULTS_FILE = PROJECT_FOLDER / "retrieval_coverage_results.jsonl"
CSV_FILE = PROJECT_FOLDER / "retrieval_coverage_results.csv"
REPORT_FILE = PROJECT_FOLDER / "retrieval_coverage_report.md"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
QUERY_BATCH_SIZE = 16
FAISS_K = 30
RERANKED_K = 10
BM25_K = 30
BM25_K1 = 1.5
BM25_B = 0.75
SCORE_TOLERANCE = 1e-5

MAPPING_FIELDS = (
    "unified_chunk_id",
    "original_chunk_id",
    "source_type",
    "source_document_name",
    "source_section",
    "page_numbers",
    "generic_drug_names",
    "active_ingredients",
    "product_name",
    "set_id",
    "source_url",
    "label_status",
    "status_uncertainty",
    "selection_status",
    "review_flags",
    "ingredient_match",
)

TERM_PATTERNS = {
    "sodium": re.compile(r"\bsodium\b", re.IGNORECASE),
    "dietary_sodium": re.compile(r"\bdietary[\s-]+sodium\b", re.IGNORECASE),
    "salt": re.compile(r"\bsalt\b", re.IGNORECASE),
    "salt_intake": re.compile(r"\bsalt\s+intake\b", re.IGNORECASE),
    "sodium_restriction": re.compile(r"\bsodium\s+restriction\b", re.IGNORECASE),
    "salt_restriction": re.compile(r"\bsalt\s+restriction\b", re.IGNORECASE),
    "sodium_chloride": re.compile(r"\bsodium\s+chloride\b", re.IGNORECASE),
    "sodium_intake": re.compile(r"\bsodium\s+intake\b", re.IGNORECASE),
    "low_sodium": re.compile(r"\blow[\s-]+sodium\b", re.IGNORECASE),
    "added_salt": re.compile(r"\badded\s+salt\b", re.IGNORECASE),
}

DIETARY_CONTEXT_PATTERN = re.compile(
    r"\b(diet|dietary|food|foods|nutrition|intake|limit|limiting|"
    r"restrict|restriction|reduce|reduction|lower|low|salt)\b",
    re.IGNORECASE,
)

FOCUS_TARGETS = {
    "sodium-salt-02": {
        "label": "Daily sodium limit",
        "medication": None,
        "terms": re.compile(
            r"\b(sodium|salt)\b|dietary[\s-]+sodium|sodium[\s-]+intake",
            re.IGNORECASE,
        ),
    },
    "administration-02": {
        "label": "Rivaroxaban administration with food",
        "medication": re.compile(r"rivaroxaban", re.IGNORECASE),
        "terms": re.compile(
            r"\b(food|foods|meal|meals|eating|fed|fasted)\b", re.IGNORECASE
        ),
    },
    "warfarin-01": {
        "label": "Warfarin and dietary changes",
        "medication": re.compile(r"warfarin", re.IGNORECASE),
        "terms": re.compile(
            r"\b(food|foods|diet|dietary|vitamin\s*k|vegetable|leafy)\b",
            re.IGNORECASE,
        ),
    },
    "warnings-01": {
        "label": "Amiodarone warnings",
        "medication": re.compile(r"amiodarone", re.IGNORECASE),
        "terms": re.compile(
            r"\b(warning|warnings|precaution|precautions|toxicity|"
            r"pulmonary|hepatic|cardiac)\b",
            re.IGNORECASE,
        ),
    },
}


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read {path.name}: {error}") from error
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
                        f"{path.name} line {line_number} is not a JSON object."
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


def load_inputs() -> tuple[
    Any,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, str],
]:
    required = (
        EVIDENCE_FILE,
        INDEX_FILE,
        MAPPING_FILE,
        EMBEDDINGS_FILE,
        EMBEDDING_SUMMARY_FILE,
        INDEX_SUMMARY_FILE,
        QUESTIONS_FILE,
        RERANKED_FILE,
        RERANKING_REPORT_FILE,
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required audit input is missing: {path}")

    hashes = {path.name: sha256_file(path) for path in required}
    evidence = read_jsonl(EVIDENCE_FILE)
    mapping = read_jsonl(MAPPING_FILE)
    reranked = read_jsonl(RERANKED_FILE)
    embedding_summary = read_json(EMBEDDING_SUMMARY_FILE)
    index_summary = read_json(INDEX_SUMMARY_FILE)
    questions_value = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    if not isinstance(questions_value, list) or len(questions_value) != 58:
        raise ValueError(
            "Expected exactly 58 evaluation questions; "
            f"found {len(questions_value) if isinstance(questions_value, list) else 'invalid data'}."
        )
    questions = questions_value
    if any(not isinstance(item, dict) for item in questions):
        raise ValueError("Evaluation question dataset contains a non-object record.")
    if len(evidence) != 1422:
        raise ValueError(f"Expected 1,422 evidence records; found {len(evidence)}.")
    if len(mapping) != len(evidence):
        raise ValueError("Embedding mapping and evidence row counts differ.")
    if len(reranked) != len(questions):
        raise ValueError("Reranked result count does not match query count.")
    if embedding_summary.get("model_name") != MODEL_NAME:
        raise ValueError("Embedding summary does not identify the expected BGE model.")
    revision = embedding_summary.get("resolved_revision")
    if not isinstance(revision, str) or not revision:
        raise ValueError("Embedding summary has no resolved model revision.")
    if index_summary.get("index_type") != "faiss.IndexFlatIP":
        raise ValueError("Existing FAISS index is not IndexFlatIP.")
    if index_summary.get("model_revision") != revision:
        raise ValueError("FAISS and passage embedding model revisions differ.")

    question_ids = [item.get("query_id") for item in questions]
    reranked_ids = [item.get("query_id") for item in reranked]
    if (
        any(not isinstance(item.get("query"), str) or not item["query"].strip()
               for item in questions)
        or len(question_ids) != len(set(question_ids))
        or question_ids != reranked_ids
    ):
        raise ValueError("Evaluation questions and reranked results do not align.")

    try:
        index = faiss.read_index(str(INDEX_FILE))
    except Exception as error:
        raise ValueError(f"Could not load persisted FAISS index: {error}") from error
    if not isinstance(index, faiss.IndexFlatIP):
        raise ValueError(f"Expected IndexFlatIP, got {type(index).__name__}.")
    dimension = embedding_summary.get("embedding_dimension")
    if index.ntotal != len(mapping) or index.ntotal != len(evidence):
        raise ValueError("FAISS index, mapping, and evidence row counts differ.")
    if index.d != dimension:
        raise ValueError("FAISS dimension differs from the embedding summary.")

    ids = [row.get("unified_chunk_id") for row in mapping]
    if ids != [row.get("unified_chunk_id") for row in evidence]:
        raise ValueError("Mapping row IDs/order do not match the evidence corpus.")
    if len(ids) != len(set(ids)) or any(not isinstance(item, str) for item in ids):
        raise ValueError("Mapping IDs are missing, malformed, or duplicated.")
    for row_index, (mapped, source) in enumerate(zip(mapping, evidence)):
        if any(mapped.get(field) != source.get(field) for field in MAPPING_FIELDS):
            raise ValueError(
                f"Mapping provenance mismatch at corpus row {row_index}."
            )
        if not isinstance(source.get("text"), str) or not source["text"].strip():
            raise ValueError(f"Evidence text is empty at corpus row {row_index}.")

    for query, saved in zip(questions, reranked):
        if len(saved.get("candidate_results", [])) != FAISS_K:
            raise ValueError(
                f"{query['query_id']} does not contain 30 saved FAISS candidates."
            )
        if len(saved.get("reranked_top_10", [])) != RERANKED_K:
            raise ValueError(
                f"{query['query_id']} does not contain 10 reranked results."
            )
        if query["query_id"] != saved["query_id"] or query["query"] != saved["query"]:
            raise ValueError(f"Saved reranked query mismatch: {query['query_id']}.")

    return index, mapping, evidence, questions, reranked, embedding_summary, hashes


def encode_queries(
    questions: list[dict[str, Any]], revision: str, dimension: int
) -> np.ndarray:
    model = SentenceTransformer(MODEL_NAME, revision=revision, device="cpu")
    texts = [QUERY_INSTRUCTION + item["query"] for item in questions]
    vectors = model.encode(
        texts,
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
        raise ValueError("Query embeddings contain NaN or infinite values.")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4, rtol=1e-4):
        raise ValueError("Query embeddings are not L2-normalized.")
    return vectors


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


class BM25Index:
    """Small in-memory BM25 Okapi implementation for this fixed corpus."""

    def __init__(self, documents: list[str]) -> None:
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
        self.inverse_document_frequency = {
            term: math.log(
                1.0
                + (self.document_count - frequency + 0.5) / (frequency + 0.5)
            )
            for term, frequency in document_frequency.items()
        }

    def ranked(self, query: str, limit: int | None = None) -> list[tuple[int, float]]:
        query_terms = set(tokenize(query))
        scores: dict[int, float] = defaultdict(float)
        if not self.average_length:
            return []
        for term in query_terms:
            idf = self.inverse_document_frequency.get(term)
            if idf is None:
                continue
            for row_index, term_counts in enumerate(self.document_terms):
                frequency = term_counts.get(term, 0)
                if not frequency:
                    continue
                length_norm = (
                    1.0
                    - BM25_B
                    + BM25_B * self.document_lengths[row_index] / self.average_length
                )
                scores[row_index] += (
                    idf
                    * frequency
                    * (BM25_K1 + 1.0)
                    / (frequency + BM25_K1 * length_norm)
                )
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        ranked = [(row, score) for row, score in ranked if score > 0]
        return ranked if limit is None else ranked[:limit]


def make_hit(
    row_index: int,
    rank: int,
    score: float,
    mapping: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    *,
    original_faiss_rank: int | None = None,
    original_faiss_score: float | None = None,
    reranker_score: float | None = None,
) -> dict[str, Any]:
    if not 0 <= row_index < len(mapping):
        raise ValueError(f"Retrieval returned invalid evidence row {row_index}.")
    record = {field: mapping[row_index].get(field) for field in MAPPING_FIELDS}
    record.update(
        {
            "row_index": row_index,
            "rank": rank,
            "score": float(score),
            "evidence_text": evidence[row_index]["text"],
            "original_faiss_rank": original_faiss_rank,
            "original_faiss_score": original_faiss_score,
            "reranker_score": reranker_score,
        }
    )
    return record


def validate_saved_candidates(
    query: dict[str, Any],
    saved: dict[str, Any],
    fresh_rows: np.ndarray,
    fresh_scores: np.ndarray,
    mapping: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    faiss_hits: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    ordered_saved = sorted(
        saved["candidate_results"], key=lambda item: item["original_faiss_rank"]
    )
    for rank, (stored, row_value, score_value) in enumerate(
        zip(ordered_saved, fresh_rows, fresh_scores), start=1
    ):
        row_index = int(row_value)
        if stored.get("row_index") != row_index:
            raise ValueError(
                f"{query['query_id']} FAISS row mismatch at rank {rank}."
            )
        if stored.get("unified_chunk_id") != mapping[row_index]["unified_chunk_id"]:
            raise ValueError(
                f"{query['query_id']} FAISS evidence ID mismatch at rank {rank}."
            )
        if stored.get("evidence_text") != evidence[row_index]["text"]:
            raise ValueError(
                f"{query['query_id']} FAISS evidence text mismatch at rank {rank}."
            )
        if abs(float(stored["original_faiss_score"]) - float(score_value)) > SCORE_TOLERANCE:
            raise ValueError(
                f"{query['query_id']} FAISS score mismatch at rank {rank}."
            )
        hit = make_hit(
            row_index,
            rank,
            float(score_value),
            mapping,
            evidence,
            original_faiss_rank=rank,
            original_faiss_score=float(score_value),
        )
        faiss_hits.append(hit)
        by_id[hit["unified_chunk_id"]] = hit

    reranked_hits: list[dict[str, Any]] = []
    for rank, stored in enumerate(saved["reranked_top_10"], start=1):
        chunk_id = stored.get("unified_chunk_id")
        hit = by_id.get(chunk_id)
        if hit is None:
            raise ValueError(
                f"{query['query_id']} reranked result is absent from FAISS top 30."
            )
        if stored.get("reranked_rank") != rank:
            raise ValueError(f"{query['query_id']} reranked ranks are not ordered.")
        if stored.get("row_index") != hit["row_index"]:
            raise ValueError(f"{query['query_id']} reranked row mapping mismatch.")
        if stored.get("evidence_text") != hit["evidence_text"]:
            raise ValueError(f"{query['query_id']} reranked text does not match.")
        hit = dict(hit)
        hit["rank"] = rank
        hit["score"] = float(stored["reranker_score"])
        hit["reranker_score"] = float(stored["reranker_score"])
        if not math.isfinite(hit["score"]):
            raise ValueError(f"{query['query_id']} has a non-finite reranker score.")
        reranked_hits.append(hit)
    return faiss_hits, reranked_hits


def keyword_matches(text: str) -> list[str]:
    matched = [name for name, pattern in TERM_PATTERNS.items() if pattern.search(text)]
    if re.search(r"\bsodium\b", text, re.IGNORECASE) and DIETARY_CONTEXT_PATTERN.search(text):
        matched.append("sodium_with_dietary_language")
    return matched


def text_excerpt(text: str, pattern: re.Pattern[str], radius: int = 170) -> str:
    match = pattern.search(text)
    if match is None:
        return re.sub(r"\s+", " ", text)[: radius * 2]
    start = max(0, match.start() - radius)
    end = min(len(text), match.end() + radius)
    excerpt = re.sub(r"\s+", " ", text[start:end]).strip()
    return ("..." if start else "") + excerpt + ("..." if end < len(text) else "")


def make_corpus_term_audit(
    evidence: list[dict[str, Any]],
    mapping: list[dict[str, Any]],
    query_results: list[dict[str, Any]],
    bm25_rankings: dict[str, list[tuple[int, float]]],
    sodium_query_ids: list[str],
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    term_document_counts = {term: 0 for term in TERM_PATTERNS}
    source_counts: dict[str, Counter[str]] = {
        term: Counter() for term in TERM_PATTERNS
    }
    for row_index, source in enumerate(evidence):
        matches = keyword_matches(source["text"])
        if not matches:
            continue
        for term in matches:
            if term in term_document_counts:
                term_document_counts[term] += 1
                source_counts[term][str(mapping[row_index].get("source_type"))] += 1
        record: dict[str, Any] = {
            **{field: mapping[row_index].get(field) for field in MAPPING_FIELDS},
            "row_index": row_index,
            "matched_terms": matches,
            "evidence_text": source["text"],
            "bm25_rank_by_sodium_query": {},
            "faiss_rank_by_sodium_query": {},
            "reranked_rank_by_sodium_query": {},
        }
        records.append(record)

    query_by_id = {item["query_id"]: item for item in query_results}
    bm25_rank_maps = {
        query_id: {row: rank for rank, (row, _) in enumerate(
            bm25_rankings[query_id], start=1
        )}
        for query_id in sodium_query_ids
    }
    for term_record in records:
        row = term_record["row_index"]
        chunk_id = term_record["unified_chunk_id"]
        for query_id in sodium_query_ids:
            result = query_by_id[query_id]
            bm25_rank = bm25_rank_maps[query_id].get(row)
            if bm25_rank is not None:
                term_record["bm25_rank_by_sodium_query"][query_id] = bm25_rank
            faiss_rank = next(
                (
                    hit["rank"]
                    for hit in result["faiss_top_30"]
                    if hit["unified_chunk_id"] == chunk_id
                ),
                None,
            )
            if faiss_rank is not None:
                term_record["faiss_rank_by_sodium_query"][query_id] = faiss_rank
            rerank_rank = next(
                (
                    hit["rank"]
                    for hit in result["reranked_top_10"]
                    if hit["unified_chunk_id"] == chunk_id
                ),
                None,
            )
            if rerank_rank is not None:
                term_record["reranked_rank_by_sodium_query"][query_id] = rerank_rank

    return {
        "record_type": "corpus_term_audit",
        "corpus_record_count": len(evidence),
        "distinct_records_with_any_audited_term": len(records),
        "term_document_counts": term_document_counts,
        "term_source_counts": {
            term: dict(counts) for term, counts in source_counts.items()
        },
        "sodium_or_salt_query_ids": sodium_query_ids,
        "matching_evidence_records": records,
    }


def build_query_results(
    index: Any,
    mapping: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    reranked_saved: list[dict[str, Any]],
    vectors: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, list[tuple[int, float]]]]:
    dense_scores, dense_rows = index.search(vectors, min(FAISS_K, index.ntotal))
    bm25 = BM25Index([record["text"] for record in evidence])
    results: list[dict[str, Any]] = []
    bm25_rankings: dict[str, list[tuple[int, float]]] = {}
    for question, saved, scores, rows in zip(
        questions, reranked_saved, dense_scores, dense_rows
    ):
        faiss_hits, reranked_hits = validate_saved_candidates(
            question, saved, rows, scores, mapping, evidence
        )
        bm25_rankings[question["query_id"]] = bm25.ranked(question["query"])
        lexical_hits = [
            make_hit(
                row_index,
                rank,
                score,
                mapping,
                evidence,
            )
            for rank, (row_index, score) in enumerate(
                bm25_rankings[question["query_id"]][:BM25_K], start=1
            )
        ]
        faiss_ids = {item["unified_chunk_id"] for item in faiss_hits}
        reranked_ids = {item["unified_chunk_id"] for item in reranked_hits}
        bm25_ids = {item["unified_chunk_id"] for item in lexical_hits}
        results.append(
            {
                **question,
                "query_embedding_dimension": int(vectors.shape[1]),
                "faiss_top_30": faiss_hits,
                "reranked_top_10": reranked_hits,
                "bm25_top_30": lexical_hits,
                "candidate_set_overlap": {
                    "faiss_and_bm25": len(faiss_ids & bm25_ids),
                    "faiss_and_reranked_top_10": len(faiss_ids & reranked_ids),
                    "bm25_and_reranked_top_10": len(bm25_ids & reranked_ids),
                    "all_three": len(faiss_ids & bm25_ids & reranked_ids),
                },
                "source_type_counts": {
                    "faiss_top_30": dict(
                        Counter(str(item.get("source_type")) for item in faiss_hits)
                    ),
                    "reranked_top_10": dict(
                        Counter(str(item.get("source_type")) for item in reranked_hits)
                    ),
                    "bm25_top_30": dict(
                        Counter(str(item.get("source_type")) for item in lexical_hits)
                    ),
                },
                "keyword_match_ids": {
                    "faiss_top_30": [
                        item["unified_chunk_id"]
                        for item in faiss_hits
                        if keyword_matches(item["evidence_text"])
                    ],
                    "reranked_top_10": [
                        item["unified_chunk_id"]
                        for item in reranked_hits
                        if keyword_matches(item["evidence_text"])
                    ],
                    "bm25_top_30": [
                        item["unified_chunk_id"]
                        for item in lexical_hits
                        if keyword_matches(item["evidence_text"])
                    ],
                },
            }
        )
    return results, bm25_rankings


def validate_candidate_provenance(
    results: list[dict[str, Any]],
    mapping: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> None:
    for result in results:
        for method in ("faiss_top_30", "reranked_top_10", "bm25_top_30"):
            hits = result[method]
            row_ids: set[int] = set()
            for expected_rank, hit in enumerate(hits, start=1):
                row_index = hit.get("row_index")
                if not isinstance(row_index, int) or not 0 <= row_index < len(mapping):
                    raise ValueError(
                        f"{result['query_id']} {method} has invalid row {row_index}."
                    )
                if row_index in row_ids:
                    raise ValueError(
                        f"{result['query_id']} {method} repeats row {row_index}."
                    )
                row_ids.add(row_index)
                if hit.get("rank") != expected_rank:
                    raise ValueError(
                        f"{result['query_id']} {method} rank ordering is invalid."
                    )
                if hit.get("unified_chunk_id") != mapping[row_index].get(
                    "unified_chunk_id"
                ):
                    raise ValueError(
                        f"{result['query_id']} {method} evidence ID is misaligned."
                    )
                if any(
                    hit.get(field) != mapping[row_index].get(field)
                    for field in MAPPING_FIELDS
                ):
                    raise ValueError(
                        f"{result['query_id']} {method} provenance mismatch."
                    )
                if hit.get("evidence_text") != evidence[row_index].get("text"):
                    raise ValueError(
                        f"{result['query_id']} {method} source text mismatch."
                    )
                if not math.isfinite(hit.get("score", float("nan"))):
                    raise ValueError(
                        f"{result['query_id']} {method} has an invalid score."
                    )


def classify_focus_diagnostic(
    query_id: str,
    corpus_matches: list[dict[str, Any]],
    result: dict[str, Any],
    bm25_ranks: dict[int, int],
) -> dict[str, Any]:
    target = FOCUS_TARGETS[query_id]
    target_records = []
    for record in corpus_matches:
        associated = " ".join(
            str(record.get(field) or "")
            for field in (
                "generic_drug_names",
                "active_ingredients",
                "product_name",
                "source_document_name",
            )
        )
        if target["medication"] and not target["medication"].search(associated):
            continue
        if not target["terms"].search(record["evidence_text"]):
            continue
        target_records.append(record)

    target_ids = {record["unified_chunk_id"] for record in target_records}
    faiss_ranks = {
        hit["unified_chunk_id"]: hit["rank"]
        for hit in result["faiss_top_30"]
    }
    reranked_ranks = {
        hit["unified_chunk_id"]: hit["rank"]
        for hit in result["reranked_top_10"]
    }
    bm25_top_ranks = {
        row: rank for row, rank in bm25_ranks.items()
    }
    faiss_target = target_ids & set(faiss_ranks)
    reranked_target = target_ids & set(reranked_ranks)
    bm25_target = {
        record["unified_chunk_id"]
        for record in target_records
        if bm25_top_ranks.get(record["row_index"], 10**9) <= BM25_K
    }

    sodium_limit_pattern = re.compile(
        r"(?:dietary[\s-]+sodium.{0,150}\b\d[\d,]*\s*mg\b|"
        r"\b\d[\d,]*\s*mg\b.{0,100}\b(sodium|salt)\b)",
        re.IGNORECASE | re.DOTALL,
    )
    quantified_sodium_records = [
        record
        for record in target_records
        if query_id == "sodium-salt-02"
        and sodium_limit_pattern.search(record["evidence_text"])
    ]
    warning_section_records = [
        record
        for record in target_records
        if query_id == "warnings-01"
        and re.search(
            r"\bwarning\b|toxicity",
            str(record.get("source_section") or ""),
            re.IGNORECASE,
        )
    ]

    if query_id == "sodium-salt-02" and quantified_sodium_records:
        visible = [
            record
            for record in quantified_sodium_records
            if record["unified_chunk_id"] in reranked_ranks
        ]
        if visible:
            best = min(visible, key=lambda record: reranked_ranks[record["unified_chunk_id"]])
            rank = reranked_ranks[best["unified_chunk_id"]]
            hypothesis = (
                "Ranking problem is plausible for the top-result mismatch: a passage "
                "with an explicit dietary sodium quantity is in reranked top 10 "
                f"(rank {rank}) rather than rank 1. Its presence does not establish "
                "human relevance or clinical applicability."
            )
        elif any(record["unified_chunk_id"] in faiss_ranks for record in quantified_sodium_records):
            hypothesis = (
                "Ranking problem is plausible: a quantified dietary sodium passage "
                "is in FAISS top 30 but not reranked top 10; relevance remains unjudged."
            )
        elif any(record["row_index"] in bm25_top_ranks for record in quantified_sodium_records):
            hypothesis = (
                "Dense retrieval candidate-recall problem is plausible: a quantified "
                "dietary sodium passage is found by BM25 but not in FAISS top 30."
            )
        else:
            hypothesis = (
                "A quantified dietary sodium passage exists in the corpus but was "
                "not surfaced by these top-k candidate sets; cause/relevance remains "
                "unconfirmed."
            )
    elif query_id == "warnings-01" and warning_section_records:
        visible = [
            record
            for record in warning_section_records
            if record["unified_chunk_id"] in reranked_ranks
        ]
        if visible:
            best = min(visible, key=lambda record: reranked_ranks[record["unified_chunk_id"]])
            rank = reranked_ranks[best["unified_chunk_id"]]
            hypothesis = (
                "Ranking problem is plausible for the top-result concern: a passage "
                "whose section heading identifies a warning/toxicity appears at "
                f"reranked rank {rank}, below rank 1. No relevance judgment is assigned."
            )
        elif any(record["unified_chunk_id"] in faiss_ranks for record in warning_section_records):
            hypothesis = (
                "Ranking problem is plausible: an explicit warning/toxicity section "
                "is in FAISS top 30 but not reranked top 10."
            )
        elif any(record["row_index"] in bm25_top_ranks for record in warning_section_records):
            hypothesis = (
                "Dense retrieval candidate-recall problem is plausible for the "
                "explicit warning section: BM25 finds it but FAISS top 30 does not."
            )
        else:
            hypothesis = (
                "An explicit warning/toxicity section exists, but it does not appear "
                "in the inspected top-k sets; the cause remains unconfirmed."
            )
    elif not target_records:
        hypothesis = "Insufficient evidence to determine; no focused keyword/metadata match found."
    elif bm25_target and not faiss_target:
        hypothesis = (
            "Dense retrieval candidate-recall problem is plausible: focused keyword "
            "records occur in BM25 top 30 but not FAISS top 30."
        )
    elif faiss_target and not reranked_target:
        hypothesis = (
            "Ranking problem is plausible: focused records occur in FAISS top 30 "
            "but not reranked top 10."
        )
    elif reranked_target:
        hypothesis = (
            "Insufficient evidence to determine relevance: keyword-matched records "
            "appear in reranked top 10, but no human relevance judgment was made."
        )
    elif bm25_target:
        hypothesis = (
            "Keyword-matched records are present in BM25 top 30 but absent from "
            "dense/reranked candidate sets; dense candidate recall is a plausible issue."
        )
    else:
        hypothesis = (
            "Insufficient evidence to determine whether this is a corpus gap, "
            "retrieval failure, or wording/relevance issue."
        )

    ranked_examples = sorted(
        target_records,
        key=lambda record: (
            reranked_ranks.get(record["unified_chunk_id"], 10**9),
            faiss_ranks.get(record["unified_chunk_id"], 10**9),
            bm25_top_ranks.get(record["row_index"], 10**9),
        ),
    )
    return {
        "query_id": query_id,
        "focus": target["label"],
        "keyword_and_metadata_matched_corpus_record_count": len(target_records),
        "target_records_in_faiss_top_30": len(faiss_target),
        "target_records_in_reranked_top_10": len(reranked_target),
        "target_records_in_bm25_top_30": len(bm25_target),
        "diagnostic_hypothesis": hypothesis,
        "human_relevance_or_medical_correctness_assigned": False,
        "ranked_examples": [
            {
                "unified_chunk_id": record["unified_chunk_id"],
                "source_document_name": record.get("source_document_name"),
                "source_section": record.get("source_section"),
                "page_numbers": record.get("page_numbers"),
                "bm25_rank": bm25_top_ranks.get(record["row_index"]),
                "faiss_rank": faiss_ranks.get(record["unified_chunk_id"]),
                "reranked_rank": reranked_ranks.get(record["unified_chunk_id"]),
                "keyword_match_excerpt": text_excerpt(
                    record["evidence_text"], target["terms"]
                ),
            }
            for record in ranked_examples[:5]
        ],
        "matched_records": [
            {
                "unified_chunk_id": record["unified_chunk_id"],
                "source_document_name": record.get("source_document_name"),
                "source_section": record.get("source_section"),
                "page_numbers": record.get("page_numbers"),
                "bm25_rank": bm25_top_ranks.get(record["row_index"]),
                "faiss_rank": faiss_ranks.get(record["unified_chunk_id"]),
                "reranked_rank": reranked_ranks.get(record["unified_chunk_id"]),
                "keyword_match_excerpt": text_excerpt(
                    record["evidence_text"], target["terms"]
                ),
            }
            for record in target_records
        ],
    }


def write_jsonl(
    results: list[dict[str, Any]], term_audit: dict[str, Any], focus: list[dict[str, Any]]
) -> None:
    with RESULTS_FILE.open("w", encoding="utf-8", newline="\n") as file:
        file.write(
            json.dumps(
                {
                    "record_type": "audit_metadata",
                    "query_count": len(results),
                    "corpus_record_count": term_audit["corpus_record_count"],
                    "bm25": {
                        "variant": "Okapi BM25",
                        "k1": BM25_K1,
                        "b": BM25_B,
                        "tokenizer": "lowercase alphanumeric tokens; no stemming or stopword removal",
                    },
                    "faiss_top_k": FAISS_K,
                    "reranked_top_k": RERANKED_K,
                    "bm25_top_k": BM25_K,
                    "focus_diagnostics": focus,
                    "human_relevance_labels_assigned": False,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        file.write(json.dumps(term_audit, ensure_ascii=False) + "\n")
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")


def write_csv(results: list[dict[str, Any]]) -> int:
    fields = [
        "query_id",
        "query",
        "category",
        "query_style",
        "retrieval_method",
        "rank",
        "score",
        "row_index",
        *MAPPING_FIELDS,
        "original_faiss_rank",
        "original_faiss_score",
        "reranker_score",
        "keyword_match_terms",
        "evidence_text",
    ]
    row_count = 0
    with CSV_FILE.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            for method, key in (
                ("faiss_top_30", "faiss_top_30"),
                ("reranked_top_10", "reranked_top_10"),
                ("bm25_top_30", "bm25_top_30"),
            ):
                for hit in result[key]:
                    row = {
                        "query_id": result["query_id"],
                        "query": result["query"],
                        "category": result["category"],
                        "query_style": result.get("query_style"),
                        "retrieval_method": method,
                        "rank": hit["rank"],
                        "score": hit["score"],
                        "row_index": hit["row_index"],
                        "original_faiss_rank": hit["original_faiss_rank"],
                        "original_faiss_score": hit["original_faiss_score"],
                        "reranker_score": hit["reranker_score"],
                        "keyword_match_terms": "; ".join(
                            keyword_matches(hit["evidence_text"])
                        ),
                        "evidence_text": hit["evidence_text"],
                    }
                    row.update(
                        {field: hit.get(field) for field in MAPPING_FIELDS}
                    )
                    writer.writerow(row)
                    row_count += 1
    return row_count


def build_report(
    results: list[dict[str, Any]],
    term_audit: dict[str, Any],
    focus: list[dict[str, Any]],
    input_hashes: dict[str, str],
    output_rows: int,
) -> str:
    lines = [
        "# CardioGuide retrieval coverage audit",
        "",
        "## Scope and method",
        "",
        f"- Evaluation queries audited: **{len(results)}**",
        f"- Unified evidence records: **{term_audit['corpus_record_count']}**",
        f"- Existing FAISS candidates checked per query: **top {FAISS_K}**",
        f"- Existing reranked results checked per query: **top {RERANKED_K}**",
        f"- BM25 candidates computed per query: **up to top {BM25_K}**",
        f"- CSV retrieval-result rows: **{output_rows}**",
        "- BM25 is an in-script Okapi implementation (k1=1.5, b=0.75), over lowercase alphanumeric tokens, with no stemming or stopword removal.",
        "- The BGE query embedding recipe and saved FAISS index were reused read-only; the existing reranker outputs were independently matched against evidence IDs and text.",
        "- Keyword matches indicate only that terminology occurs in a passage. They are not relevance labels, clinical validation, or proof that the passage answers a query.",
        "- No human relevance labels or medical correctness judgments were assigned.",
        "",
        "## Corpus-wide sodium/salt terminology",
        "",
        f"- Records containing any audited sodium/salt terminology or sodium plus dietary-context language: **{term_audit['distinct_records_with_any_audited_term']}**",
        "",
        "| Audited term | Matching records | Source types |",
        "|---|---:|---|",
    ]
    for term, count in term_audit["term_document_counts"].items():
        sources = term_audit["term_source_counts"].get(term, {})
        source_text = ", ".join(
            f"{name}: {source_count}" for name, source_count in sorted(sources.items())
        ) or "—"
        lines.append(f"| `{term}` | {count} | {source_text} |")

    lines.extend(["", "## Daily sodium-limit query: corpus presence and retrieval ranks", ""])
    sodium_focus = next(
        (item for item in focus if item["query_id"] == "sodium-salt-02"), None
    )
    if sodium_focus is None:
        lines.append("The configured `sodium-salt-02` query was not found.")
    else:
        lines.extend(
            [
                f"- Focused keyword/term records matching the query: **{sodium_focus['keyword_and_metadata_matched_corpus_record_count']}** (keyword-based candidate set only).",
                f"- Such records in existing FAISS top 30: **{sodium_focus['target_records_in_faiss_top_30']}**.",
                f"- Such records in existing reranked top 10: **{sodium_focus['target_records_in_reranked_top_10']}**.",
                f"- Such records in BM25 top 30: **{sodium_focus['target_records_in_bm25_top_30']}**.",
                f"- Diagnostic hypothesis: {sodium_focus['diagnostic_hypothesis']}",
                "",
                "Representative corpus matches are shown below with their actual ranks. A phrase match is not a human relevance assessment.",
                "",
                "| Evidence ID | Source | Page(s) / section | BM25 rank | FAISS rank | Reranked rank | Text excerpt |",
                "|---|---|---|---:|---:|---:|---|",
            ]
        )
        sodium_matches = [
            item for item in sodium_focus["matched_records"]
            if item.get("bm25_rank") is not None
        ]
        sodium_matches.sort(
            key=lambda item: (
                item["bm25_rank"] if item["bm25_rank"] is not None else 10**9,
                item["unified_chunk_id"],
            )
        )
        for item in sodium_matches[:20]:
            provenance = (
                f"pages {item['page_numbers']}"
                if item.get("page_numbers")
                else (item.get("source_section") or "section unavailable")
            )
            excerpt = item["keyword_match_excerpt"].replace("|", "\\|")
            lines.append(
                f"| `{item['unified_chunk_id']}` | {item.get('source_document_name') or '—'} | "
                f"{provenance} | {item['bm25_rank']} | "
                f"{item['faiss_rank'] if item['faiss_rank'] is not None else '—'} | "
                f"{item['reranked_rank'] if item['reranked_rank'] is not None else '—'} | {excerpt} |"
            )

    lines.extend(["", "## Focused diagnostic queries", ""])
    lines.extend(
        [
            "| Query | Keyword/metadata matches in corpus | FAISS top 30 | Reranked top 10 | BM25 top 30 | Diagnostic hypothesis |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for item in focus:
        lines.append(
            f"| `{item['query_id']}` — {item['focus']} | "
            f"{item['keyword_and_metadata_matched_corpus_record_count']} | "
            f"{item['target_records_in_faiss_top_30']} | "
            f"{item['target_records_in_reranked_top_10']} | "
            f"{item['target_records_in_bm25_top_30']} | "
            f"{item['diagnostic_hypothesis']} |"
        )
    lines.extend(
        [
            "",
            "### Candidate interpretation notes",
            "",
            "- Rivaroxaban-with-food, Warfarin dietary-change, and Amiodarone warning matches are defined by simple product/name plus wording checks. They indicate findable text, not whether the text is adequate or clinically applicable.",
            "- A matching corpus record absent from FAISS top 30 but present in BM25 top 30 is consistent with a dense candidate-recall issue; a match in FAISS top 30 but outside reranked top 10 is consistent with a ranking issue. These are diagnostic hypotheses, not relevance judgments.",
            "- If no focused match is found, the audit does not declare a corpus evidence gap: terminology may differ, and human assessment would be needed.",
            "",
            "### Focused candidate examples",
            "",
            "| Query | Evidence ID | Source | Page(s) / section | BM25 rank | FAISS rank | Reranked rank | Text excerpt |",
            "|---|---|---|---|---:|---:|---:|---|",
        ]
    )
    for item in focus:
        for example in item["ranked_examples"]:
            provenance = (
                f"pages {example['page_numbers']}"
                if example.get("page_numbers")
                else (example.get("source_section") or "section unavailable")
            )
            excerpt = example["keyword_match_excerpt"].replace("|", "\\|")
            lines.append(
                f"| `{item['query_id']}` | `{example['unified_chunk_id']}` | "
                f"{example.get('source_document_name') or '—'} | {provenance} | "
                f"{example['bm25_rank'] if example['bm25_rank'] is not None else '—'} | "
                f"{example['faiss_rank'] if example['faiss_rank'] is not None else '—'} | "
                f"{example['reranked_rank'] if example['reranked_rank'] is not None else '—'} | "
                f"{excerpt} |"
            )
    lines.extend(
        [
            "",
            "## Retrieval-set overlap and source representation",
            "",
            "| Query ID | FAISS/BM25 overlap | FAISS/reranked overlap | BM25/reranked overlap | Sources (FAISS / reranked / BM25) |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for result in results:
        overlap = result["candidate_set_overlap"]
        source = result["source_type_counts"]
        lines.append(
            f"| `{result['query_id']}` | {overlap['faiss_and_bm25']} | "
            f"{overlap['faiss_and_reranked_top_10']} | "
            f"{overlap['bm25_and_reranked_top_10']} | "
            f"{source['faiss_top_30']} / {source['reranked_top_10']} / {source['bm25_top_30']} |"
        )

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- BM25 tokenization is deliberately simple and does not normalize morphology, spelling/OCR artifacts, or synonyms; a low BM25 rank is not proof of missing evidence.",
            "- The reranked top 10 is restricted to the saved FAISS top 30; it cannot surface a record absent from that dense candidate set.",
            "- Similarity, BM25 scores, word overlap, source distribution, and product-name matching are retrieval diagnostics, not probability estimates or medical relevance metrics.",
            "- Some PDFs have OCR/text-extraction artifacts or no section headings. This audit preserves the source wording and does not repair it.",
            "- DailyMed labels are US labeling and do not establish instructions for products approved in India.",
            "",
            "## Validation",
            "",
            "- All 58 queries processed.",
            "- The 1,422 evidence rows match the mapping IDs, order, provenance fields, and source text.",
            "- Fresh FAISS top-30 row IDs and scores match the saved reranking candidates.",
            "- All saved reranked top-10 IDs map to their FAISS candidates and evidence text.",
            "- BM25 rows use the corresponding evidence row and provenance.",
            "- No source evidence, index, mapping, or model embedding file was written by this audit; SHA-256 checks confirmed their input files were unchanged.",
            "- No relevance labels were assigned.",
            "",
            "Input SHA-256 digests (recorded for read-only provenance):",
            "",
        ]
    )
    for name, digest in input_hashes.items():
        lines.append(f"- `{name}`: `{digest}`")
    return "\n".join(lines) + "\n"


def main() -> int:
    started = time.perf_counter()
    try:
        (
            index,
            mapping,
            evidence,
            questions,
            reranked_saved,
            embedding_summary,
            input_hashes,
        ) = load_inputs()
        vectors = encode_queries(
            questions,
            embedding_summary["resolved_revision"],
            int(embedding_summary["embedding_dimension"]),
        )
        results, bm25_rankings = build_query_results(
            index, mapping, evidence, questions, reranked_saved, vectors
        )
        sodium_query_ids = [
            item["query_id"]
            for item in questions
            if re.search(r"\b(sodium|salt)\b", item["query"], re.IGNORECASE)
        ]
        term_audit = make_corpus_term_audit(
            evidence, mapping, results, bm25_rankings, sodium_query_ids
        )
        validate_candidate_provenance(results, mapping, evidence)
        query_by_id = {item["query_id"]: item for item in results}
        corpus_matches = term_audit["matching_evidence_records"]
        focus: list[dict[str, Any]] = []
        for query_id in FOCUS_TARGETS:
            rank_map = {
                row: rank
                for rank, (row, _) in enumerate(
                    bm25_rankings[query_id], start=1
                )
            }
            if query_id.startswith("sodium-"):
                matching_records = corpus_matches
            else:
                matching_records = [
                    {
                        **{
                            field: mapping[row_index].get(field)
                            for field in MAPPING_FIELDS
                        },
                        "row_index": row_index,
                        "evidence_text": source["text"],
                        "bm25_rank_by_sodium_query": {},
                        "faiss_rank_by_sodium_query": {},
                        "reranked_rank_by_sodium_query": {},
                    }
                    for row_index, source in enumerate(evidence)
                ]
            focus.append(
                classify_focus_diagnostic(
                    query_id,
                    matching_records,
                    query_by_id[query_id],
                    rank_map,
                )
            )

        write_jsonl(results, term_audit, focus)
        csv_rows = write_csv(results)
        report = build_report(results, term_audit, focus, input_hashes, csv_rows)
        REPORT_FILE.write_text(report, encoding="utf-8")

        with RESULTS_FILE.open("r", encoding="utf-8") as file:
            serialized_records = [json.loads(line) for line in file if line.strip()]
        if (
            len(serialized_records) != len(results) + 2
            or serialized_records[0].get("record_type") != "audit_metadata"
            or serialized_records[1].get("record_type") != "corpus_term_audit"
        ):
            raise ValueError("Machine-readable JSONL structure failed validation.")
        with CSV_FILE.open("r", encoding="utf-8-sig", newline="") as file:
            written_csv_rows = sum(1 for _ in csv.DictReader(file))
        if written_csv_rows != csv_rows:
            raise ValueError("Written CSV row count failed validation.")

        current_hashes = {
            path.name: sha256_file(path)
            for path in (
                EVIDENCE_FILE,
                INDEX_FILE,
                MAPPING_FILE,
                EMBEDDINGS_FILE,
                EMBEDDING_SUMMARY_FILE,
                INDEX_SUMMARY_FILE,
                QUESTIONS_FILE,
                RERANKED_FILE,
                RERANKING_REPORT_FILE,
            )
        }
        if input_hashes != current_hashes:
            raise ValueError("One or more read-only audit inputs changed during execution.")
        if len(results) != 58 or any(
            len(result["faiss_top_30"]) != FAISS_K
            or len(result["reranked_top_10"]) != RERANKED_K
            or len(result["bm25_top_30"]) > BM25_K
            for result in results
        ):
            raise ValueError("Query count or retrieval result counts failed validation.")
        if csv_rows != sum(
            len(result["faiss_top_30"])
            + len(result["reranked_top_10"])
            + len(result["bm25_top_30"])
            for result in results
        ):
            raise ValueError("CSV row count does not match the result records.")

        print(
            f"Audited {len(results)} queries across {len(evidence)} evidence records."
        )
        print(
            f"CSV rows: {csv_rows}; corpus records with audited terms: "
            f"{term_audit['distinct_records_with_any_audited_term']}."
        )
        for item in focus:
            print(
                f"{item['query_id']}: corpus matches="
                f"{item['keyword_and_metadata_matched_corpus_record_count']}, "
                f"FAISS={item['target_records_in_faiss_top_30']}, "
                f"reranked={item['target_records_in_reranked_top_10']}, "
                f"BM25={item['target_records_in_bm25_top_30']}"
            )
        print(f"Validation: passed; elapsed {time.perf_counter() - started:.1f}s.")
        print(f"Results: {RESULTS_FILE}")
        print(f"CSV: {CSV_FILE}")
        print(f"Report: {REPORT_FILE}")
        return 0
    except Exception as error:
        print(f"Coverage audit failed: {error}", file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
