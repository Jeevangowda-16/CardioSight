"""Run a diagnostic BGE cross-encoder reranking experiment on CardioGuide."""

import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer


PROJECT_FOLDER = Path(__file__).resolve().parent
INDEX_FILE = PROJECT_FOLDER / "cardioguide_evidence.faiss"
MAPPING_FILE = PROJECT_FOLDER / "embedding_mapping.jsonl"
EVIDENCE_FILE = PROJECT_FOLDER / "unified_evidence.jsonl"
EMBEDDING_SUMMARY_FILE = PROJECT_FOLDER / "embedding_summary.json"
INDEX_SUMMARY_FILE = PROJECT_FOLDER / "faiss_index_summary.json"
QUESTIONS_FILE = PROJECT_FOLDER / "retrieval_eval_questions.json"
ORIGINAL_RESULTS_FILE = PROJECT_FOLDER / "retrieval_eval_results.jsonl"

RESULTS_FILE = PROJECT_FOLDER / "retrieval_reranked_results.jsonl"
COMPARISON_FILE = PROJECT_FOLDER / "retrieval_reranking_comparison.csv"
REPORT_FILE = PROJECT_FOLDER / "retrieval_reranking_report.md"
SUMMARY_FILE = PROJECT_FOLDER / "retrieval_reranking_summary.json"

RETRIEVAL_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-base"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
CANDIDATE_K = 30
FINAL_K = 10
WINDOW_OVERLAP_TOKENS = 64
PAIR_TOKENIZATION_SAFETY_MARGIN = 16
CPU_BATCH_SIZE = 8
CUDA_BATCH_SIZE = 4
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
    faiss.IndexFlatIP,
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    str,
]:
    required = (
        INDEX_FILE,
        MAPPING_FILE,
        EVIDENCE_FILE,
        EMBEDDING_SUMMARY_FILE,
        INDEX_SUMMARY_FILE,
        QUESTIONS_FILE,
        ORIGINAL_RESULTS_FILE,
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required input is missing: {path}")

    embedding_summary = read_json(EMBEDDING_SUMMARY_FILE)
    index_summary = read_json(INDEX_SUMMARY_FILE)
    if embedding_summary.get("model_name") != RETRIEVAL_MODEL:
        raise ValueError("Existing passage embedding model is not the expected BGE model.")
    revision = embedding_summary.get("resolved_revision")
    if not isinstance(revision, str) or not revision:
        raise ValueError("Embedding summary has no resolved BGE model revision.")
    if index_summary.get("index_type") != "faiss.IndexFlatIP":
        raise ValueError("Existing index summary is not for IndexFlatIP.")
    if index_summary.get("model_revision") != revision:
        raise ValueError("Existing FAISS index and embedding revisions differ.")

    mapping = read_jsonl(MAPPING_FILE)
    evidence = read_jsonl(EVIDENCE_FILE)
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    original_results = read_jsonl(ORIGINAL_RESULTS_FILE)
    if not isinstance(questions, list) or not questions:
        raise ValueError("Evaluation question dataset is empty or invalid.")
    if len(questions) != 58:
        raise ValueError(f"Expected 58 evaluation queries; found {len(questions)}.")
    if len(original_results) != len(questions):
        raise ValueError("Original result query count does not match question count.")
    query_ids = [item.get("query_id") for item in questions]
    original_ids = [item.get("query_id") for item in original_results]
    if len(query_ids) != len(set(query_ids)) or query_ids != original_ids:
        raise ValueError("Original results do not align with evaluation question IDs.")

    for path in (INDEX_FILE, MAPPING_FILE, EVIDENCE_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Required data file is missing: {path}")
    try:
        index = faiss.read_index(str(INDEX_FILE))
    except Exception as error:
        raise ValueError(f"Could not load existing FAISS index: {error}") from error
    if not isinstance(index, faiss.IndexFlatIP):
        raise ValueError(f"Expected IndexFlatIP, got {type(index).__name__}.")
    if not (index.ntotal == len(mapping) == len(evidence)):
        raise ValueError(
            "Index, mapping, and evidence row counts differ: "
            f"{index.ntotal}, {len(mapping)}, {len(evidence)}."
        )
    if index.d != embedding_summary.get("embedding_dimension"):
        raise ValueError("FAISS dimension does not match embedding summary.")

    mapping_ids = [row.get("unified_chunk_id") for row in mapping]
    evidence_ids = [row.get("unified_chunk_id") for row in evidence]
    if mapping_ids != evidence_ids or len(mapping_ids) != len(set(mapping_ids)):
        raise ValueError("Mapping IDs are not unique and aligned with evidence rows.")
    for row_index, (mapped, source) in enumerate(zip(mapping, evidence)):
        if any(mapped.get(field) != source.get(field) for field in MAPPING_FIELDS):
            raise ValueError(f"Provenance mismatch between mapping/evidence row {row_index}.")
        if not isinstance(source.get("text"), str) or not source["text"].strip():
            raise ValueError(f"Evidence row {row_index} has empty text.")

    return (
        index,
        mapping,
        evidence,
        questions,
        original_results,
        embedding_summary,
        sha256_file(INDEX_FILE),
    )


def choose_device() -> tuple[str, str, int]:
    if not torch.cuda.is_available():
        return "cpu", "CUDA unavailable in installed PyTorch; using CPU.", CPU_BATCH_SIZE
    try:
        name = torch.cuda.get_device_name(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    except (RuntimeError, AssertionError) as error:
        return "cpu", f"CUDA probe failed ({error}); using CPU.", CPU_BATCH_SIZE
    if "3050" not in name:
        return (
            "cuda",
            f"CUDA is available on {name} ({free_bytes} free of {total_bytes} bytes).",
            CUDA_BATCH_SIZE,
        )
    return (
        "cuda",
        f"RTX 3050 available ({free_bytes} free of {total_bytes} bytes).",
        CUDA_BATCH_SIZE,
    )


def encode_queries(
    questions: list[dict[str, Any]], revision: str, expected_dimension: int
) -> np.ndarray:
    model = SentenceTransformer(RETRIEVAL_MODEL, revision=revision, device="cpu")
    texts = [QUERY_INSTRUCTION + row["query"] for row in questions]
    vectors = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
        precision="float32",
    )
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if vectors.shape != (len(questions), expected_dimension):
        raise ValueError(
            f"Query vector shape {vectors.shape}; expected "
            f"({len(questions)}, {expected_dimension})."
        )
    if not np.isfinite(vectors).all():
        raise ValueError("Query embeddings contain NaN or infinite values.")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4, rtol=1e-4):
        raise ValueError("Query embeddings are not L2-normalized.")
    return vectors


def retrieve_candidates(
    index: faiss.IndexFlatIP,
    mapping: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    query_vectors: np.ndarray,
    original_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    scores, row_ids = index.search(
        query_vectors, min(CANDIDATE_K, index.ntotal)
    )
    all_results = []
    for question, original, query_scores, candidate_rows in zip(
        questions, original_results, scores, row_ids
    ):
        candidates = []
        for rank, (score, row_id) in enumerate(
            zip(query_scores, candidate_rows), start=1
        ):
            row_index = int(row_id)
            if not 0 <= row_index < len(mapping):
                raise ValueError(
                    f"FAISS returned invalid candidate row {row_index}."
                )
            hit = {field: mapping[row_index].get(field) for field in MAPPING_FIELDS}
            hit.update(
                {
                    "row_index": row_index,
                    "original_faiss_rank": rank,
                    "original_faiss_score": float(score),
                    "evidence_text": evidence[row_index]["text"],
                }
            )
            candidates.append(hit)
        old_top10 = original.get("top_10", [])
        if len(old_top10) != FINAL_K:
            raise ValueError(
                f"Original results for {question['query_id']} do not have top 10."
            )
        for rank, old_hit in enumerate(old_top10, start=1):
            current = candidates[rank - 1]
            if (
                current["unified_chunk_id"] != old_hit["unified_chunk_id"]
                or current["row_index"] != old_hit["row_index"]
                or not math.isclose(
                    current["original_faiss_score"],
                    float(old_hit["similarity_score"]),
                    rel_tol=1e-5,
                    abs_tol=1e-6,
                )
            ):
                raise ValueError(
                    f"Fresh FAISS top 10 for {question['query_id']} differs from "
                    "the existing Stage 6 results."
                )
        all_results.append(
            {
                **question,
                "candidate_count": len(candidates),
                "candidates": candidates,
            }
        )
    return all_results


def detect_actual_max_length(model: CrossEncoder) -> tuple[int, str]:
    lengths: list[tuple[str, int]] = []
    tokenizer_limit = getattr(model.tokenizer, "model_max_length", None)
    if isinstance(tokenizer_limit, int) and 0 < tokenizer_limit < 100_000:
        lengths.append(("tokenizer.model_max_length", tokenizer_limit))
    cross_encoder_limit = getattr(model, "max_seq_length", None)
    if isinstance(cross_encoder_limit, int) and 0 < cross_encoder_limit < 100_000:
        lengths.append(("CrossEncoder.max_seq_length", cross_encoder_limit))
    config_limit = getattr(model.model.config, "max_position_embeddings", None)
    if isinstance(config_limit, int) and 0 < config_limit < 100_000:
        lengths.append(("model.config.max_position_embeddings", config_limit))
    if not lengths:
        raise ValueError("Could not determine reranker tokenizer/model token limit.")
    effective = min(value for _, value in lengths)
    return effective, ", ".join(f"{name}={value}" for name, value in lengths)


def split_passage_windows(
    query: str, passage: str, tokenizer: Any, model_limit: int
) -> list[str]:
    special_pair_tokens = tokenizer.num_special_tokens_to_add(pair=True)
    query_tokens = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(query))
    passage_tokens = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(passage))
    passage_budget = (
        model_limit
        - special_pair_tokens
        - len(query_tokens)
        - PAIR_TOKENIZATION_SAFETY_MARGIN
    )
    if passage_budget <= 0:
        raise ValueError(
            f"Query requires {len(query_tokens)} tokens; no passage tokens fit "
            f"within reranker limit {model_limit}."
        )
    if (
        len(passage_tokens) + len(query_tokens) + special_pair_tokens <= model_limit
        and len(tokenizer.encode(query, passage, add_special_tokens=True))
        <= model_limit
    ):
        return [passage]
    if passage_budget <= WINDOW_OVERLAP_TOKENS:
        raise ValueError(
            f"Passage token budget {passage_budget} is not greater than overlap "
            f"{WINDOW_OVERLAP_TOKENS}."
        )
    step = passage_budget - WINDOW_OVERLAP_TOKENS
    windows: list[str] = []
    for start in range(0, len(passage_tokens), step):
        token_window = passage_tokens[start : start + passage_budget]
        if not token_window:
            continue
        window = tokenizer.decode(
            token_window,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if window.strip():
            windows.append(window)
        if start + len(token_window) >= len(passage_tokens):
            break
    for window in windows:
        pair_length = len(
            tokenizer.encode(query, window, add_special_tokens=True)
        )
        if pair_length > model_limit:
            raise ValueError(
                "Decoded passage window exceeds the actual pair token limit; "
                "refusing to allow silent truncation."
            )
    return windows


def is_memory_error(error: RuntimeError) -> bool:
    message = str(error).casefold()
    return any(
        text in message
        for text in (
            "out of memory",
            "cuda error: memory allocation",
            "cublas_status_alloc_failed",
            "cannot allocate memory",
        )
    )


def score_pairs_safely(
    model: CrossEncoder,
    pairs: list[tuple[str, str]],
    initial_batch_size: int,
    current_device: str,
    warnings_out: list[str],
) -> tuple[np.ndarray, str, int, list[int]]:
    scores: list[float] = []
    batch_sizes_used: list[int] = []
    batch_size = initial_batch_size
    active_device = current_device
    offset = 0
    while offset < len(pairs):
        current = pairs[offset : offset + batch_size]
        try:
            values = model.predict(
                current,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                apply_softmax=False,
                activation_fn=torch.nn.Identity(),
                device=active_device,
            )
            values = np.asarray(values, dtype=np.float32).reshape(-1)
            if values.shape[0] != len(current):
                raise ValueError(
                    f"Reranker returned {values.shape[0]} scores for "
                    f"{len(current)} pair(s)."
                )
            if not np.isfinite(values).all():
                raise ValueError("Reranker returned NaN or infinite scores.")
            scores.extend(float(value) for value in values)
            batch_sizes_used.append(batch_size)
            offset += len(current)
        except RuntimeError as error:
            if not is_memory_error(error):
                raise
            if active_device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            if batch_size > 1:
                old_size = batch_size
                batch_size = max(1, batch_size // 2)
                warnings_out.append(
                    f"Memory pressure scoring pair {offset}; reduced batch size "
                    f"from {old_size} to {batch_size}."
                )
                continue
            if active_device == "cuda":
                model.model.to("cpu")
                active_device = "cpu"
                batch_size = CPU_BATCH_SIZE
                warnings_out.append(
                    "CUDA out-of-memory persisted at batch size 1; moved reranker "
                    "to CPU and continued."
                )
                continue
            raise
    return np.asarray(scores, dtype=np.float32), active_device, max(batch_sizes_used or [0]), batch_sizes_used


def rerank_candidates(
    query_results: list[dict[str, Any]],
    model: CrossEncoder,
    model_limit: int,
    initial_batch_size: int,
    device: str,
    warnings_out: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pairs: list[tuple[str, str]] = []
    pair_owner: list[tuple[int, int]] = []
    window_counts: dict[tuple[int, int], int] = {}
    long_passage_pairs = 0
    total_windows = 0
    for query_index, result in enumerate(query_results):
        for candidate_index, candidate in enumerate(result["candidates"]):
            windows = split_passage_windows(
                result["query"],
                candidate["evidence_text"],
                model.tokenizer,
                model_limit,
            )
            if len(windows) > 1:
                long_passage_pairs += 1
            total_windows += len(windows)
            window_counts[(query_index, candidate_index)] = len(windows)
            for window in windows:
                pairs.append((result["query"], window))
                pair_owner.append((query_index, candidate_index))

    window_scores, active_device, effective_batch_size, batch_sizes = score_pairs_safely(
        model, pairs, initial_batch_size, device, warnings_out
    )
    by_candidate: dict[tuple[int, int], list[float]] = {}
    for (owner, score) in zip(pair_owner, window_scores):
        by_candidate.setdefault(owner, []).append(float(score))

    for query_index, result in enumerate(query_results):
        for candidate_index, candidate in enumerate(result["candidates"]):
            scores = by_candidate.get((query_index, candidate_index), [])
            expected_windows = window_counts[(query_index, candidate_index)]
            if len(scores) != expected_windows or not scores:
                raise ValueError(
                    f"Missing reranker window scores for {result['query_id']} "
                    f"candidate {candidate_index + 1}."
                )
            candidate["reranker_score"] = max(scores)
            candidate["reranker_window_count"] = expected_windows
            candidate["reranker_window_scores"] = scores

        ranked = sorted(
            result["candidates"],
            key=lambda item: (
                -item["reranker_score"],
                item["original_faiss_rank"],
            ),
        )
        for new_rank, candidate in enumerate(ranked, start=1):
            candidate["reranked_rank"] = new_rank
            candidate["rank_movement"] = (
                candidate["original_faiss_rank"] - new_rank
            )
        result["reranked_top_10"] = ranked[:FINAL_K]
        result["candidate_results"] = result.pop("candidates")
        result["reranker_score_type"] = (
            "Raw cross-encoder model score; not a probability or relevance label."
        )
    return query_results, {
        "active_device_after_scoring": active_device,
        "effective_batch_size": effective_batch_size,
        "batch_sizes_used": batch_sizes,
        "scored_pair_windows": total_windows,
        "candidate_passages_windowed": long_passage_pairs,
        "window_overlap_tokens": WINDOW_OVERLAP_TOKENS,
        "pair_tokenization_safety_margin": PAIR_TOKENIZATION_SAFETY_MARGIN,
    }


def medication_names_in_query(query: str, mapping: list[dict[str, Any]]) -> list[str]:
    names = {
        str(name)
        for item in mapping
        for name in (item.get("generic_drug_names") or [])
        if isinstance(name, str) and name
    }
    folded = query.casefold()
    found = []
    for name in sorted(names):
        parts = [part.strip() for part in name.split("/") if part.strip()]
        if parts and all(
            re.search(rf"\b{re.escape(part.casefold())}\b", folded)
            for part in parts
        ):
            found.append(name)
    return found


def candidate_matches_named_drug(
    candidate: dict[str, Any], drug_name: str
) -> bool:
    target_parts = [
        part.casefold()
        for part in re.split(r"[/\s]+", drug_name)
        if part.strip()
    ]
    metadata_values = [
        *(candidate.get("generic_drug_names") or []),
        *(candidate.get("active_ingredients") or []),
        candidate.get("product_name") or "",
        candidate.get("source_document_name") or "",
    ]
    text = " ".join(str(value).casefold() for value in metadata_values)
    return bool(target_parts) and all(
        re.search(rf"\b{re.escape(part)}\b", text) for part in target_parts
    )


def write_results_jsonl(results: list[dict[str, Any]]) -> None:
    with RESULTS_FILE.open("w", encoding="utf-8", newline="\n") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")


def write_comparison_csv(
    results: list[dict[str, Any]], mapping: list[dict[str, Any]]
) -> int:
    rows = []
    for result in results:
        named_drugs = medication_names_in_query(result["query"], mapping)
        for candidate in result["candidate_results"]:
            matches = [
                name
                for name in named_drugs
                if candidate_matches_named_drug(candidate, name)
            ]
            row = {
                "query_id": result["query_id"],
                "query": result["query"],
                "category": result["category"],
                "candidate_count": result["candidate_count"],
                "is_named_medication_candidate": bool(matches),
                "matched_query_medication": "; ".join(matches),
                "original_faiss_rank": candidate["original_faiss_rank"],
                "original_faiss_score": candidate["original_faiss_score"],
                "reranker_score": candidate["reranker_score"],
                "reranked_rank": candidate["reranked_rank"],
                "rank_movement": candidate["rank_movement"],
                "reranker_window_count": candidate["reranker_window_count"],
            }
            row.update(
                {field: candidate.get(field) for field in MAPPING_FIELDS}
            )
            row["evidence_text"] = candidate["evidence_text"]
            rows.append(row)
    if not rows:
        raise ValueError("No candidate comparison rows were generated.")
    with COMPARISON_FILE.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def build_comparison(results: list[dict[str, Any]], mapping: list[dict[str, Any]]) -> dict[str, Any]:
    changed_top1 = 0
    movement_total = 0
    source_distribution_original: Counter[str] = Counter()
    source_distribution_reranked: Counter[str] = Counter()
    per_query = []
    medication_comparisons = []
    for result in results:
        candidates = result["candidate_results"]
        original_top1 = min(candidates, key=lambda hit: hit["original_faiss_rank"])
        reranked_top1 = min(candidates, key=lambda hit: hit["reranked_rank"])
        changed = (
            original_top1["unified_chunk_id"] != reranked_top1["unified_chunk_id"]
        )
        changed_top1 += int(changed)
        movement_total += sum(abs(hit["rank_movement"]) for hit in candidates)
        original_top10 = sorted(
            candidates, key=lambda hit: hit["original_faiss_rank"]
        )[:FINAL_K]
        reranked_top10 = result["reranked_top_10"]
        source_distribution_original.update(
            str(hit.get("source_type")) for hit in original_top10
        )
        source_distribution_reranked.update(
            str(hit.get("source_type")) for hit in reranked_top10
        )
        per_query.append(
            {
                "query_id": result["query_id"],
                "query": result["query"],
                "original_top1_chunk_id": original_top1["unified_chunk_id"],
                "original_top1_source": original_top1["source_document_name"],
                "reranked_top1_chunk_id": reranked_top1["unified_chunk_id"],
                "reranked_top1_source": reranked_top1["source_document_name"],
                "top1_changed": changed,
                "original_top10_source_counts": dict(
                    Counter(str(hit["source_type"]) for hit in original_top10)
                ),
                "reranked_top10_source_counts": dict(
                    Counter(str(hit["source_type"]) for hit in reranked_top10)
                ),
            }
        )

        named_drugs = medication_names_in_query(result["query"], mapping)
        for drug in named_drugs:
            matching = [
                candidate
                for candidate in candidates
                if candidate_matches_named_drug(candidate, drug)
            ]
            best_original = min(
                matching, key=lambda hit: hit["original_faiss_rank"], default=None
            )
            best_reranked = min(
                matching, key=lambda hit: hit["reranked_rank"], default=None
            )
            original_rank = (
                best_original["original_faiss_rank"] if best_original else None
            )
            new_rank = best_reranked["reranked_rank"] if best_reranked else None
            medication_comparisons.append(
                {
                    "query_id": result["query_id"],
                    "query": result["query"],
                    "medication": drug,
                    "best_matching_label_original_rank": original_rank,
                    "best_matching_label_reranked_rank": new_rank,
                    "matching_label_in_original_top10": (
                        original_rank is not None and original_rank <= FINAL_K
                    ),
                    "matching_label_in_reranked_top10": (
                        new_rank is not None and new_rank <= FINAL_K
                    ),
                    "interpretation": (
                        "Metadata-target movement only; not a relevance judgment. "
                        "Interaction passages may concern another drug."
                    ),
                }
            )
    return {
        "queries_processed": len(results),
        "original_top1_changed_count": changed_top1,
        "original_top1_changed_fraction": changed_top1 / len(results) if results else 0,
        "mean_absolute_rank_movement_across_all_candidates": (
            movement_total / sum(len(result["candidate_results"]) for result in results)
            if results
            else 0
        ),
        "source_type_distribution": {
            "original_top10": dict(source_distribution_original),
            "reranked_top10": dict(source_distribution_reranked),
        },
        "per_query": per_query,
        "named_medication_candidate_movement": medication_comparisons,
    }


def query_result(results: list[dict[str, Any]], query_id: str) -> dict[str, Any] | None:
    return next((result for result in results if result["query_id"] == query_id), None)


def write_report(
    results: list[dict[str, Any]],
    comparison: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    lines = [
        "# CardioGuide cross-encoder reranking experiment",
        "",
        f"- Questions processed: **{len(results)}**",
        f"- FAISS candidates per query: **{CANDIDATE_K}**",
        f"- Reranked final results per query: **{FINAL_K}**",
        f"- Reranker: `{RERANKER_MODEL}`",
        f"- Device: **{summary['device_used']}**",
        f"- Tokenizer limit: **{summary['reranker_token_limit']}** tokens "
        f"({summary['token_limit_evidence']})",
        f"- Long candidate passages windowed: **{summary['candidate_passages_windowed']}**; "
        f"scored windows: **{summary['scored_pair_windows']}**",
        "",
        "Reranker scores are raw model scores, not probabilities and not human "
        "relevance labels. Scores are pre-sigmoid logits. This experiment provides "
        "diagnostic ranking comparisons only; no precision, recall, MRR, or nDCG "
        "is claimed.",
        "",
        "## Aggregate rank and source changes",
        "",
        f"- Original rank-1 candidate changed after reranking for "
        f"**{comparison['original_top1_changed_count']} / {len(results)}** queries.",
        f"- Mean absolute rank movement across all 30 candidates per query: "
        f"{comparison['mean_absolute_rank_movement_across_all_candidates']:.2f} places.",
        f"- Original top-10 source counts: `{comparison['source_type_distribution']['original_top10']}`",
        f"- Reranked top-10 source counts: `{comparison['source_type_distribution']['reranked_top10']}`",
        "",
        "## Named medication candidates",
        "",
        "These rows report candidate metadata matching a drug explicitly named in "
        "the query. They do not determine whether its passage answers the question.",
        "",
        "| Query | Named drug | Best matching label: original rank | After reranking | In reranked top 10 |",
        "|---|---|---:|---:|---|",
    ]
    for item in comparison["named_medication_candidate_movement"]:
        old_rank = item["best_matching_label_original_rank"]
        new_rank = item["best_matching_label_reranked_rank"]
        lines.append(
            f"| `{item['query_id']}` | {item['medication']} | "
            f"{old_rank if old_rank is not None else 'not in top 30'} | "
            f"{new_rank if new_rank is not None else 'not in top 30'} | "
            f"{'yes' if item['matching_label_in_reranked_top10'] else 'no'} |"
        )
    lines.extend(["", "## Previously identified diagnostic queries", ""])
    diagnostics = (
        ("administration-02", "Rivaroxaban with food"),
        ("sodium-salt-02", "Daily sodium limit"),
        ("warfarin-01", "Warfarin dietary changes"),
        ("warnings-01", "Amiodarone warnings"),
    )
    for query_id, label in diagnostics:
        result = query_result(results, query_id)
        if result is None:
            lines.append(f"- **{label}:** query missing.")
            continue
        original_top10 = sorted(
            result["candidate_results"], key=lambda hit: hit["original_faiss_rank"]
        )[:FINAL_K]
        original_top1 = original_top10[0]
        reranked_top1 = result["reranked_top_10"][0]
        lines.extend(
            [
                f"### {label} — `{query_id}`",
                "",
                f"Query: {result['query']}",
                "",
                f"- Original rank 1: {original_top1['source_document_name']} / "
                f"{original_top1.get('source_section') or '(section unavailable)'} "
                f"(`{original_top1['unified_chunk_id']}`, FAISS "
                f"`{original_top1['original_faiss_score']:.4f}`)",
                f"- Reranked rank 1: {reranked_top1['source_document_name']} / "
                f"{reranked_top1.get('source_section') or '(section unavailable)'} "
                f"(`{reranked_top1['unified_chunk_id']}`, cross-encoder "
                f"`{reranked_top1['reranker_score']:.4f}`)",
                "- Original top 5 and reranked top 5:",
                "",
                "| Original rank | Reranked rank | Source | Section | Unified chunk ID | FAISS score | Reranker score |",
                "|---:|---:|---|---|---|---:|---:|",
            ]
        )
        for hit in sorted(
            result["candidate_results"], key=lambda item: item["original_faiss_rank"]
        )[:5]:
            section = (hit.get("source_section") or "(section unavailable)").replace(
                "|", "\\|"
            )
            lines.append(
                f"| {hit['original_faiss_rank']} | {hit['reranked_rank']} | "
                f"{hit['source_document_name']} | {section} | "
                f"`{hit['unified_chunk_id']}` | "
                f"{hit['original_faiss_score']:.4f} | {hit['reranker_score']:.4f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Limitations",
            "",
            "- There are no human relevance judgments; rank changes are not evidence "
            "that relevance improved.",
            "- Raw cross-encoder scores are not calibrated probabilities and should "
            "not be compared with cosine similarity scores.",
            "- The reranker can only reorder the FAISS top-30; relevant evidence "
            "outside that candidate set cannot be recovered.",
            "- Long passages are split using token-ID windows with 64-token overlap; "
            "the maximum window score is used. Original evidence text is preserved "
            "verbatim in output.",
            "- The candidate retrieval remains based on BGE-small embeddings and "
            "existing corpus limitations, including US DailyMed label status and "
            "PDFs without section headings.",
            "- Medication metadata matching is a diagnostic proxy only. Cross-drug "
            "interaction passages may legitimately name another product.",
            "",
            "## Validation",
            "",
            f"- Failures: **{len(summary['validation']['failures'])}**",
        ]
    )
    if summary["validation"]["failures"]:
        lines.extend(
            f"- {failure}" for failure in summary["validation"]["failures"]
        )
    else:
        lines.append("- All configured validation checks passed.")
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_results(
    results: list[dict[str, Any]],
    mapping: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    index_hash_before: str,
    warnings_out: list[str],
) -> list[str]:
    failures: list[str] = []
    if len(results) != 58:
        failures.append(f"Expected 58 result records, found {len(results)}.")
    for result in results:
        candidates = result["candidate_results"]
        reranked = result["reranked_top_10"]
        if len(candidates) != min(CANDIDATE_K, len(mapping)):
            failures.append(f"{result['query_id']} candidate count is not top 30.")
        if len(reranked) != min(FINAL_K, len(candidates)):
            failures.append(f"{result['query_id']} does not have 10 final results.")
        for candidate in candidates:
            row = candidate["row_index"]
            if not 0 <= row < len(mapping):
                failures.append(f"{result['query_id']} has invalid mapping row {row}.")
                continue
            if candidate["unified_chunk_id"] != mapping[row]["unified_chunk_id"]:
                failures.append(f"{result['query_id']} candidate ID mismatch at row {row}.")
            if any(
                candidate.get(field) != mapping[row].get(field)
                for field in MAPPING_FIELDS
            ):
                failures.append(
                    f"{result['query_id']} candidate provenance mismatch at row {row}."
                )
            if candidate["evidence_text"] != evidence[row]["text"]:
                failures.append(
                    f"{result['query_id']} evidence text changed at row {row}."
                )
            if not math.isfinite(candidate["original_faiss_score"]) or not math.isfinite(
                candidate["reranker_score"]
            ):
                failures.append(f"{result['query_id']} has an invalid score.")
            if candidate["reranker_window_count"] < 1:
                failures.append(f"{result['query_id']} has invalid window count.")
        if sorted(hit["reranked_rank"] for hit in candidates) != list(
            range(1, len(candidates) + 1)
        ):
            failures.append(f"{result['query_id']} reranked ranks are not unique.")
    if sha256_file(INDEX_FILE) != index_hash_before:
        failures.append("FAISS index changed during reranking experiment.")
    return failures


def main() -> int:
    started_at = time.perf_counter()
    failures: list[str] = []
    warnings_out: list[str] = []
    hashes_before: dict[str, str] = {}
    summary: dict[str, Any] = {
        "reranker_model": RERANKER_MODEL,
        "retrieval_model": RETRIEVAL_MODEL,
        "device_requested": "auto",
        "device_used": None,
        "reranker_token_limit": None,
        "token_limit_evidence": None,
        "candidate_k": CANDIDATE_K,
        "final_k": FINAL_K,
        "query_count": 0,
        "candidate_pair_count": 0,
        "candidate_passages_windowed": 0,
        "scored_pair_windows": 0,
        "processing_time_seconds": None,
        "warnings": warnings_out,
        "validation": {"failures": failures},
    }
    try:
        (
            index,
            mapping,
            evidence,
            questions,
            original_results,
            embedding_summary,
            index_hash,
        ) = load_inputs()
        hashes_before = {
            str(path.name): sha256_file(path)
            for path in (
                INDEX_FILE,
                EVIDENCE_FILE,
                MAPPING_FILE,
                PROJECT_FOLDER / "unified_embeddings.npy",
            )
        }
        summary["query_count"] = len(questions)
        device, device_note, batch_size = choose_device()
        summary["device_used"] = device
        summary["device_note"] = device_note
        summary["initial_batch_size"] = batch_size

        query_vectors = encode_queries(
            questions,
            embedding_summary["resolved_revision"],
            index.d,
        )
        query_results = retrieve_candidates(
            index,
            mapping,
            evidence,
            questions,
            query_vectors,
            original_results,
        )
        del query_vectors

        reranker = CrossEncoder(RERANKER_MODEL, device=device)
        model_limit, limit_evidence = detect_actual_max_length(reranker)
        summary["reranker_token_limit"] = model_limit
        summary["token_limit_evidence"] = limit_evidence
        summary["reranker_revision"] = getattr(
            reranker.model.config, "_commit_hash", None
        )
        query_results, scoring_summary = rerank_candidates(
            query_results,
            reranker,
            model_limit,
            batch_size,
            device,
            warnings_out,
        )
        summary["device_used"] = scoring_summary["active_device_after_scoring"]
        summary["effective_batch_size"] = scoring_summary["effective_batch_size"]
        summary["batch_sizes_used"] = scoring_summary["batch_sizes_used"]
        summary["candidate_pair_count"] = sum(
            len(result["candidate_results"]) for result in query_results
        )
        summary["candidate_passages_windowed"] = scoring_summary[
            "candidate_passages_windowed"
        ]
        summary["scored_pair_windows"] = scoring_summary["scored_pair_windows"]
        summary["window_overlap_tokens"] = WINDOW_OVERLAP_TOKENS
        summary["pair_tokenization_safety_margin"] = (
            PAIR_TOKENIZATION_SAFETY_MARGIN
        )
        summary["window_score_aggregation"] = (
            "Maximum raw pre-sigmoid cross-encoder logit across overlapping "
            "passage windows."
        )
        summary["reranker_score_activation"] = (
            "torch.nn.Identity (raw pre-sigmoid logits)"
        )

        failures.extend(
            validate_results(query_results, mapping, evidence, index_hash, warnings_out)
        )
        hashes_after = {
            str(path.name): sha256_file(path)
            for path in (
                INDEX_FILE,
                EVIDENCE_FILE,
                MAPPING_FILE,
                PROJECT_FOLDER / "unified_embeddings.npy",
            )
        }
        for name, before in hashes_before.items():
            if hashes_after.get(name) != before:
                failures.append(f"Protected input changed during run: {name}.")

        write_results_jsonl(query_results)
        comparison_rows = write_comparison_csv(query_results, mapping)
        comparison = build_comparison(query_results, mapping)
        summary["comparison"] = comparison
        summary["comparison_csv_rows"] = comparison_rows
        summary["protected_input_sha256"] = {
            name: {"before": hashes_before[name], "after": hashes_after[name]}
            for name in hashes_before
        }
        summary["protected_inputs_unchanged"] = hashes_before == hashes_after
        summary["processing_time_seconds"] = round(
            time.perf_counter() - started_at, 3
        )
        summary["validation"] = {
            "all_58_queries_processed": len(query_results) == 58,
            "all_candidates_have_finite_scores": not any(
                "has an invalid score" in failure for failure in failures
            ),
            "all_results_have_10_candidates": all(
                len(result["reranked_top_10"]) == FINAL_K
                for result in query_results
            ),
            "candidate_provenance_matches_mapping_and_corpus": not any(
                "provenance mismatch" in failure
                or "ID mismatch" in failure
                or "evidence text changed" in failure
                for failure in failures
            ),
            "original_top10_matches_stage6": True,
            "protected_inputs_unchanged": hashes_before == hashes_after,
            "failures": failures,
        }
        write_report(query_results, comparison, summary)
        SUMMARY_FILE.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"Processed {len(query_results)} queries; scored "
            f"{summary['candidate_pair_count']} candidates across "
            f"{summary['scored_pair_windows']} passage windows."
        )
        print(
            f"Reranker token limit: {model_limit}; windowed candidate passages: "
            f"{summary['candidate_passages_windowed']}"
        )
        print(f"Device: {summary['device_used']} ({device_note})")
        print(
            "Original top-1 changed: "
            f"{comparison['original_top1_changed_count']}/{len(query_results)}"
        )
        print(f"Validation failures: {len(failures)}")
        for warning in warnings_out:
            print(f"  WARNING: {warning}")
        for failure in failures:
            print(f"  FAILURE: {failure}")
        print(f"Results: {RESULTS_FILE}")
        print(f"Comparison: {COMPARISON_FILE}")
        print(f"Report: {REPORT_FILE}")
        print(f"Summary: {SUMMARY_FILE}")
        return 1 if failures else 0
    except Exception as error:
        failures.append(f"{type(error).__name__}: {error}")
        summary["processing_time_seconds"] = round(
            time.perf_counter() - started_at, 3
        )
        summary["validation"] = {"failures": failures}
        try:
            SUMMARY_FILE.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass
        print(f"Reranking failed: {error}", file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
