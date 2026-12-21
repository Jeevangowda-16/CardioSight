"""Run human-reviewable retrieval evaluation against the saved CardioGuide index."""

import csv
import hashlib
import json
import math
import re
import statistics
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_FOLDER = Path(__file__).resolve().parent
INDEX_FILE = PROJECT_FOLDER / "cardioguide_evidence.faiss"
MAPPING_FILE = PROJECT_FOLDER / "embedding_mapping.jsonl"
EVIDENCE_FILE = PROJECT_FOLDER / "unified_evidence.jsonl"
EMBEDDING_SUMMARY_FILE = PROJECT_FOLDER / "embedding_summary.json"
INDEX_SUMMARY_FILE = PROJECT_FOLDER / "faiss_index_summary.json"
QUESTIONS_FILE = PROJECT_FOLDER / "retrieval_eval_questions.json"
RESULTS_FILE = PROJECT_FOLDER / "retrieval_eval_results.jsonl"
REVIEW_CSV_FILE = PROJECT_FOLDER / "retrieval_eval_review.csv"
REPORT_FILE = PROJECT_FOLDER / "retrieval_eval_report.md"
SUMMARY_FILE = PROJECT_FOLDER / "retrieval_eval_summary.json"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
TOP_K = 10
TOP_5 = 5
MODEL_BATCH_SIZE = 16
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
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"{path.name} line {line_number} is invalid JSON: {error}"
                    ) from error
                if not isinstance(record, dict):
                    raise ValueError(
                        f"{path.name} line {line_number} is not an object."
                    )
                records.append(record)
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
    dict[str, Any],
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
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required evaluation input missing: {path}")

    embedding_summary = read_json(EMBEDDING_SUMMARY_FILE)
    index_summary = read_json(INDEX_SUMMARY_FILE)
    if embedding_summary.get("model_name") != MODEL_NAME:
        raise ValueError("Embedding summary model does not match the expected BGE model.")
    revision = embedding_summary.get("resolved_revision")
    if not isinstance(revision, str) or not revision:
        raise ValueError("Embedding summary is missing a resolved model revision.")
    if index_summary.get("index_type") != "faiss.IndexFlatIP":
        raise ValueError("Index summary does not specify faiss.IndexFlatIP.")
    if index_summary.get("model_revision") != revision:
        raise ValueError("Index and embedding model revisions do not match.")

    mapping = read_jsonl(MAPPING_FILE)
    evidence = read_jsonl(EVIDENCE_FILE)
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    if not isinstance(questions, list) or not questions:
        raise ValueError("Evaluation question dataset must be a nonempty JSON list.")
    question_ids = [item.get("query_id") for item in questions if isinstance(item, dict)]
    if len(question_ids) != len(questions) or len(question_ids) != len(set(question_ids)):
        raise ValueError("Evaluation question IDs are malformed or duplicated.")
    if any(not isinstance(item.get("query"), str) or not item["query"].strip()
           for item in questions):
        raise ValueError("Evaluation question dataset contains empty queries.")

    try:
        index = faiss.read_index(str(INDEX_FILE))
    except Exception as error:
        raise ValueError(f"Could not load persisted FAISS index: {error}") from error
    if not isinstance(index, faiss.IndexFlatIP):
        raise ValueError(f"Expected IndexFlatIP, got {type(index).__name__}.")
    if index.ntotal != len(mapping) or index.ntotal != len(evidence):
        raise ValueError(
            "Index, mapping, and evidence counts differ: "
            f"{index.ntotal}, {len(mapping)}, {len(evidence)}."
        )
    if index.d != embedding_summary.get("embedding_dimension"):
        raise ValueError("Index dimension does not match embedding summary.")
    mapping_ids = [record.get("unified_chunk_id") for record in mapping]
    evidence_ids = [record.get("unified_chunk_id") for record in evidence]
    if mapping_ids != evidence_ids:
        raise ValueError("Mapping row order does not match unified evidence.")
    if len(mapping_ids) != len(set(mapping_ids)):
        raise ValueError("Mapping IDs are not unique.")
    for row_number, (mapped, source) in enumerate(zip(mapping, evidence), start=1):
        if any(mapped.get(field) != source.get(field) for field in MAPPING_FIELDS):
            raise ValueError(
                f"Mapping row {row_number} provenance differs from unified evidence."
            )
    index_hash = sha256_file(INDEX_FILE)
    return (
        index,
        mapping,
        evidence,
        questions,
        embedding_summary,
        index_summary,
        index_hash,
    )


def encode_queries(
    questions: list[dict[str, Any]], revision: str, expected_dimension: int
) -> tuple[np.ndarray, SentenceTransformer]:
    model = SentenceTransformer(MODEL_NAME, revision=revision, device="cpu")
    query_texts = [QUERY_INSTRUCTION + item["query"] for item in questions]
    vectors = model.encode(
        query_texts,
        batch_size=MODEL_BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
        precision="float32",
    )
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if vectors.shape != (len(questions), expected_dimension):
        raise ValueError(
            f"Query embedding shape {vectors.shape}; expected "
            f"({len(questions)}, {expected_dimension})."
        )
    if not np.isfinite(vectors).all():
        raise ValueError("Query embeddings contain NaN or infinite values.")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, rtol=1e-4, atol=1e-4):
        raise ValueError("Query embeddings are not L2-normalized.")
    return vectors, model


def search_queries(
    index: faiss.IndexFlatIP,
    mapping: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    query_vectors: np.ndarray,
) -> list[dict[str, Any]]:
    scores, row_indices = index.search(query_vectors, min(TOP_K, index.ntotal))
    results: list[dict[str, Any]] = []
    for question, query_scores, indices in zip(questions, scores, row_indices):
        hits: list[dict[str, Any]] = []
        for rank, (score, row_index) in enumerate(zip(query_scores, indices), start=1):
            row = int(row_index)
            if not 0 <= row < len(mapping):
                raise ValueError(
                    f"FAISS returned invalid row {row} for {question['query_id']}."
                )
            hit = {field: mapping[row].get(field) for field in MAPPING_FIELDS}
            hit.update(
                {
                    "rank": rank,
                    "row_index": row,
                    "evidence_text": evidence[row].get("text"),
                    "similarity_score": float(score),
                    "human_relevance": None,
                    "review_status": "pending",
                    "reviewer_notes": "",
                }
            )
            hits.append(hit)
        results.append(
            {
                **question,
                "query_embedding_dimension": int(query_vectors.shape[1]),
                "query_embedding_normalized": True,
                "top_5": hits[:TOP_5],
                "top_10": hits,
            }
        )
    return results


def mentioned_medications(query: str, mapping: list[dict[str, Any]]) -> list[str]:
    known_names = {
        str(name)
        for item in mapping
        for name in (item.get("generic_drug_names") or [])
        if isinstance(name, str) and name
    }
    query_folded = query.casefold()
    mentioned = []
    for name in sorted(known_names):
        components = [part.strip() for part in name.split("/") if part.strip()]
        if components and all(
            re.search(rf"\b{re.escape(component.casefold())}\b", query_folded)
            for component in components
        ):
            mentioned.append(name)
    return mentioned


def result_mentions_medication(hit: dict[str, Any], medication: str) -> bool:
    expected_components = [
        part.casefold()
        for part in re.split(r"[/\s]+", medication)
        if part.strip()
    ]
    metadata_values = [
        *(hit.get("generic_drug_names") or []),
        *(hit.get("active_ingredients") or []),
        hit.get("product_name") or "",
        hit.get("source_document_name") or "",
    ]
    metadata_text = " ".join(str(value).casefold() for value in metadata_values)
    return bool(expected_components) and all(
        re.search(rf"\b{re.escape(component)}\b", metadata_text)
        for component in expected_components
    )


def validate_results(
    results: list[dict[str, Any]],
    mapping: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    expected_query_count: int,
) -> list[str]:
    issues: list[str] = []
    if len(results) != expected_query_count:
        issues.append(
            f"Processed {len(results)} of {expected_query_count} evaluation queries."
        )
    map_ids = [record["unified_chunk_id"] for record in mapping]
    for query_result in results:
        if query_result["query_embedding_dimension"] != 384:
            issues.append(
                f"{query_result['query_id']} has wrong query embedding dimension."
            )
        if len(query_result["top_5"]) != min(TOP_5, len(mapping)):
            issues.append(f"{query_result['query_id']} has invalid top-5 count.")
        if len(query_result["top_10"]) != min(TOP_K, len(mapping)):
            issues.append(f"{query_result['query_id']} has invalid top-10 count.")
        for hit in query_result["top_10"]:
            row = hit["row_index"]
            if not 0 <= row < len(mapping):
                issues.append(f"Invalid result row {row} for {query_result['query_id']}.")
                continue
            if hit["unified_chunk_id"] != map_ids[row]:
                issues.append(
                    f"Mapping mismatch for {query_result['query_id']} row {row}."
                )
            if any(hit.get(field) != mapping[row].get(field) for field in MAPPING_FIELDS):
                issues.append(
                    f"Result provenance mismatch for {query_result['query_id']} "
                    f"row {row}."
                )
            if any(
                hit.get(field) != evidence[row].get(field)
                for field in MAPPING_FIELDS
            ):
                issues.append(
                    f"Evidence attribution mismatch for {query_result['query_id']} "
                    f"row {row}."
                )
            if not math.isfinite(hit["similarity_score"]):
                issues.append(
                    f"Non-finite score for {query_result['query_id']} row {row}."
                )
            if hit["evidence_text"] != evidence[row].get("text"):
                issues.append(
                    f"Evidence text mismatch for {query_result['query_id']} row {row}."
                )
            if hit["rank"] <= TOP_5 and hit["row_index"] != query_result["top_5"][
                hit["rank"] - 1
            ]["row_index"]:
                issues.append(f"Top-5 subset differs for {query_result['query_id']}.")
    return issues


def make_review_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for result in results:
        for hit in result["top_10"]:
            rows.append(
                {
                    "query_id": result["query_id"],
                    "category": result["category"],
                    "query": result["query"],
                    "evidence_gap_probe": result["evidence_gap_probe"],
                    "rank": hit["rank"],
                    "included_in_top_5": hit["rank"] <= TOP_5,
                    "similarity_score": hit["similarity_score"],
                    **{field: hit.get(field) for field in MAPPING_FIELDS},
                    "evidence_text": hit["evidence_text"],
                    "human_relevance": "",
                    "review_status": "pending",
                    "reviewer_notes": "",
                }
            )
    return rows


def write_results_jsonl(results: list[dict[str, Any]]) -> None:
    with RESULTS_FILE.open("w", encoding="utf-8", newline="\n") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")


def write_review_csv(results: list[dict[str, Any]]) -> None:
    rows = make_review_rows(results)
    fieldnames = list(rows[0]) if rows else []
    with REVIEW_CSV_FILE.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def analyze_results(
    results: list[dict[str, Any]], mapping: list[dict[str, Any]]
) -> dict[str, Any]:
    source_top5: Counter[str] = Counter()
    source_top10: Counter[str] = Counter()
    document_top5: Counter[str] = Counter()
    document_top10: Counter[str] = Counter()
    chunk_retrieval_counts: Counter[str] = Counter()
    category_source_top5: dict[str, Counter[str]] = {}
    per_query: list[dict[str, Any]] = []
    top1_scores: list[float] = []
    top10_scores: list[float] = []
    review_candidates: list[dict[str, Any]] = []

    for result in results:
        category = result["category"]
        category_source_top5.setdefault(category, Counter())
        top5, top10 = result["top_5"], result["top_10"]
        for hit in top5:
            source_top5[str(hit["source_type"])] += 1
            document_top5[str(hit["source_document_name"])] += 1
            category_source_top5[category][str(hit["source_type"])] += 1
        for hit in top10:
            source_top10[str(hit["source_type"])] += 1
            document_top10[str(hit["source_document_name"])] += 1
            chunk_retrieval_counts[str(hit["unified_chunk_id"])] += 1

        scores5 = [float(hit["similarity_score"]) for hit in top5]
        top1_scores.append(scores5[0])
        top10_scores.extend(float(hit["similarity_score"]) for hit in top10)
        source_types = Counter(str(hit["source_type"]) for hit in top5)
        source_documents = Counter(
            str(hit["source_document_name"]) for hit in top5
        )
        repeated_doc = max(source_documents.values(), default=0) >= 4
        low_top1 = scores5[0] < 0.60
        low_score_spread = scores5[0] - scores5[-1] < 0.01
        candidate_reasons = []
        targets = mentioned_medications(result["query"], mapping)
        if targets and not any(
            result_mentions_medication(top5[0], target) for target in targets
        ):
            candidate_reasons.append(
                "query names "
                + ", ".join(targets)
                + " but top-1 source metadata does not identify that medication"
            )
        top1_section = str(top5[0].get("source_section") or "").casefold()
        if (
            result["category"] == "Medication warnings"
            and not any(term in top1_section for term in ("warning", "precaution"))
        ):
            candidate_reasons.append(
                "top-1 heading is not explicitly a warning/precaution section; "
                "inspect passage text"
            )
        if (
            result["query_id"] == "sodium-salt-02"
            and top5[0]["source_type"] == "drug_label"
            and any(term in top1_section for term in ("dosage", "administration"))
        ):
            candidate_reasons.append(
                "top-1 is a drug-label dosage/administration section for a "
                "daily-sodium-limit query; inspect for topical mismatch"
            )
        if low_top1:
            candidate_reasons.append(
                "top-1 score below 0.60 (heuristic only; scores are uncalibrated)"
            )
        if repeated_doc:
            candidate_reasons.append(
                "at least 4 of top 5 from one document (review source concentration)"
            )
        if low_score_spread:
            candidate_reasons.append(
                "top-1/top-5 score spread below 0.01 (close ranking; inspect manually)"
            )
        if result["evidence_gap_probe"]:
            candidate_reasons.append(
                "question intentionally probes ambiguous or possibly missing evidence"
            )
        if candidate_reasons:
            review_candidates.append(
                {
                    "query_id": result["query_id"],
                    "query": result["query"],
                    "reasons": candidate_reasons,
                }
            )
        per_query.append(
            {
                "query_id": result["query_id"],
                "category": category,
                "top1_score": scores5[0],
                "top5_score_mean": statistics.mean(scores5),
                "top1_source_type": top5[0]["source_type"],
                "top1_source_document": top5[0]["source_document_name"],
                "top5_source_type_counts": dict(source_types),
                "top5_source_document_counts": dict(source_documents),
                "top5_distinct_documents": len(source_documents),
                "candidate_for_human_review": bool(candidate_reasons),
            }
        )

    repeated_chunks = [
        {"unified_chunk_id": chunk_id, "retrieval_count": count}
        for chunk_id, count in chunk_retrieval_counts.most_common()
        if count > 1
    ]
    return {
        "retrieval_rows": {
            "top_5": sum(len(result["top_5"]) for result in results),
            "top_10": sum(len(result["top_10"]) for result in results),
        },
        "source_type_distribution": {
            "top_5": dict(source_top5),
            "top_10": dict(source_top10),
        },
        "source_document_distribution": {
            "top_5": dict(document_top5.most_common()),
            "top_10": dict(document_top10.most_common()),
        },
        "category_top_5_source_type_distribution": {
            category: dict(counts)
            for category, counts in sorted(category_source_top5.items())
        },
        "repeated_retrieval": {
            "unique_chunks_seen_in_top_10": len(chunk_retrieval_counts),
            "chunks_retrieved_for_multiple_queries": len(repeated_chunks),
            "most_repeated_chunks": repeated_chunks[:25],
        },
        "similarity_score_statistics": {
            "top_1_mean": statistics.mean(top1_scores) if top1_scores else None,
            "top_1_min": min(top1_scores) if top1_scores else None,
            "top_1_max": max(top1_scores) if top1_scores else None,
            "top_10_mean": statistics.mean(top10_scores) if top10_scores else None,
            "score_interpretation": (
                "Scores are cosine similarities for normalized vectors. They are "
                "not calibrated relevance probabilities or medical-correctness scores."
            ),
        },
        "human_review": {
            "judgments_assigned_automatically": 0,
            "human_relevance_metrics_computed": False,
            "pending_hit_reviews": sum(len(result["top_10"]) for result in results),
            "heuristic_review_candidates": review_candidates,
            "heuristics_note": (
                "Candidates are prompts for human inspection only. They are not "
                "claims that results are irrelevant or medically incorrect."
            ),
        },
        "per_query": per_query,
    }


def write_report(
    results: list[dict[str, Any]],
    analysis: dict[str, Any],
    failures: list[str],
    mapping: list[dict[str, Any]],
) -> None:
    lines = [
        "# CardioGuide retrieval quality evaluation",
        "",
        f"- Evaluation queries processed: **{len(results)}**",
        f"- Retrieved hits: **{analysis['retrieval_rows']['top_5']} top-5**; "
        f"**{analysis['retrieval_rows']['top_10']} top-10**",
        "- FAISS: exact CPU `IndexFlatIP`; saved index was loaded read-only.",
        "- Query embeddings: same pinned BGE model revision, query retrieval "
        "instruction, L2-normalized.",
        "- Relevance judgments: **none assigned automatically**. All result "
        "review fields remain pending.",
        "",
        "## Automatically computed results (not relevance metrics)",
        "",
        f"- Top-5 source distribution: `{analysis['source_type_distribution']['top_5']}`",
        f"- Top-10 source distribution: `{analysis['source_type_distribution']['top_10']}`",
        f"- Distinct chunks retrieved in top-10: "
        f"{analysis['repeated_retrieval']['unique_chunks_seen_in_top_10']}",
        f"- Chunks appearing for multiple queries: "
        f"{analysis['repeated_retrieval']['chunks_retrieved_for_multiple_queries']}",
        f"- Mean top-1 similarity: "
        f"{analysis['similarity_score_statistics']['top_1_mean']:.4f}",
        f"- Mean top-10 similarity: "
        f"{analysis['similarity_score_statistics']['top_10_mean']:.4f}",
        "- These metrics describe index output and score distributions only. "
        "No ground-truth relevance labels exist yet, so precision, recall, MRR, "
        "and nDCG are not reported.",
        "",
        "## Preliminary observations for human review",
        "",
        "Similarity and source concentration are not proof of relevance. "
        "The following are only inspection prompts; reviewers should read the "
        "retrieved evidence and decide relevance themselves.",
        "",
    ]
    for candidate in analysis["human_review"]["heuristic_review_candidates"]:
        reason_text = "; ".join(candidate["reasons"])
        lines.append(
            f"- `{candidate['query_id']}` — {candidate['query']} "
            f"({reason_text})"
        )
    if not analysis["human_review"]["heuristic_review_candidates"]:
        lines.append("- No queries met the configured review heuristics.")

    lines.extend(["", "## Top-5 source mix by category", ""])
    for category, distribution in analysis[
        "category_top_5_source_type_distribution"
    ].items():
        lines.append(f"- **{category}:** `{distribution}`")

    lines.extend(["", "## Representative ranked results", ""])
    representative_ids = [
        "nutrition-01",
        "warfarin-01",
        "warnings-01",
        "evidence-gap-01",
    ]
    by_id = {result["query_id"]: result for result in results}
    for query_id in representative_ids:
        result = by_id.get(query_id)
        if not result:
            continue
        lines.extend([f"### {query_id}: {result['query']}", ""])
        for hit in result["top_5"]:
            source_section = hit.get("source_section") or "(section unavailable)"
            pages = hit.get("page_numbers") or []
            page_suffix = f"; pages {', '.join(map(str, pages))}" if pages else ""
            lines.append(
                f"{hit['rank']}. **{hit['source_document_name']}** — "
                f"{source_section}{page_suffix}; `{hit['unified_chunk_id']}`; "
                f"score `{hit['similarity_score']:.6f}`"
            )
        lines.append("")

    lines.extend(
        [
            "## Specific retrieval observations for human review",
            "",
            "These are rank/metadata observations from this run, not relevance "
            "judgments. Inspect the displayed evidence text in the JSONL or CSV "
            "before deciding whether a result is useful.",
            "",
        ]
    )
    observations = []
    for result in results:
        reasons = []
        targets = mentioned_medications(result["query"], mapping)
        top1 = result["top_10"][0]
        top1_section = str(top1.get("source_section") or "").casefold()
        if targets and not any(
            result_mentions_medication(top1, target) for target in targets
        ):
            reasons.append(
                f"query names {', '.join(targets)}, but rank 1 is "
                f"{top1.get('source_document_name')} / "
                f"{top1.get('source_section') or '(section unavailable)'}"
            )
        if (
            result["category"] == "Medication warnings"
            and not any(term in top1_section for term in ("warning", "precaution"))
        ):
            reasons.append(
                "rank-1 heading is not explicitly a warnings/precautions heading"
            )
        if (
            result["query_id"] == "sodium-salt-02"
            and top1["source_type"] == "drug_label"
            and any(term in top1_section for term in ("dosage", "administration"))
        ):
            reasons.append(
                "rank-1 is a drug-label dosage/administration section for a "
                "daily sodium-limit question"
            )
        if reasons:
            observations.append((result, reasons))
    for result, reasons in observations:
        lines.append(
            f"- `{result['query_id']}` — {result['query']}: "
            + "; ".join(reasons)
            + ". This may still be useful evidence; human review is required."
        )
    if not observations:
        lines.append("- No specific rank/metadata review prompts were detected.")

    lines.extend(
        [
            "",
            "## Limitations and interpretation",
            "",
            "- There are no human-assessed relevance judgments or ground-truth "
            "answers in this run. Similarity scores must not be interpreted as "
            "medical correctness.",
            "- Questions that intentionally probe ambiguous wording, individual "
            "treatment, local Indian product/dose information, or likely corpus "
            "gaps require reviewer interpretation; retrieval alone cannot establish "
            "whether evidence is sufficient.",
            "- The PDF source schema has page/document attribution but no section "
            "heading, so PDF sections appear unavailable.",
            "- The DailyMed collection comprises selected US labels; status is "
            "unconfirmed, and retrieved text may not match India-approved products.",
            "- The BGE query instruction can be applied to queries without changing "
            "stored passage embeddings. Comparisons with earlier raw-query smoke "
            "tests are therefore not score-for-score.",
            "- A named-medication/top-result metadata mismatch is only a review "
            "prompt. Cross-medication interaction questions can legitimately "
            "retrieve another product's label, and metadata checks cannot decide "
            "whether its text answers the query.",
            "- The relevance CSV has editable `human_relevance`, `review_status`, "
            "and `reviewer_notes` columns. Suggested relevance scale: relevant, "
            "partially_relevant, not_relevant, or insufficient_evidence; this is "
            "a human workflow suggestion, not a judgment assigned here.",
            "",
            "## Validation",
            "",
            f"- Failures: **{len(failures)}**",
        ]
    )
    if failures:
        lines.extend(f"- {failure}" for failure in failures)
    else:
        lines.append("- All configured validation checks passed.")
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    started_at = time.perf_counter()
    failures: list[str] = []
    index_hash_before: str | None = None
    try:
        (
            index,
            mapping,
            evidence,
            questions,
            embedding_summary,
            index_summary,
            index_hash_before,
        ) = load_inputs()
        query_vectors, _model = encode_queries(
            questions,
            embedding_summary["resolved_revision"],
            index.d,
        )
        results = search_queries(
            index, mapping, evidence, questions, query_vectors
        )
        failures.extend(
            validate_results(results, mapping, evidence, len(questions))
        )
        index_hash_after = sha256_file(INDEX_FILE)
        if index_hash_after != index_hash_before:
            failures.append("FAISS index changed during evaluation.")

        write_results_jsonl(results)
        write_review_csv(results)
        analysis = analyze_results(results, mapping)
        summary = {
            "evaluation_questions_file": QUESTIONS_FILE.name,
            "evaluation_results_file": RESULTS_FILE.name,
            "review_csv_file": REVIEW_CSV_FILE.name,
            "report_file": REPORT_FILE.name,
            "index_file": INDEX_FILE.name,
            "index_sha256_before": index_hash_before,
            "index_sha256_after": index_hash_after,
            "index_unchanged": index_hash_before == index_hash_after,
            "index_type": type(index).__name__,
            "embedding_model": embedding_summary["model_name"],
            "embedding_model_revision": embedding_summary["resolved_revision"],
            "query_instruction": QUERY_INSTRUCTION,
            "query_embedding_dimension": int(query_vectors.shape[1]),
            "query_normalization": "L2-normalized, float32",
            "query_count": len(questions),
            "top_k": TOP_K,
            "processing_time_seconds": round(time.perf_counter() - started_at, 3),
            "automatic_relevance_judgments": 0,
            "human_relevance_metrics_computed": False,
            "analysis": analysis,
            "validation": {
                "all_queries_processed": len(results) == len(questions),
                "query_embedding_dimensions_valid": query_vectors.shape
                == (len(questions), index.d),
                "all_result_rows_valid": not any(
                    "Invalid result row" in failure
                    or "Mapping mismatch" in failure
                    for failure in failures
                ),
                "result_provenance_matches_sources": not any(
                    "provenance mismatch" in failure
                    or "attribution mismatch" in failure
                    for failure in failures
                ),
                "similarity_scores_finite": all(
                    math.isfinite(hit["similarity_score"])
                    for result in results
                    for hit in result["top_10"]
                ),
                "failures": failures,
            },
            "limitations": [
                "No ground-truth relevance labels are available; automatic relevance metrics are not computed.",
                "Similarity scores are not calibrated relevance probabilities or medical correctness.",
                "Human review is required to identify unrelated results and evidence sufficiency.",
                "PDF source records have no section headings in the current schema.",
                "The DailyMed data comprises US labels with unconfirmed status and may not match Indian products.",
            ],
        }
        write_report(results, analysis, failures, mapping)
        SUMMARY_FILE.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"Processed {len(results)} queries; {sum(len(r['top_5']) for r in results)} "
            f"top-5 hits and {sum(len(r['top_10']) for r in results)} top-10 hits."
        )
        print(
            f"Top-5 source distribution: "
            f"{analysis['source_type_distribution']['top_5']}"
        )
        print(
            f"Repeated top-10 chunks across queries: "
            f"{analysis['repeated_retrieval']['chunks_retrieved_for_multiple_queries']}"
        )
        print(f"Validation failures: {len(failures)}")
        for failure in failures:
            print(f"  WARNING: {failure}")
        print(f"Results: {RESULTS_FILE}")
        print(f"Review CSV: {REVIEW_CSV_FILE}")
        print(f"Report: {REPORT_FILE}")
        print(f"Summary: {SUMMARY_FILE}")
        return 1 if failures else 0
    except Exception as error:
        failures.append(f"{type(error).__name__}: {error}")
        error_summary = {
            "query_count": 0,
            "failures": failures,
            "processing_time_seconds": round(time.perf_counter() - started_at, 3),
            "index_sha256_before": index_hash_before,
        }
        try:
            SUMMARY_FILE.write_text(
                json.dumps(error_summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass
        print(f"Retrieval evaluation failed: {error}", file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
