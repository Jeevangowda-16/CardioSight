"""Build and validate a persistent CPU FAISS inner-product evidence index."""

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


PROJECT_FOLDER = Path(__file__).resolve().parent
EMBEDDINGS_FILE = PROJECT_FOLDER / "unified_embeddings.npy"
MAPPING_FILE = PROJECT_FOLDER / "embedding_mapping.jsonl"
EVIDENCE_FILE = PROJECT_FOLDER / "unified_evidence.jsonl"
EMBEDDING_SUMMARY_FILE = PROJECT_FOLDER / "embedding_summary.json"
INDEX_FILE = PROJECT_FOLDER / "cardioguide_evidence.faiss"
SUMMARY_FILE = PROJECT_FOLDER / "faiss_index_summary.json"
SEARCH_REPORT_FILE = PROJECT_FOLDER / "faiss_test_search_results.md"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
NORMALIZATION_TOLERANCE = 1e-4
SEARCH_TOP_K = 5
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
TEST_QUERIES = (
    "What foods should a person with coronary artery disease limit?",
    "What should someone taking warfarin know about dietary changes?",
    "What are the warnings associated with amiodarone?",
    "Does sacubitril/valsartan contain two active ingredients?",
)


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
        with path.open("r", encoding="utf-8") as input_file:
            for line_number, line in enumerate(input_file, start=1):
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
                        f"{path.name} line {line_number} must be a JSON object."
                    )
                records.append(record)
    except OSError as error:
        raise ValueError(f"Could not read {path.name}: {error}") from error
    return records


def load_inputs() -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    for path in (
        EMBEDDINGS_FILE,
        MAPPING_FILE,
        EVIDENCE_FILE,
        EMBEDDING_SUMMARY_FILE,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file is missing: {path}")

    try:
        embeddings = np.load(EMBEDDINGS_FILE, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not load embedding matrix: {error}") from error
    if embeddings.ndim != 2:
        raise ValueError(f"Embedding matrix must be 2D; got shape {embeddings.shape}.")
    if embeddings.dtype != np.float32:
        raise ValueError(
            f"Embedding matrix must have dtype float32; got {embeddings.dtype}."
        )
    if embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        raise ValueError(f"Embedding matrix is empty: {embeddings.shape}.")

    mapping = read_jsonl(MAPPING_FILE)
    evidence = read_jsonl(EVIDENCE_FILE)
    embedding_summary = read_json(EMBEDDING_SUMMARY_FILE)
    expected_dimension = embedding_summary.get("embedding_dimension")
    expected_count = embedding_summary.get("record_count")
    if expected_dimension != embeddings.shape[1]:
        raise ValueError(
            "Embedding dimension does not match embedding summary: "
            f"{embeddings.shape[1]} vs {expected_dimension}."
        )
    if expected_count != embeddings.shape[0]:
        raise ValueError(
            "Embedding count does not match embedding summary: "
            f"{embeddings.shape[0]} vs {expected_count}."
        )
    if len(mapping) != embeddings.shape[0]:
        raise ValueError(
            f"Mapping row count {len(mapping)} does not match embeddings "
            f"{embeddings.shape[0]}."
        )
    if len(evidence) != embeddings.shape[0]:
        raise ValueError(
            f"Evidence row count {len(evidence)} does not match embeddings "
            f"{embeddings.shape[0]}."
        )

    mapping_ids = [record.get("unified_chunk_id") for record in mapping]
    evidence_ids = [record.get("unified_chunk_id") for record in evidence]
    if any(not isinstance(value, str) or not value.strip() for value in mapping_ids):
        raise ValueError("Mapping contains an empty or invalid unified chunk ID.")
    if len(mapping_ids) != len(set(mapping_ids)):
        raise ValueError("Mapping contains duplicate unified chunk IDs.")
    if mapping_ids != evidence_ids:
        raise ValueError(
            "Mapping IDs/order do not exactly match unified evidence records."
        )
    for row_number, (mapped, source) in enumerate(zip(mapping, evidence), start=1):
        mismatched_fields = [
            field for field in MAPPING_FIELDS if mapped.get(field) != source.get(field)
        ]
        if mismatched_fields:
            raise ValueError(
                f"Mapping row {row_number} differs from its evidence record in "
                f"fields: {mismatched_fields}."
            )
    if any(not isinstance(record.get("text"), str) or not record["text"].strip()
           for record in evidence):
        raise ValueError("Unified evidence contains empty or invalid text.")

    for start in range(0, embeddings.shape[0], 256):
        vectors = np.asarray(embeddings[start : start + 256])
        if not np.isfinite(vectors).all():
            raise ValueError(f"Embedding vectors contain NaN/Inf near row {start}.")
        norms = np.linalg.norm(vectors, axis=1)
        if not np.allclose(
            norms, 1.0, rtol=NORMALIZATION_TOLERANCE, atol=NORMALIZATION_TOLERANCE
        ):
            raise ValueError(
                f"Embedding vectors are not L2-normalized near row {start}."
            )
    return embeddings, mapping, embedding_summary


def create_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_and_reload_index(index: faiss.IndexFlatIP) -> faiss.IndexFlatIP:
    temporary_path = INDEX_FILE.with_name(f".{INDEX_FILE.name}.tmp")
    try:
        faiss.write_index(index, str(temporary_path))
        os.replace(temporary_path, INDEX_FILE)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    reloaded = faiss.read_index(str(INDEX_FILE))
    if reloaded.ntotal != index.ntotal or reloaded.d != index.d:
        raise ValueError("Reloaded index count or dimension does not match saved index.")
    if not isinstance(reloaded, faiss.IndexFlatIP):
        raise ValueError("Reloaded index is not a FAISS IndexFlatIP.")
    return reloaded


def load_query_model(embedding_summary: dict[str, Any]) -> SentenceTransformer:
    model_name = embedding_summary.get("model_name")
    revision = embedding_summary.get("resolved_revision")
    if model_name != MODEL_NAME:
        raise ValueError(
            f"Embedding model is {model_name!r}, expected {MODEL_NAME!r}."
        )
    if not isinstance(revision, str) or not revision:
        raise ValueError("Embedding summary does not contain a resolved model revision.")
    return SentenceTransformer(
        MODEL_NAME,
        revision=revision,
        device="cpu",
    )


def run_test_searches(
    index: faiss.IndexFlatIP,
    mapping: list[dict[str, Any]],
    model: SentenceTransformer,
) -> list[dict[str, Any]]:
    query_vectors = model.encode(
        list(TEST_QUERIES),
        batch_size=4,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
        precision="float32",
    )
    query_vectors = np.ascontiguousarray(query_vectors, dtype=np.float32)
    if query_vectors.shape != (len(TEST_QUERIES), index.d):
        raise ValueError(
            f"Query embedding shape {query_vectors.shape} does not match index "
            f"dimension {index.d}."
        )
    if not np.isfinite(query_vectors).all():
        raise ValueError("Query embeddings contain NaN or infinite values.")

    scores, indices = index.search(query_vectors, min(SEARCH_TOP_K, index.ntotal))
    results: list[dict[str, Any]] = []
    for query, query_scores, query_indices in zip(TEST_QUERIES, scores, indices):
        hits = []
        for score, row_index in zip(query_scores, query_indices):
            if row_index < 0 or row_index >= len(mapping):
                raise ValueError(f"FAISS returned invalid row index {row_index}.")
            hit = dict(mapping[int(row_index)])
            hit["row_index"] = int(row_index)
            hit["similarity_score"] = float(score)
            hits.append(hit)
        results.append({"query": query, "results": hits})
    return results


def validate_reloaded_index(
    index: faiss.IndexFlatIP,
    embeddings: np.ndarray,
    mapping: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> list[str]:
    issues: list[str] = []
    if index.ntotal != embeddings.shape[0]:
        issues.append(
            f"Index vectors {index.ntotal} != embedding rows {embeddings.shape[0]}."
        )
    if index.d != embeddings.shape[1]:
        issues.append(
            f"Index dimension {index.d} != embedding dimension {embeddings.shape[1]}."
        )
    reconstructed = index.reconstruct_n(0, index.ntotal)
    if reconstructed.shape != embeddings.shape or not np.array_equal(
        reconstructed, np.asarray(embeddings)
    ):
        issues.append(
            "Reconstructed index vectors do not exactly match embedding rows/order."
        )
    expected_ids = [record["unified_chunk_id"] for record in mapping]
    if len(expected_ids) != len(set(expected_ids)):
        issues.append("Mapping IDs are not unique.")
    for query_result in results:
        for hit in query_result["results"]:
            row_index = hit["row_index"]
            if not 0 <= row_index < len(mapping):
                issues.append(f"Search result has invalid mapping row {row_index}.")
            elif hit["unified_chunk_id"] != expected_ids[row_index]:
                issues.append(
                    f"Search result at row {row_index} maps to the wrong evidence ID."
                )
            if not np.isfinite(hit["similarity_score"]):
                issues.append(
                    f"Search result score is not finite for row {row_index}."
                )
    return issues


def write_search_report(results: list[dict[str, Any]]) -> None:
    lines = [
        "# CardioGuide FAISS test searches",
        "",
        "Exact inner-product scores from the reloaded CPU `IndexFlatIP`. "
        "Embeddings and queries are L2-normalized, so scores are cosine similarity.",
        "",
    ]
    for query_result in results:
        lines.extend([f"## {query_result['query']}", ""])
        for rank, hit in enumerate(query_result["results"], start=1):
            pages = hit.get("page_numbers") or []
            page_text = f"; pages {', '.join(map(str, pages))}" if pages else ""
            section = hit.get("source_section") or "(section unavailable)"
            lines.append(
                f"{rank}. **{hit['source_document_name']}** — {section}"
                f"{page_text}; chunk `{hit['unified_chunk_id']}`; "
                f"score `{hit['similarity_score']:.6f}`; row `{hit['row_index']}`"
            )
        lines.append("")
    SEARCH_REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    started_at = time.perf_counter()
    failures: list[str] = []
    summary: dict[str, Any] = {
        "index_file": INDEX_FILE.name,
        "mapping_file": MAPPING_FILE.name,
        "embedding_file": EMBEDDINGS_FILE.name,
        "index_type": "faiss.IndexFlatIP",
        "faiss_version": getattr(faiss, "__version__", "unknown"),
        "device": "CPU",
        "similarity": "Inner product; cosine similarity because both vectors are L2-normalized.",
        "record_count": None,
        "dimension": None,
        "normalization": None,
        "model_name": None,
        "model_revision": None,
        "processing_time_seconds": None,
        "validation": {},
        "test_search_results": [],
        "failures": failures,
    }
    try:
        embeddings, mapping, embedding_summary = load_inputs()
        summary["record_count"] = int(embeddings.shape[0])
        summary["dimension"] = int(embeddings.shape[1])
        summary["normalization"] = embedding_summary.get("normalization_method")
        summary["model_name"] = embedding_summary.get("model_name")
        summary["model_revision"] = embedding_summary.get("resolved_revision")

        index = create_index(embeddings)
        reloaded_index = save_and_reload_index(index)
        del index
        del embeddings

        model = load_query_model(embedding_summary)
        test_results = run_test_searches(reloaded_index, mapping, model)
        issues = validate_reloaded_index(
            reloaded_index,
            np.load(EMBEDDINGS_FILE, mmap_mode="r", allow_pickle=False),
            mapping,
            test_results,
        )
        summary["test_search_results"] = test_results
        summary["validation"] = {
            "index_exists_and_reloaded": True,
            "index_vector_count": int(reloaded_index.ntotal),
            "index_dimension": int(reloaded_index.d),
            "mapping_count": len(mapping),
            "mapping_ids_unique": len(
                {record["unified_chunk_id"] for record in mapping}
            )
            == len(mapping),
            "input_matrix_validated_before_indexing": True,
            "indexed_vectors_match_embedding_rows_in_order": not any(
                "do not exactly match embedding rows/order" in issue
                for issue in issues
            ),
            "searches_run_on_reloaded_index": len(test_results),
            "issues": issues,
        }
        if issues:
            failures.extend(issues)
        summary["processing_time_seconds"] = round(
            time.perf_counter() - started_at, 3
        )
        write_search_report(test_results)
        SUMMARY_FILE.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print_summary(summary)
        return 1 if failures else 0
    except Exception as error:
        failures.append(f"{type(error).__name__}: {error}")
        summary["processing_time_seconds"] = round(
            time.perf_counter() - started_at, 3
        )
        try:
            SUMMARY_FILE.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError as write_error:
            print(f"Could not save error summary: {write_error}", file=sys.stderr)
        print(f"FAISS index build failed: {error}", file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        return 1


def print_summary(summary: dict[str, Any]) -> None:
    validation = summary["validation"]
    print("FAISS index processing summary")
    print(f"Index type: {summary['index_type']}")
    print(f"Vectors: {validation['index_vector_count']}")
    print(f"Dimension: {validation['index_dimension']}")
    print(f"Embedding model: {summary['model_name']} ({summary['model_revision']})")
    print(f"Index reloaded and searched: {validation['index_exists_and_reloaded']}")
    print(f"Validation issues: {len(validation['issues'])}")
    for issue in validation["issues"]:
        print(f"  WARNING: {issue}")
    print(f"Processing time: {summary['processing_time_seconds']} seconds")
    print(f"Index: {INDEX_FILE}")
    print(f"Summary: {SUMMARY_FILE}")
    print(f"Test searches: {SEARCH_REPORT_FILE}")
    for query_result in summary["test_search_results"]:
        print(f"\nQUERY: {query_result['query']}")
        for rank, hit in enumerate(query_result["results"], start=1):
            section = hit.get("source_section") or "(section unavailable)"
            print(
                f"  {rank}. score={hit['similarity_score']:.6f} "
                f"source={hit['source_document_name']} section={section} "
                f"chunk={hit['unified_chunk_id']}"
            )


if __name__ == "__main__":
    raise SystemExit(main())
