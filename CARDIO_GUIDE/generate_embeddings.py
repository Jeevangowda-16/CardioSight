"""Generate normalized BGE passage embeddings for unified CardioGuide evidence."""

import argparse
import json
import os
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


PROJECT_FOLDER = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_FOLDER / "unified_evidence.jsonl"
EMBEDDINGS_FILE = PROJECT_FOLDER / "unified_embeddings.npy"
MAPPING_FILE = PROJECT_FOLDER / "embedding_mapping.jsonl"
SUMMARY_FILE = PROJECT_FOLDER / "embedding_summary.json"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_BATCH_SIZE = 32
CUDA_AUTO_MIN_FREE_BYTES = 2 * 1024**3
WINDOW_OVERLAP_TOKENS = 64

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate BGE embeddings for unified_evidence.jsonl."
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Device to use. Auto selects CUDA only when it has at least 2 GiB free.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Maximum number of text windows encoded in one model batch.",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Hugging Face model revision or commit hash (default: main).",
    )
    return parser.parse_args()


def read_records(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    issues: list[str] = []
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                issues.append(f"Input line {line_number} is blank.")
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                issues.append(f"Input line {line_number} is invalid JSON: {error}")
                continue
            if not isinstance(record, dict):
                issues.append(f"Input line {line_number} is not a JSON object.")
                continue
            if not isinstance(record.get("unified_chunk_id"), str) or not record[
                "unified_chunk_id"
            ].strip():
                issues.append(f"Input line {line_number} has no unified_chunk_id.")
                continue
            if not isinstance(record.get("text"), str) or not record["text"].strip():
                issues.append(f"Input line {line_number} has empty or invalid text.")
                continue
            records.append(record)
    if issues:
        raise ValueError(
            f"Found {len(issues)} malformed or incomplete input record(s); "
            f"no records were embedded. Details: {issues}"
        )
    if not records:
        raise ValueError("Input dataset contains no evidence records.")
    return records, issues


def choose_device(requested: str) -> tuple[str, str]:
    if requested == "cpu":
        return "cpu", "CPU selected by request."
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return "cuda", "CUDA selected by request."
    if not torch.cuda.is_available():
        return "cpu", "CUDA is unavailable; using CPU."
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < CUDA_AUTO_MIN_FREE_BYTES:
        return (
            "cpu",
            f"CUDA has only {free_bytes} free bytes of {total_bytes}; "
            "using CPU to avoid memory pressure.",
        )
    return (
        "cuda",
        f"CUDA selected with {free_bytes} free bytes of {total_bytes}.",
    )


def split_into_windows(
    text: str, tokenizer: Any, max_sequence_length: int
) -> tuple[list[str], list[int]]:
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    content_limit = max_sequence_length - special_tokens
    step = content_limit - WINDOW_OVERLAP_TOKENS
    if content_limit <= WINDOW_OVERLAP_TOKENS:
        raise ValueError(
            f"Model sequence length {max_sequence_length} is too small for "
            f"{WINDOW_OVERLAP_TOKENS} overlap tokens."
        )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Token indices sequence length is longer than the specified maximum",
            category=UserWarning,
        )
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
    offsets = encoded["offset_mapping"]
    token_count = len(offsets)
    if token_count <= content_limit:
        return [text], [token_count]

    windows: list[str] = []
    token_weights: list[int] = []
    previous_end = 0
    for start in range(0, token_count, step):
        end = min(start + content_limit, token_count)
        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]
        window = text[char_start:char_end]
        if window.strip():
            windows.append(window)
            token_weights.append(end - max(start, previous_end))
            previous_end = end
        if end == token_count:
            break
    return windows, token_weights


def normalize_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("A generated embedding has zero norm.")
    return values / norms


def encode_record_batch(
    records: list[dict[str, Any]],
    model: SentenceTransformer,
    batch_size: int,
) -> tuple[np.ndarray, int, int]:
    tokenizer = model.tokenizer
    max_length = model.max_seq_length
    windows: list[str] = []
    owners: list[int] = []
    weights: list[int] = []
    windowed_records = 0

    for index, record in enumerate(records):
        record_windows, record_weights = split_into_windows(
            record["text"], tokenizer, max_length
        )
        if len(record_windows) > 1:
            windowed_records += 1
        windows.extend(record_windows)
        owners.extend([index] * len(record_windows))
        weights.extend(record_weights)

    window_embeddings = model.encode(
        windows,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,
        precision="float32",
    )
    window_embeddings = np.asarray(window_embeddings, dtype=np.float32)
    record_embeddings = np.zeros(
        (len(records), window_embeddings.shape[1]), dtype=np.float32
    )
    weight_totals = np.zeros(len(records), dtype=np.float32)
    for owner, weight, embedding in zip(owners, weights, window_embeddings):
        record_embeddings[owner] += embedding * weight
        weight_totals[owner] += weight
    record_embeddings /= weight_totals[:, None]
    return normalize_rows(record_embeddings), windowed_records, len(windows)


def get_model_revision(model: SentenceTransformer) -> str | None:
    try:
        transformer = model._first_module()
        return getattr(transformer.auto_model.config, "_commit_hash", None)
    except (AttributeError, TypeError):
        return None


def make_mapping(record: dict[str, Any]) -> dict[str, Any]:
    return {field: record.get(field) for field in MAPPING_FIELDS}


def write_summary(summary: dict[str, Any]) -> None:
    SUMMARY_FILE.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    started_at = time.perf_counter()
    summary: dict[str, Any] = {
        "input_file": INPUT_FILE.name,
        "embeddings_file": EMBEDDINGS_FILE.name,
        "mapping_file": MAPPING_FILE.name,
        "model_name": MODEL_NAME,
        "requested_revision": args.revision,
        "resolved_revision": None,
        "embedding_dimension": None,
        "record_count": 0,
        "normalization_method": "L2 normalization (unit-length float32 vectors).",
        "embedding_input_format": (
            "Original passage text with no query instruction/prefix, as required "
            "for BAAI/bge-small-en-v1.5 passage embeddings."
        ),
        "long_text_handling": (
            f"Texts exceeding the model token limit are encoded as overlapping "
            f"{WINDOW_OVERLAP_TOKENS}-token-overlap windows. Window embeddings are "
            "weighted by non-overlap token counts, averaged per record, then "
            "L2-normalized."
        ),
        "device": None,
        "device_selection": None,
        "batch_size": args.batch_size,
        "model_max_sequence_length": None,
        "windowed_record_count": 0,
        "encoded_window_count": 0,
        "processing_time_seconds": None,
        "failures": [],
        "validation": {},
    }

    temporary_paths: list[Path] = []
    try:
        if args.batch_size < 1:
            raise ValueError("--batch-size must be at least 1.")
        if not INPUT_FILE.is_file():
            raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")
        records, _ = read_records(INPUT_FILE)
        summary["record_count"] = len(records)
        ids = [record["unified_chunk_id"] for record in records]
        if len(ids) != len(set(ids)):
            raise ValueError("Input contains duplicate unified chunk IDs.")

        device, selection_note = choose_device(args.device)
        summary["device"] = device
        summary["device_selection"] = selection_note
        batch_size = args.batch_size
        if device == "cuda":
            free_bytes, _ = torch.cuda.mem_get_info()
            if free_bytes < 4 * 1024**3:
                batch_size = min(batch_size, 8)
            elif free_bytes < 8 * 1024**3:
                batch_size = min(batch_size, 16)
        summary["batch_size"] = batch_size

        model = SentenceTransformer(
            MODEL_NAME,
            revision=args.revision,
            device=device,
        )
        if hasattr(model, "get_embedding_dimension"):
            dimension = model.get_embedding_dimension()
        else:
            dimension = model.get_sentence_embedding_dimension()
        if not dimension:
            raise RuntimeError("The model did not report an embedding dimension.")
        summary["embedding_dimension"] = dimension
        summary["resolved_revision"] = get_model_revision(model)
        summary["model_max_sequence_length"] = model.max_seq_length

        embedding_temp = EMBEDDINGS_FILE.with_name(
            f".{EMBEDDINGS_FILE.name}.tmp"
        )
        mapping_temp = MAPPING_FILE.with_name(f".{MAPPING_FILE.name}.tmp")
        temporary_paths.extend((embedding_temp, mapping_temp))
        embeddings = np.lib.format.open_memmap(
            embedding_temp,
            mode="w+",
            dtype=np.float32,
            shape=(len(records), dimension),
        )
        with mapping_temp.open("w", encoding="utf-8", newline="\n") as mapping_file:
            for start in range(0, len(records), batch_size):
                batch = records[start : start + batch_size]
                vectors, windowed_count, window_count = encode_record_batch(
                    batch, model, batch_size
                )
                if vectors.shape != (len(batch), dimension):
                    raise ValueError(
                        f"Unexpected vector shape {vectors.shape} for batch "
                        f"starting at record {start}."
                    )
                embeddings[start : start + len(batch)] = vectors
                summary["windowed_record_count"] += windowed_count
                summary["encoded_window_count"] += window_count
                for record in batch:
                    mapping_file.write(
                        json.dumps(make_mapping(record), ensure_ascii=False) + "\n"
                    )
        embeddings.flush()
        del embeddings

        os.replace(embedding_temp, EMBEDDINGS_FILE)
        os.replace(mapping_temp, MAPPING_FILE)

        validation = validate_outputs(records, dimension)
        summary["validation"] = validation
        if validation["issues"]:
            summary["failures"].extend(validation["issues"])
        summary["processing_time_seconds"] = round(
            time.perf_counter() - started_at, 3
        )
        write_summary(summary)
        print_summary(summary)
        return 1 if summary["failures"] else 0
    except Exception as error:
        summary["failures"].append(
            {
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
        )
        summary["processing_time_seconds"] = round(
            time.perf_counter() - started_at, 3
        )
        try:
            write_summary(summary)
        except OSError as summary_error:
            print(f"Could not write failure summary: {summary_error}", file=sys.stderr)
        print(f"Embedding generation failed: {error}", file=sys.stderr)
        print(f"Failure summary: {SUMMARY_FILE}", file=sys.stderr)
        return 1
    finally:
        for path in temporary_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def validate_outputs(
    input_records: list[dict[str, Any]], expected_dimension: int
) -> dict[str, Any]:
    issues: list[str] = []
    try:
        embeddings = np.load(EMBEDDINGS_FILE, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as error:
        return {"issues": [f"Embedding array is unreadable: {error}"]}

    mapping_records: list[dict[str, Any]] = []
    mapping_errors: list[str] = []
    try:
        with MAPPING_FILE.open("r", encoding="utf-8") as mapping_file:
            for line_number, line in enumerate(mapping_file, start=1):
                try:
                    mapping = json.loads(line)
                except json.JSONDecodeError as error:
                    mapping_errors.append(
                        f"Mapping line {line_number} is invalid JSON: {error}"
                    )
                    continue
                if not isinstance(mapping, dict):
                    mapping_errors.append(
                        f"Mapping line {line_number} is not an object."
                    )
                    continue
                mapping_records.append(mapping)
    except OSError as error:
        mapping_errors.append(f"Mapping file is unreadable: {error}")

    if mapping_errors:
        issues.extend(mapping_errors)
    if embeddings.ndim != 2 or embeddings.shape[1] != expected_dimension:
        issues.append(
            f"Unexpected embedding shape {embeddings.shape}; expected "
            f"(records, {expected_dimension})."
        )
    if embeddings.shape[0] != len(input_records):
        issues.append(
            f"Embedding count {embeddings.shape[0]} does not match input "
            f"count {len(input_records)}."
        )
    if len(mapping_records) != len(input_records):
        issues.append(
            f"Mapping count {len(mapping_records)} does not match input "
            f"count {len(input_records)}."
        )

    mapping_ids = [
        mapping.get("unified_chunk_id") for mapping in mapping_records
    ]
    if len(mapping_ids) != len(set(mapping_ids)):
        issues.append("Mapping unified chunk IDs are not unique.")
    input_ids = [record["unified_chunk_id"] for record in input_records]
    if mapping_ids != input_ids:
        issues.append("Mapping IDs/order do not exactly match the input records.")
    if len(mapping_records) == len(input_records) and not mapping_errors:
        for index, (mapping, source_record) in enumerate(
            zip(mapping_records, input_records), start=1
        ):
            if mapping != make_mapping(source_record):
                issues.append(
                    f"Mapping metadata does not match input record {index}."
                )
                break
    if embeddings.shape[0] == len(input_records) and embeddings.ndim == 2:
        for start in range(0, embeddings.shape[0], 256):
            values = np.asarray(embeddings[start : start + 256])
            if not np.isfinite(values).all():
                issues.append(
                    f"Embedding values contain NaN or infinity near row {start}."
                )
                break
            norms = np.linalg.norm(values, axis=1)
            if not np.allclose(norms, 1.0, rtol=1e-4, atol=1e-4):
                issues.append(
                    f"Embedding rows are not L2-normalized near row {start}."
                )
                break

    return {
        "embedding_file_readable": True,
        "mapping_file_readable": not mapping_errors,
        "input_records": len(input_records),
        "embedding_rows": int(embeddings.shape[0]),
        "mapping_records": len(mapping_records),
        "embedding_shape": list(embeddings.shape),
        "embedding_dtype": str(embeddings.dtype),
        "mapping_ids_unique": len(mapping_ids) == len(set(mapping_ids)),
        "mapping_ids_match_input_order": mapping_ids == input_ids,
        "all_values_finite": not any(
            "NaN or infinity" in issue for issue in issues
        ),
        "all_vectors_l2_normalized": not any(
            "not L2-normalized" in issue for issue in issues
        ),
        "issues": issues,
    }


def print_summary(summary: dict[str, Any]) -> None:
    validation = summary["validation"]
    print("Embedding generation summary")
    print(f"Model: {summary['model_name']}")
    print(f"Resolved revision: {summary['resolved_revision'] or 'unavailable'}")
    print(f"Embedding dimension: {summary['embedding_dimension']}")
    print(f"Records: {summary['record_count']}")
    print(f"Device: {summary['device']} ({summary['device_selection']})")
    print(f"Batch size: {summary['batch_size']}")
    print(f"Long records windowed: {summary['windowed_record_count']}")
    print(f"Encoded text windows: {summary['encoded_window_count']}")
    print(f"Normalization: {summary['normalization_method']}")
    print(f"Processing time: {summary['processing_time_seconds']} seconds")
    print(f"Embedding shape: {validation.get('embedding_shape')}")
    print(f"Mapping records: {validation.get('mapping_records')}")
    print(f"Validation issues: {len(validation.get('issues', []))}")
    for issue in validation.get("issues", []):
        print(f"  WARNING: {issue}")
    print(f"Embeddings: {EMBEDDINGS_FILE}")
    print(f"Mapping: {MAPPING_FILE}")
    print(f"Summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    raise SystemExit(main())
