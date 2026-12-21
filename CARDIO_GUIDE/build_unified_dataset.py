"""Combine PDF and DailyMed chunks without changing their evidence text."""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_FOLDER = Path(__file__).resolve().parent
PDF_INPUT = PROJECT_FOLDER / "cardiac_pdf_chunks.jsonl"
DAILYMED_INPUT = PROJECT_FOLDER / "dailymed_chunks.jsonl"
OUTPUT_FILE = PROJECT_FOLDER / "unified_evidence.jsonl"
SUMMARY_FILE = PROJECT_FOLDER / "unified_evidence_summary.json"

PDF_SOURCE_TYPE = "guideline_pdf"
DAILYMED_SOURCE_TYPE = "drug_label"


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read valid JSON objects and report malformed lines without aborting."""
    records: list[dict[str, Any]] = []
    malformed: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as input_file:
            for line_number, line in enumerate(input_file, start=1):
                if not line.strip():
                    malformed.append(
                        {"line": line_number, "error": "Blank line is not a JSON record."}
                    )
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as error:
                    malformed.append(
                        {"line": line_number, "error": f"Invalid JSON: {error}"}
                    )
                    continue
                if not isinstance(value, dict):
                    malformed.append(
                        {"line": line_number, "error": "Record must be a JSON object."}
                    )
                    continue
                records.append(value)
    except OSError as error:
        malformed.append({"line": None, "error": f"Could not read {path.name}: {error}"})
    return records, malformed


def unified_id(source_type: str, original_id: str) -> str:
    digest = hashlib.sha256(
        f"{source_type}\0{original_id}".encode("utf-8")
    ).hexdigest()[:20]
    return f"{source_type}-{digest}"


def string_list(value: Any) -> list[str]:
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    return [str(item) for item in values if item is not None and str(item).strip()]


def map_pdf(record: dict[str, Any]) -> dict[str, Any]:
    original_id = str(record.get("chunk_id", "")).strip()
    source_name = record.get("source_pdf")
    pages = record.get("page_numbers")
    if not isinstance(pages, list):
        pages = []
    pages = [page for page in pages if isinstance(page, int) and not isinstance(page, bool)]
    return {
        "unified_chunk_id": unified_id(PDF_SOURCE_TYPE, original_id),
        "original_chunk_id": original_id,
        "source_type": PDF_SOURCE_TYPE,
        "source_document_name": source_name,
        "source_section": None,
        "text": record.get("text"),
        "page_numbers": pages,
        "start_page": record.get("start_page"),
        "end_page": record.get("end_page"),
        "generic_drug_names": [],
        "active_ingredients": [],
        "product_name": None,
        "set_id": None,
        "source_url": None,
        "label_status": None,
        "status_uncertainty": None,
        "selection_status": None,
        "review_flags": [],
        "ingredient_match": None,
        "section_category": None,
        "word_count": record.get("word_count"),
        "original_metadata": record,
    }


def map_dailymed(record: dict[str, Any]) -> dict[str, Any]:
    original_id = str(record.get("chunk_id", "")).strip()
    set_id = record.get("set_id")
    product_name = record.get("product_name")
    return {
        "unified_chunk_id": unified_id(DAILYMED_SOURCE_TYPE, original_id),
        "original_chunk_id": original_id,
        "source_type": DAILYMED_SOURCE_TYPE,
        "source_document_name": product_name or (
            f"DailyMed SPL {set_id}" if set_id else "DailyMed SPL"
        ),
        "source_section": record.get("section_heading"),
        "text": record.get("text"),
        "page_numbers": [],
        "start_page": None,
        "end_page": None,
        "generic_drug_names": string_list(record.get("generic_drug_name")),
        "active_ingredients": string_list(record.get("active_ingredients")),
        "product_name": product_name,
        "set_id": set_id,
        "source_url": record.get("source_url"),
        "label_status": record.get("label_status"),
        "status_uncertainty": record.get("status_uncertainty"),
        "selection_status": record.get("selection_status"),
        "review_flags": string_list(record.get("review_flags")),
        "ingredient_match": record.get("ingredient_match"),
        "section_category": record.get("section_category"),
        "word_count": record.get("word_count"),
        "original_metadata": record,
    }


def find_duplicate_groups(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Find only byte-for-byte identical text; retain every source record."""
    by_text: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        text = record.get("text")
        if isinstance(text, str) and text:
            by_text[text].append(record)
    groups = []
    for text, matches in by_text.items():
        if len(matches) > 1:
            groups.append(
                {
                    "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "records": [
                        {
                            "unified_chunk_id": item["unified_chunk_id"],
                            "source_type": item["source_type"],
                            "source_document_name": item["source_document_name"],
                            "original_chunk_id": item["original_chunk_id"],
                            "set_id": item["set_id"],
                        }
                        for item in matches
                    ],
                }
            )
    return groups


def validate_records(
    records: list[dict[str, Any]],
    malformed_inputs: dict[str, list[dict[str, Any]]],
    input_uncertain_set_ids: set[str],
) -> list[str]:
    issues: list[str] = []
    ids: set[str] = set()
    source_types = {PDF_SOURCE_TYPE, DAILYMED_SOURCE_TYPE}
    for index, record in enumerate(records, start=1):
        required = (
            "unified_chunk_id",
            "original_chunk_id",
            "source_type",
            "source_document_name",
            "source_section",
            "text",
            "page_numbers",
            "generic_drug_names",
            "product_name",
            "set_id",
            "source_url",
            "label_status",
            "status_uncertainty",
            "review_flags",
            "original_metadata",
        )
        missing = [field for field in required if field not in record]
        if missing:
            issues.append(f"Output record {index} is missing fields: {missing}")
            continue
        if record["source_type"] not in source_types:
            issues.append(f"Output record {index} has an invalid source type.")
        if not record["original_chunk_id"]:
            issues.append(f"Output record {index} has no original chunk ID.")
        if not isinstance(record["text"], str) or not record["text"].strip():
            issues.append(f"Output record {index} has empty or invalid evidence text.")
        if not record["source_document_name"]:
            issues.append(f"Output record {index} has no source document attribution.")
        if not isinstance(record["original_metadata"], dict):
            issues.append(f"Output record {index} has no original metadata object.")
        unified_chunk_id = record["unified_chunk_id"]
        if unified_chunk_id in ids:
            issues.append(f"Duplicate unified chunk ID: {unified_chunk_id}")
        ids.add(unified_chunk_id)

        if record["source_type"] == PDF_SOURCE_TYPE:
            metadata = record["original_metadata"]
            if record["original_chunk_id"] != str(metadata.get("chunk_id", "")):
                issues.append(f"PDF original chunk ID changed on output record {index}.")
            if (
                not metadata.get("source_pdf")
                or record["source_document_name"] != metadata.get("source_pdf")
                or not record["page_numbers"]
            ):
                issues.append(
                    f"PDF record {index} is missing source filename or page attribution."
                )
            original_pages = metadata.get("page_numbers")
            if (
                not isinstance(original_pages, list)
                or record["page_numbers"] != original_pages
                or record["start_page"] != metadata.get("start_page")
                or record["end_page"] != metadata.get("end_page")
            ):
                issues.append(f"PDF page attribution changed on output record {index}.")
            if record["text"] != metadata.get("text"):
                issues.append(f"PDF evidence text changed on output record {index}.")
        else:
            metadata = record["original_metadata"]
            if record["original_chunk_id"] != str(metadata.get("chunk_id", "")):
                issues.append(
                    f"DailyMed original chunk ID changed on output record {index}."
                )
            if not record["set_id"] or not record["source_url"]:
                issues.append(
                    f"DailyMed record {index} is missing its Set ID or source URL."
                )
            if record["generic_drug_names"] != string_list(
                metadata.get("generic_drug_name")
            ):
                issues.append(
                    f"DailyMed generic drug name changed on output record {index}."
                )
            if not record["generic_drug_names"]:
                issues.append(f"DailyMed record {index} is missing its generic drug name.")
            if (
                record["product_name"] != metadata.get("product_name")
                or record["active_ingredients"]
                != string_list(metadata.get("active_ingredients"))
                or record["source_section"] != metadata.get("section_heading")
                or record["source_document_name"]
                != (
                    metadata.get("product_name")
                    or f"DailyMed SPL {metadata.get('set_id')}"
                )
            ):
                issues.append(
                    f"DailyMed source metadata changed on output record {index}."
                )
            if record["text"] != metadata.get("text"):
                issues.append(f"DailyMed evidence text changed on output record {index}.")
            if record["label_status"] != metadata.get("label_status"):
                issues.append(f"DailyMed label status changed on output record {index}.")
            if record["status_uncertainty"] != metadata.get("status_uncertainty"):
                issues.append(
                    f"DailyMed status uncertainty changed on output record {index}."
                )
            if record["review_flags"] != string_list(metadata.get("review_flags")):
                issues.append(f"DailyMed review flags changed on output record {index}.")
            if (
                record["set_id"]
                and not str(record["source_url"]).endswith(
                    f"/{record['set_id']}.xml"
                )
            ):
                issues.append(f"DailyMed source URL does not match Set ID on record {index}.")
            generic_names = record["generic_drug_names"]
            ingredients = [item.casefold() for item in record["active_ingredients"]]
            flags = [item.casefold() for item in record["review_flags"]]
            product = str(record["product_name"] or "").casefold()
            if "sacubitril/valsartan" in [name.casefold() for name in generic_names]:
                if not (
                    any("sacubitril" in item for item in ingredients)
                    and any("valsartan" in item for item in ingredients)
                    and record["ingredient_match"] is True
                ):
                    issues.append(
                        f"Sacubitril/valsartan ingredients are not verified on record {index}."
                    )
            if (
                "lisinopril" in [name.casefold() for name in generic_names]
                and "hydrochlorothiazide" in product
            ):
                if not (
                    any("lisinopril" in item for item in ingredients)
                    and any("hydrochlorothiazide" in item for item in ingredients)
                    and any(
                        "not a standalone lisinopril label" in flag for flag in flags
                    )
                ):
                    issues.append(
                        f"Lisinopril combination identity/flag missing on record {index}."
                    )

    if malformed_inputs:
        for source_name, malformed in malformed_inputs.items():
            if malformed:
                issues.append(
                    f"{source_name} contains {len(malformed)} malformed input record(s)."
                )
    output_uncertain_set_ids = {
        str(record["set_id"])
        for record in records
        if record["source_type"] == DAILYMED_SOURCE_TYPE
        and record.get("status_uncertainty")
        and record.get("set_id")
    }
    if output_uncertain_set_ids != input_uncertain_set_ids:
        issues.append(
            "Unconfirmed DailyMed label set IDs were not all preserved: "
            f"input={len(input_uncertain_set_ids)}, output={len(output_uncertain_set_ids)}."
        )
    return issues


def main() -> int:
    pdf_records, pdf_malformed = read_jsonl(PDF_INPUT)
    dailymed_records, dailymed_malformed = read_jsonl(DAILYMED_INPUT)
    malformed_inputs = {
        PDF_INPUT.name: pdf_malformed,
        DAILYMED_INPUT.name: dailymed_malformed,
    }
    unified_records = [map_pdf(record) for record in pdf_records]
    unified_records.extend(map_dailymed(record) for record in dailymed_records)

    input_uncertain_set_ids = {
        str(record.get("set_id"))
        for record in dailymed_records
        if record.get("status_uncertainty") and record.get("set_id")
    }
    duplicate_groups = find_duplicate_groups(unified_records)
    validation_issues = validate_records(
        unified_records, malformed_inputs, input_uncertain_set_ids
    )
    output_errors: list[str] = []
    try:
        with OUTPUT_FILE.open("w", encoding="utf-8", newline="\n") as output_file:
            for record in unified_records:
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as error:
        output_errors.append(f"Could not write unified output: {error}")

    if not output_errors:
        output_records, output_malformed = read_jsonl(OUTPUT_FILE)
        if output_malformed:
            validation_issues.append(
                f"Generated output contains {len(output_malformed)} malformed JSONL record(s)."
            )
        if len(output_records) != len(unified_records):
            validation_issues.append(
                "Generated output record count does not match mapped input records."
            )
        validation_issues.extend(
            validate_records(output_records, {}, input_uncertain_set_ids)
        )

    source_counts = Counter(record["source_type"] for record in unified_records)
    pdf_documents = Counter(
        str(record["source_document_name"])
        for record in unified_records
        if record["source_type"] == PDF_SOURCE_TYPE
    )
    medication_counts: Counter[str] = Counter()
    uncertain_status_chunks = 0
    uncertain_set_ids: set[str] = set()
    label_status_counts: Counter[str] = Counter()
    for record in unified_records:
        if record["source_type"] != DAILYMED_SOURCE_TYPE:
            continue
        medication_counts.update(record["generic_drug_names"])
        label_status_counts.update([str(record["label_status"] or "missing")])
        if record["status_uncertainty"]:
            uncertain_status_chunks += 1
            if record["set_id"]:
                uncertain_set_ids.add(str(record["set_id"]))

    summary = {
        "inputs": {
            PDF_INPUT.name: {
                "valid_records": len(pdf_records),
                "malformed_records": pdf_malformed,
                "schema_fields": sorted(
                    {key for record in pdf_records for key in record}
                ),
            },
            DAILYMED_INPUT.name: {
                "valid_records": len(dailymed_records),
                "malformed_records": dailymed_malformed,
                "schema_fields": sorted(
                    {key for record in dailymed_records for key in record}
                ),
            },
        },
        "output": {
            "file": OUTPUT_FILE.name,
            "records": len(unified_records),
            "source_type_counts": dict(source_counts),
            "pdf_document_counts": dict(pdf_documents),
            "dailymed_chunk_counts_by_medication": dict(sorted(medication_counts.items())),
            "dailyMed_label_statuses": dict(sorted(label_status_counts.items())),
            "dailyMed_uncertain_status_chunks": uncertain_status_chunks,
            "dailyMed_uncertain_status_labels": len(uncertain_set_ids),
            "dailyMed_uncertain_set_ids": sorted(uncertain_set_ids),
        },
        "duplicates": {
            "exact_duplicate_text_groups": len(duplicate_groups),
            "removed_records": 0,
            "policy": "Exact text matches are reported; all records and provenance are retained.",
            "groups": duplicate_groups,
        },
        "validation": {
            "jsonl_output_valid": not output_errors
            and OUTPUT_FILE.exists()
            and not any("malformed JSONL" in issue for issue in validation_issues),
            "validation_issue_count": len(validation_issues) + len(output_errors),
            "issues": validation_issues + output_errors,
        },
    }
    try:
        SUMMARY_FILE.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as error:
        print(f"Could not write summary {SUMMARY_FILE}: {error}", file=sys.stderr)
        return 1

    print("Unified evidence dataset summary")
    print(f"PDF chunks read: {len(pdf_records)}")
    print(f"DailyMed chunks read: {len(dailymed_records)}")
    print(f"Unified records written: {len(unified_records)}")
    print(f"Source counts: {dict(source_counts)}")
    print(f"PDF document counts: {dict(pdf_documents)}")
    print(f"DailyMed uncertain labels preserved: {len(uncertain_set_ids)}")
    print(f"DailyMed chunks carrying status uncertainty: {uncertain_status_chunks}")
    print(f"Exact duplicate text groups: {len(duplicate_groups)}")
    print("Duplicate records removed: 0")
    print(
        "Malformed input records: "
        f"{len(pdf_malformed) + len(dailymed_malformed)}"
    )
    print(f"Validation issues: {len(validation_issues) + len(output_errors)}")
    for issue in validation_issues + output_errors:
        print(f"  WARNING: {issue}")
    print(f"Unified output: {OUTPUT_FILE}")
    print(f"Processing summary: {SUMMARY_FILE}")
    return 1 if validation_issues or output_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
