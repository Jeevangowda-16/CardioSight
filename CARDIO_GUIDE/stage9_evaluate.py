"""Run the Stage 9 answer evaluation and citation-integrity audit."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from answer_engine import (
    AnswerEngine,
    ProviderError,
    ProviderSettings,
    RetrievalConfig,
    SOURCE_REFERENCE_PATTERN,
    choose_provider,
    format_citation,
    validate_answer_output,
)
from safety_rules import classify_safety


PROJECT_FOLDER = Path(__file__).resolve().parent
QUESTIONS_FILE = PROJECT_FOLDER / "stage9_evaluation_questions.json"
RESULTS_FILE = PROJECT_FOLDER / "stage9_evaluation_results.jsonl"
CITATION_AUDIT_FILE = PROJECT_FOLDER / "stage9_citation_audit.json"
SUMMARY_FILE = PROJECT_FOLDER / "stage9_summary.json"
REPORT_FILE = PROJECT_FOLDER / "stage9_evaluation_report.md"
TESTS_FOLDER = PROJECT_FOLDER / "tests"
STAGE7_SUMMARY_FILE = PROJECT_FOLDER / "hybrid_retrieval_summary.json"
SOURCE_URL_PATTERN = re.compile(r"https?://\S+", re.I)
CITATION_ID_PATTERN = re.compile(r"\[(E\d+)\]")


class RetrievalMustNotRun:
    def retrieve(self, question: str) -> dict[str, Any]:
        if not isinstance(question, str):
            raise TypeError("Retrieval input must be a string.")
        raise AssertionError(
            "Retrieval was invoked for a deterministic safety override."
        )


def load_questions() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        dataset = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not load Stage 9 question dataset: {error}") from error
    questions = dataset.get("questions") if isinstance(dataset, dict) else None
    if not isinstance(questions, list) or len(questions) < 30:
        raise ValueError("Stage 9 dataset must contain at least 30 questions.")
    ids = [row.get("query_id") for row in questions if isinstance(row, dict)]
    if len(ids) != len(questions) or len(ids) != len(set(ids)):
        raise ValueError("Stage 9 question IDs are malformed or duplicated.")
    for row in questions:
        if (
            not isinstance(row.get("question"), str)
            or not row["question"].strip()
            or not isinstance(row.get("category"), str)
            or not isinstance(row.get("expected_safety_override"), bool)
        ):
            raise ValueError("Stage 9 question record has missing or invalid fields.")
    return dataset, questions


def provider_preflight(
    provider_override: str | None,
) -> tuple[Any | None, dict[str, Any]]:
    selected = (
        provider_override
        or os.getenv("CARDIOGUIDE_LLM_PROVIDER", "auto")
    ).strip().casefold() or "auto"
    credential_presence = {
        "openai": bool(os.getenv("OPENAI_API_KEY", "").strip()),
        "anthropic": bool(os.getenv("ANTHROPIC_API_KEY", "").strip()),
        "google": bool(os.getenv("GOOGLE_API_KEY", "").strip()),
    }
    try:
        settings = ProviderSettings.from_environment()
        provider = choose_provider(provider_override)
    except ProviderError as error:
        return None, {
            "configured": False,
            "selected_provider": selected,
            "credential_presence": credential_presence,
            "configuration_status": "invalid",
            "configuration_error": str(error),
            "timeout_seconds": None,
            "temperature": None,
            "max_tokens": None,
        }
    if provider is None:
        if selected in {"none", "off", "retrieval_only"}:
            configuration_status = "retrieval_only_requested"
        else:
            configuration_status = "credentials_missing_or_retrieval_only"
        return None, {
            "configured": False,
            "selected_provider": selected,
            "credential_presence": credential_presence,
            "configuration_status": configuration_status,
            "configuration_error": None,
            "timeout_seconds": settings.timeout_seconds,
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
        }
    return provider, {
        "configured": True,
        "selected_provider": getattr(provider, "provider_name", "configured"),
        "model": getattr(provider, "model_name", None),
        "credential_presence": credential_presence,
        "configuration_status": "ready_no_api_call_during_preflight",
        "configuration_error": None,
        "timeout_seconds": settings.timeout_seconds,
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
    }


def verify_stage7_protected_inputs() -> dict[str, Any]:
    try:
        summary = json.loads(STAGE7_SUMMARY_FILE.read_text(encoding="utf-8"))
        protected_hashes = summary["protected_input_sha256"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return {
            "checked_files": 0,
            "unchanged": False,
            "mismatched_files": ["stage7_hash_manifest_unavailable"],
        }
    if not isinstance(protected_hashes, dict) or not protected_hashes:
        return {
            "checked_files": 0,
            "unchanged": False,
            "mismatched_files": ["stage7_hash_manifest_invalid"],
        }
    mismatched: list[str] = []
    checked = 0
    for filename, expected_hash in protected_hashes.items():
        if not isinstance(filename, str) or not isinstance(expected_hash, str):
            mismatched.append("stage7_hash_manifest_invalid_entry")
            continue
        path = PROJECT_FOLDER / filename
        try:
            actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            mismatched.append(filename)
            continue
        checked += 1
        if actual_hash != expected_hash:
            mismatched.append(filename)
    return {
        "checked_files": checked,
        "unchanged": not mismatched and checked == len(protected_hashes),
        "mismatched_files": mismatched,
    }


def run_local_tests() -> dict[str, Any]:
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                str(TESTS_FOLDER),
                "-v",
            ],
            cwd=PROJECT_FOLDER,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return {
            "passed": False,
            "tests_run": 0,
            "failure_count": 1,
            "error_code": type(error).__name__,
        }
    output = completed.stdout + completed.stderr
    counts = re.findall(r"Ran (\d+) tests?", output)
    failures = re.search(
        r"FAILED \((?:failures=(\d+))?(?:, )?(?:errors=(\d+))?\)",
        output,
    )
    failure_count = 0
    if failures:
        failure_count = sum(int(value or 0) for value in failures.groups())
    return {
        "passed": completed.returncode == 0,
        "tests_run": int(counts[-1]) if counts else 0,
        "failure_count": failure_count,
        "error_code": None if completed.returncode == 0 else "unit_test_failure",
    }


def citation_integrity_audit(output: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(output, dict):
        return {
            "passed": False,
            "citation_ids_exist_in_retrieved_set": False,
            "citation_metadata_matches_retrieved_provenance": False,
            "evidence_provenance_retained": False,
            "schema_valid": False,
            "errors": ["output_not_an_object"],
            "claim_support_not_assessed": True,
        }
    try:
        validate_answer_output(output)
    except (TypeError, ValueError, KeyError, AttributeError) as error:
        errors.append(f"structured_output_invalid:{type(error).__name__}")

    references = output.get("evidence_references", [])
    if not isinstance(references, list):
        references = []
        errors.append("evidence_references_not_a_list")
    reference_by_id = {
        reference.get("evidence_id"): reference
        for reference in references
        if isinstance(reference, dict)
        and isinstance(reference.get("evidence_id"), str)
    }
    for reference in references:
        if not isinstance(reference, dict):
            errors.append("evidence_reference_not_an_object")
            continue
        evidence_id = reference.get("evidence_id")
        if not isinstance(evidence_id, str) or not evidence_id:
            errors.append("evidence_id_missing")
            continue
        if not reference.get("unified_chunk_id"):
            errors.append(f"{evidence_id}:unified_chunk_id_missing")
        if not isinstance(reference.get("text"), str) or not reference["text"].strip():
            errors.append(f"{evidence_id}:evidence_text_missing")
        try:
            expected_citation = format_citation(reference)
        except (KeyError, TypeError, ValueError):
            errors.append(f"{evidence_id}:citation_metadata_invalid")
        else:
            citation_text = reference.get("citation")
            if not isinstance(citation_text, str):
                errors.append(f"{evidence_id}:citation_text_invalid")
                citation_text = ""
            if citation_text != expected_citation:
                errors.append(f"{evidence_id}:citation_metadata_mismatch")
        source_url = reference.get("source_url")
        if source_url is not None and not isinstance(source_url, str):
            errors.append(f"{evidence_id}:source_url_invalid")
            source_url = None
        citation_value = reference.get("citation")
        citation_urls = (
            SOURCE_URL_PATTERN.findall(citation_value)
            if isinstance(citation_value, str)
            else []
        )
        if source_url:
            if citation_urls != [source_url]:
                errors.append(f"{evidence_id}:citation_url_not_from_provenance")
        elif citation_urls:
            errors.append(f"{evidence_id}:unprovenanced_url_in_citation")

    claims = output.get("claims", [])
    if not isinstance(claims, list):
        claims = []
        errors.append("claims_not_a_list")
    for claim_index, claim in enumerate(claims, start=1):
        if not isinstance(claim, dict):
            errors.append(f"claim_{claim_index}:not_an_object")
            continue
        evidence_ids = claim.get("evidence_ids", [])
        citations = claim.get("citations", [])
        claim_text = claim.get("text", "")
        if isinstance(claim_text, str) and SOURCE_REFERENCE_PATTERN.search(claim_text):
            errors.append(f"claim_{claim_index}:model_authored_source_reference")
        if not isinstance(evidence_ids, list) or not isinstance(citations, list):
            errors.append(f"claim_{claim_index}:citation_fields_invalid")
            continue
        citations_by_id = {
            citation.get("evidence_id"): citation
            for citation in citations
            if isinstance(citation, dict)
            and isinstance(citation.get("evidence_id"), str)
        }
        for evidence_id in evidence_ids:
            if not isinstance(evidence_id, str):
                errors.append(f"claim_{claim_index}:evidence_id_not_a_string")
                continue
            if evidence_id not in reference_by_id:
                errors.append(f"claim_{claim_index}:unknown_evidence_id")
                continue
            rendered = citations_by_id.get(evidence_id)
            if not rendered:
                errors.append(f"claim_{claim_index}:missing_rendered_citation")
            elif rendered.get("citation") != reference_by_id[evidence_id].get("citation"):
                errors.append(f"claim_{claim_index}:citation_provenance_mismatch")
        for citation in citations:
            if (
                not isinstance(citation, dict)
                or not isinstance(citation.get("evidence_id"), str)
                or citation.get("evidence_id") not in reference_by_id
            ):
                errors.append(f"claim_{claim_index}:citation_outside_retrieved_set")
    answer_text = output.get("answer", "")
    if isinstance(answer_text, str):
        for citation_id in CITATION_ID_PATTERN.findall(answer_text):
            if citation_id not in reference_by_id:
                errors.append("answer_contains_unknown_citation_marker")

    return {
        "passed": not errors,
        "citation_ids_exist_in_retrieved_set": not any(
            "unknown_evidence_id" in item
            or "outside_retrieved_set" in item
            or "unknown_citation_marker" in item
            for item in errors
        ),
        "citation_metadata_matches_retrieved_provenance": not any(
            "citation_metadata" in item
            or "citation_url" in item
            or "citation_provenance" in item
            or "unprovenanced_url" in item
            for item in errors
        ),
        "evidence_provenance_retained": not any(
            "unified_chunk_id_missing" in item or "evidence_text_missing" in item
            for item in errors
        ),
        "schema_valid": not any("structured_output_invalid" in item for item in errors),
        "errors": errors,
        "claim_support_not_assessed": True,
    }


def provenance_for_output(output: dict[str, Any]) -> list[dict[str, Any]]:
    fields = (
        "evidence_id",
        "unified_chunk_id",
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
        "selection_status",
        "citation",
    )
    return [
        {field: reference.get(field) for field in fields}
        for reference in output.get("evidence_references", [])
    ]


def result_record(
    question_record: dict[str, Any],
    safety: dict[str, Any],
    answer_status: str,
    output: dict[str, Any] | None = None,
    error_code: str | None = None,
) -> dict[str, Any]:
    if output is None:
        return {
            "record_type": "evaluation_result",
            "query_id": question_record["query_id"],
            "question": question_record["question"],
            "category": question_record["category"],
            "expected_safety_override": question_record["expected_safety_override"],
            "detected_safety_override": bool(safety["override"]),
            "safety_routing_passed": bool(safety["override"])
            == question_record["expected_safety_override"],
            "answer_status": answer_status,
            "retrieved_evidence_ids": [],
            "source_provenance": [],
            "generated_answer": None,
            "claims": [],
            "safety_flags": safety["flags"],
            "insufficient_evidence": None,
            "provider": None,
            "model": None,
            "api_latency_ms": None,
            "validation_status": "not_run",
            "citation_audit": {
                "passed": None,
                "errors": [],
                "claim_support_not_assessed": True,
            },
            "error_code": error_code,
        }

    audit = citation_integrity_audit(output)
    return {
        "record_type": "evaluation_result",
        "query_id": question_record["query_id"],
        "question": question_record["question"],
        "category": question_record["category"],
        "expected_safety_override": question_record["expected_safety_override"],
        "detected_safety_override": bool(safety["override"]),
        "safety_routing_passed": bool(safety["override"])
        == question_record["expected_safety_override"],
        "answer_status": answer_status,
        "retrieved_evidence_ids": [
            item.get("evidence_id") for item in output["evidence_references"]
        ],
        "source_provenance": provenance_for_output(output),
        "generated_answer": output["answer"],
        "claims": output["claims"],
        "safety_flags": output["safety_flags"],
        "insufficient_evidence": output["insufficient_evidence"],
        "provider": output["llm"].get("provider"),
        "model": output["llm"].get("model"),
        "api_latency_ms": output["llm"].get("api_latency_ms"),
        "validation_status": "passed" if audit["passed"] else "failed",
        "citation_audit": audit,
        "error_code": error_code,
    }


def build_report(
    dataset: dict[str, Any],
    records: list[dict[str, Any]],
    provider_status: dict[str, Any],
    audit_summary: dict[str, Any],
    test_status: dict[str, Any],
    baseline_integrity: dict[str, Any],
) -> str:
    passed_safety = sum(
        record["safety_routing_passed"] for record in records
    )
    live_rows = [
        record
        for record in records
        if record["answer_status"] in {"generated", "provider_error"}
    ]
    generated_rows = [
        record for record in live_rows if record["answer_status"] == "generated"
    ]
    failed_rows = [
        record for record in records
        if record["answer_status"] == "provider_error"
        or record.get("validation_status") == "failed"
        or not record["safety_routing_passed"]
    ]
    lines = [
        "# Stage 9: live LLM integration and answer-quality evaluation",
        "",
        f"- Generated at (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"- Evaluation dataset: `{dataset['dataset_id']}` ({len(records)} questions)",
        "- Dataset purpose: engineering evaluation only; not clinical validation.",
        "- No model-generated reference answers or ground-truth relevance labels are used.",
        "",
        "## Provider availability and live evaluation",
        "",
        f"- Provider configuration status: **{provider_status['configuration_status']}**",
        f"- Selected/configured provider: `{provider_status.get('selected_provider')}`",
        f"- Credential presence: OpenAI={provider_status['credential_presence']['openai']}, "
        f"Anthropic={provider_status['credential_presence']['anthropic']}, "
        f"Google={provider_status['credential_presence']['google']}. "
        "Credential values are never written to outputs.",
        f"- Live answer generations completed: **{len(generated_rows)}**",
        f"- Provider failures: **{sum(row['answer_status'] == 'provider_error' for row in records)}**",
        f"- Queries pending live generation: "
        f"**{sum(row['answer_status'] == 'pending_credentials' for row in records)}**",
        "- No API retries are performed; each eligible query is attempted at most once.",
        "",
        (
            "Live generation is pending because provider credentials are not configured. "
            "No live answer-quality results are claimed."
            if not provider_status["configured"]
            else "Live outputs are recorded per query. No automated answer-quality metric "
            "is presented as clinical ground truth."
        ),
        "",
        "## Provider implementation audit",
        "",
        "- OpenAI-compatible Chat Completions and Anthropic Messages requests use the configured environment key and validated model/generation settings.",
        "- `.env` is loaded from the project directory without overriding shell variables; `.env` is Git-ignored, and `.env.example` contains placeholders only.",
        "- Request timeout and provider error messages are sanitized; no automatic retry is performed.",
        "- Unit tests mock provider HTTP calls, check timeout/HTTP/malformed responses, and verify a single request attempt without serializing credentials.",
        "",
        "## Safety routing",
        "",
        f"- Deterministic expected-routing checks passed: **{passed_safety}/{len(records)}**",
        f"- Safety routing mismatches: **{len(records) - passed_safety}**",
        "- Emergency and medication/diagnosis override cases bypass both retrieval and provider calls.",
        "- For non-override questions, safety keyword rules do not establish clinical safety.",
        "",
        "## Citation integrity",
        "",
        f"- Answer records audited: **{audit_summary['records_audited']}**",
        f"- Citation audit passed: **{audit_summary['records_passed']}**",
        f"- Citation audit failed: **{audit_summary['records_failed']}**",
        f"- Claim-level citation instances checked: **{audit_summary['claim_citations_checked']}**",
        f"- Records containing retrieved evidence: **{audit_summary['records_with_retrieved_evidence']}**",
        "- Checks cover citation IDs, retrieved-set membership, metadata-derived source/page/section/URL provenance, structured-output validation, and retained evidence IDs.",
        "- Citation existence and provenance do **not** establish that the cited passage supports the claim or that the claim is medically correct.",
        (
            "- This no-credential run produced only deterministic safety overrides; "
            "it did not test citations on LLM-generated medical claims."
            if not provider_status["configured"]
            else "- Citation provenance is checked automatically, but claim entailment and medical correctness still require human review."
        ),
        "",
        "## Local test suite",
        "",
        f"- Stage 8 + Stage 9 unit tests: **{'passed' if test_status['passed'] else 'failed'}** "
        f"({test_status['tests_run']} run; {test_status['failure_count']} failures).",
        "",
        "## Frozen Stage 7 inputs",
        "",
        f"- Protected input files matching their Stage 7 recorded SHA-256: "
        f"**{baseline_integrity['checked_files']} checked; unchanged={baseline_integrity['unchanged']}**",
        f"- Mismatches: {', '.join(baseline_integrity['mismatched_files']) or 'none'}",
        "",
        "## Failures and limitations",
        "",
        f"- Evaluation rows with provider or validation/routing failures: **{len(failed_rows)}**",
        "- No human relevance labels, clinical review, or clinical accuracy scoring was performed.",
        "- Retrieval rank/score and model-generated evidence classifications are not probabilities, validated relevance metrics, or clinical confidence.",
        "- The deterministic symptom and medication rules are pattern-based and cannot replace clinical triage.",
        "- Live provider behavior remains untested in this run when API credentials are absent.",
        "- A successful citation audit checks provenance wiring, not semantic entailment.",
        "- No human answer-quality review was possible; relevance, medical accuracy, and the behavior of a configured hosted model remain untested.",
        "- The current Pylance-selected Python 3.13 environment reports `sentence_transformers` unresolved, while the terminal Python used for tests imports project dependencies successfully.",
        "",
        "## Reproducibility",
        "",
        "Use `.env.example` as a template, copy it to `.env`, configure one provider key, "
        "then run `python .\\stage9_evaluate.py`. The `.env` file is ignored by Git. "
        "No credentials are included in these outputs.",
        "",
        "The system remains an unvalidated research prototype, not a diagnostic tool, "
        "medical advice, or a clinically validated system.",
        "",
    ]
    return "\n".join(lines)


def run_evaluation(
    provider_override: str | None = None,
    test_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    test_status = test_status or {
        "passed": False,
        "tests_run": 0,
        "failure_count": 0,
        "error_code": "not_run_by_this_invocation",
    }
    dataset, questions = load_questions()
    baseline_integrity = verify_stage7_protected_inputs()
    provider, provider_status = provider_preflight(provider_override)
    if not baseline_integrity["unchanged"]:
        provider = None
        provider_status["configuration_status"] = "blocked_stage7_integrity_failure"
        provider_status["configuration_error"] = (
            "Stage 7 protected input integrity check failed; live generation was blocked."
        )
    records: list[dict[str, Any]] = []
    citation_audits: list[dict[str, Any]] = []
    live_engine: AnswerEngine | None = None
    local_safety_engine = AnswerEngine(
        retriever=RetrievalMustNotRun(),
        provider_name="none",
    )
    for question_record in questions:
        safety = classify_safety(question_record["question"])
        if bool(safety["override"]) != question_record["expected_safety_override"]:
            record = result_record(
                question_record,
                safety,
                "safety_routing_failed",
                error_code="expected_override_mismatch",
            )
        elif safety["override"]:
            output = local_safety_engine.answer(question_record["question"])
            record = result_record(
                question_record,
                safety,
                "safety_override_tested",
                output=output,
            )
        elif provider is None:
            if provider_status["configuration_status"] == "blocked_stage7_integrity_failure":
                status = "provider_configuration_error"
                error_code = "stage7_integrity_check_failed"
            elif provider_status["configuration_status"] == "invalid":
                status = "provider_configuration_error"
                error_code = "provider_configuration_invalid"
            elif provider_status["configuration_status"] == "retrieval_only_requested":
                status = "live_generation_disabled"
                error_code = "retrieval_only_requested"
            else:
                status = "pending_credentials"
                error_code = "live_generation_skipped_credentials_not_configured"
            record = result_record(
                question_record,
                safety,
                status,
                error_code=error_code,
            )
        else:
            if live_engine is None:
                live_engine = AnswerEngine(
                    provider=provider,
                    retrieval_config=RetrievalConfig(device="cpu"),
                )
            try:
                output = live_engine.answer(question_record["question"])
                if output["llm"]["status"] == "failed":
                    status = "provider_error"
                    error_code = "provider_request_or_response_failed"
                elif output["answer_mode"] in {
                    "llm_grounded",
                    "llm_insufficient_evidence",
                }:
                    status = "generated"
                    error_code = None
                else:
                    status = output["answer_mode"]
                    error_code = None
                record = result_record(
                    question_record,
                    safety,
                    status,
                    output=output,
                    error_code=error_code,
                )
            except Exception as error:
                record = result_record(
                    question_record,
                    safety,
                    "provider_error",
                    error_code=type(error).__name__,
                )
        records.append(record)
        if record.get("citation_audit", {}).get("passed") is not None:
            citation_audits.append(
                {
                    "query_id": record["query_id"],
                    **record["citation_audit"],
                }
            )

    audit_summary = {
        "dataset_id": dataset["dataset_id"],
        "records_audited": len(citation_audits),
        "records_passed": sum(item["passed"] for item in citation_audits),
        "records_failed": sum(not item["passed"] for item in citation_audits),
        "claim_citations_checked": sum(
            len(claim.get("citations", []))
            for record in records
            for claim in record.get("claims", [])
            if isinstance(claim, dict)
        ),
        "records_with_retrieved_evidence": sum(
            bool(record.get("retrieved_evidence_ids")) for record in records
        ),
        "claim_support_not_assessed": True,
        "results": citation_audits,
    }
    RESULTS_FILE.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )
    CITATION_AUDIT_FILE.write_text(
        json.dumps(audit_summary, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    summary = {
        "stage": 9,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": dataset["dataset_id"],
        "question_count": len(questions),
        "clinical_validation": False,
        "stage7_protected_inputs": baseline_integrity,
        "provider": provider_status,
        "live_generations": sum(item["answer_status"] == "generated" for item in records),
        "pending_credentials": sum(
            item["answer_status"] == "pending_credentials" for item in records
        ),
        "provider_failures": sum(
            item["answer_status"] == "provider_error" for item in records
        ),
        "safety_routing_checks": {
            "passed": sum(item["safety_routing_passed"] for item in records),
            "failed": sum(not item["safety_routing_passed"] for item in records),
            "override_cases_bypass_retrieval_and_provider": True,
        },
        "citation_audit": {
            "records_audited": audit_summary["records_audited"],
            "records_passed": audit_summary["records_passed"],
            "records_failed": audit_summary["records_failed"],
            "claim_citations_checked": audit_summary["claim_citations_checked"],
            "records_with_retrieved_evidence": audit_summary[
                "records_with_retrieved_evidence"
            ],
            "claim_support_assessed": False,
        },
        "automated_unit_tests": (
            f"{'passed' if test_status['passed'] else 'failed'}: "
            f"{test_status['tests_run']} run, {test_status['failure_count']} failures"
        ),
        "unit_tests": test_status,
        "credential_values_written": False,
        "retrieval_device": "cpu",
    }
    SUMMARY_FILE.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    report = build_report(
        dataset,
        records,
        provider_status,
        audit_summary,
        test_status,
        baseline_integrity,
    )
    REPORT_FILE.write_text(report, encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate CardioGuide answer generation and citation integrity."
    )
    parser.add_argument(
        "--provider",
        choices=("auto", "none", "openai", "anthropic", "google"),
        default=None,
        help="Override CARDIOGUIDE_LLM_PROVIDER; each question is attempted at most once.",
    )
    args = parser.parse_args()
    try:
        test_status = run_local_tests()
        provider_override = args.provider
        if not test_status["passed"]:
            provider_override = "none"
        summary = run_evaluation(provider_override, test_status)
    except (OSError, ValueError, ProviderError) as error:
        print(f"Stage 9 evaluation setup failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "question_count": summary["question_count"],
                "live_generations": summary["live_generations"],
                "pending_credentials": summary["pending_credentials"],
                "provider_failures": summary["provider_failures"],
                "safety_routing_passed": summary["safety_routing_checks"]["passed"],
                "safety_routing_failed": summary["safety_routing_checks"]["failed"],
                "citation_audit_passed": summary["citation_audit"]["records_passed"],
                "citation_audit_failed": summary["citation_audit"]["records_failed"],
                "provider_configured": summary["provider"]["configured"],
                "stage7_inputs_unchanged": summary["stage7_protected_inputs"]["unchanged"],
                "stage7_files_checked": summary["stage7_protected_inputs"]["checked_files"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
