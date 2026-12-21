import io
import json
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from typing import Any
from unittest.mock import patch

from answer_engine import (
    AnswerEngine,
    ProviderError,
    RetrievalConfig,
    cli,
    make_evidence_prompt,
    make_evidence_references,
    system_prompt,
    validate_answer_output,
)


class FakeRetriever:
    def __init__(self, evidence: list[dict[str, Any]]) -> None:
        self.evidence = evidence
        self.calls = 0

    def retrieve(self, question: str) -> dict[str, Any]:
        self.calls += 1
        return {
            "evidence": self.evidence,
            "diagnostics": {"test_question": question, "scores_are_not_probabilities_or_relevance_labels": True},
        }


class FakeProvider:
    provider_name = "fake"
    model_name = "test-model"

    def __init__(self, response: dict[str, Any] | Exception) -> None:
        self.response = response
        self.calls = 0

    def generate(
        self, question: str, evidence: list[dict[str, Any]]
    ) -> dict[str, Any]:
        self.calls += 1
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def evidence(
    chunk_id: str = "chunk-1",
    source_type: str = "pdf",
    text: str = "The source passage discusses dietary sodium.",
) -> dict[str, Any]:
    return {
        "unified_chunk_id": chunk_id,
        "original_chunk_id": "original-" + chunk_id,
        "source_type": source_type,
        "source_document_name": "Cardiac nutrition guidance.pdf",
        "source_section": "Dietary recommendations",
        "page_numbers": [4],
        "generic_drug_names": None,
        "active_ingredients": None,
        "product_name": None,
        "set_id": None,
        "source_url": None,
        "label_status": None,
        "status_uncertainty": None,
        "selection_status": None,
        "review_flags": None,
        "faiss_rank": 1,
        "faiss_score": 0.81,
        "bm25_rank": 2,
        "bm25_score": 3.2,
        "rrf_score": 0.032,
        "cross_encoder_score": 2.4,
        "cross_encoder_window_count": 1,
        "final_rank": 1,
        "evidence_text": text,
    }


def provider_response(
    evidence_ids: list[str] | None = None,
    relationship: str = "supports",
) -> dict[str, Any]:
    ids = evidence_ids or ["E1"]
    return {
        "claims": [
            {
                "text": "The retrieved passage discusses dietary sodium.",
                "evidence_ids": ids,
                "type": "direct",
            }
        ],
        "evidence_assessments": [
            {
                "evidence_id": evidence_id,
                "relationship": relationship,
                "reason": "The passage addresses the topic.",
            }
            for evidence_id in ids
        ],
        "insufficient_evidence": False,
        "insufficient_evidence_reason": "",
    }


class AnswerEngineTests(unittest.TestCase):
    def test_evidence_prompt_uses_reference_text_and_provenance(self) -> None:
        source = evidence(text="Retrieved local evidence about sodium intake.")
        source["source_url"] = "https://example.test/guidance"
        references = make_evidence_references([source])

        prompt = make_evidence_prompt(
            "What does the source say about sodium?", references
        )
        self.assertEqual(prompt.count("Retrieved local evidence about sodium intake."), 1)
        self.assertEqual(prompt.count("What does the source say about sodium?"), 1)
        evidence_json = prompt.split(
            "Retrieved evidence:\n", 1
        )[1]
        prompt_evidence = json.loads(evidence_json)

        self.assertEqual(prompt_evidence["evidence_id"], "E1")
        self.assertEqual(
            prompt_evidence["text"],
            "Retrieved local evidence about sodium intake.",
        )
        self.assertEqual(
            prompt_evidence["source_title"],
            "Cardiac nutrition guidance.pdf",
        )
        self.assertEqual(prompt_evidence["source_section"], "Dietary recommendations")
        self.assertEqual(prompt_evidence["page_numbers"], [4])
        self.assertNotIn("source_url", prompt_evidence)
        self.assertNotIn("source_type", prompt_evidence)
        self.assertNotIn("faiss_score", prompt_evidence)
        self.assertNotIn("review_flags", prompt_evidence)
        self.assertEqual(
            prompt_evidence["source_title"], "Cardiac nutrition guidance.pdf"
        )

    def test_short_answer_policy_is_concise_without_duplication(self) -> None:
        prompt = system_prompt()
        self.assertIn("100–180 words", prompt)
        self.assertIn("3–5 bullets", prompt)
        self.assertIn("Keep evidence-assessment reasons to a brief phrase.", prompt)
        self.assertIn("Use more detail when safety or complexity requires it.", prompt)
        self.assertNotIn("Scores are not probabilities", prompt)
        self.assertNotIn("Return the required JSON", prompt)

    def test_dailymed_prompt_retains_only_relevant_label_context(self) -> None:
        label = evidence(
            source_type="drug_label",
            text="The full retrieved label passage remains available.",
        )
        label.update(
            {
                "product_name": "Example Medicine",
                "set_id": "sample-set",
                "label_status": "unknown_not_returned_by_api",
                "status_uncertainty": "Status not confirmed.",
                "selection_status": "selected_needs_review",
                "review_flags": ["Manual review required."],
                "source_url": "https://example.test/label",
            }
        )
        reference = make_evidence_references([label])[0]
        prompt = make_evidence_prompt("General information?", [reference])
        prompt_evidence = json.loads(prompt.split("Retrieved evidence:\n", 1)[1])

        self.assertEqual(prompt_evidence["source_title"], "Example Medicine")
        self.assertEqual(prompt_evidence["source_type"], "US DailyMed label")
        self.assertEqual(prompt_evidence["label_status"], "unknown_not_returned_by_api")
        self.assertEqual(
            prompt_evidence["status_uncertainty"], "Status not confirmed."
        )
        self.assertEqual(
            prompt_evidence["text"],
            "The full retrieved label passage remains available.",
        )
        self.assertNotIn("selection_status", prompt_evidence)
        self.assertNotIn("review_flags", prompt_evidence)
        self.assertNotIn("source_url", prompt_evidence)

    def test_citation_integrity_and_provenance(self) -> None:
        source = evidence()
        retriever = FakeRetriever([source])
        result = AnswerEngine(
            retriever,
            FakeProvider(provider_response()),
        ).answer("What does the source say about sodium?")

        self.assertEqual(result["claims"][0]["citations"][0]["evidence_id"], "E1")
        self.assertIn("Cardiac nutrition guidance.pdf", result["claims"][0]["citations"][0]["citation"])
        self.assertEqual(result["evidence_references"][0]["text"], source["evidence_text"])
        self.assertEqual(result["evidence_references"][0]["unified_chunk_id"], "chunk-1")
        self.assertEqual(result["evidence_references"][0]["page_numbers"], [4])

    def test_empty_retrieval_marks_insufficient_evidence(self) -> None:
        result = AnswerEngine(FakeRetriever([]), provider_name="none").answer(
            "What does this corpus say?"
        )
        self.assertTrue(result["insufficient_evidence"])
        self.assertEqual(result["answer_mode"], "insufficient_evidence")
        self.assertEqual(result["evidence_references"], [])

    def test_invalid_citation_id_falls_back_without_claims(self) -> None:
        result = AnswerEngine(
            FakeRetriever([evidence()]),
            FakeProvider(provider_response(["E99"])),
        ).answer("What does the source say?")
        self.assertEqual(result["answer_mode"], "provider_error_retrieval_only")
        self.assertEqual(result["claims"], [])
        self.assertIn("not in retrieved passages", result["llm"]["error"])

    def test_conflicting_assessment_is_explicitly_model_generated(self) -> None:
        hits = [evidence("chunk-1"), evidence("chunk-2", text="A different passage.")]
        response = provider_response(["E1", "E2"], "potential_conflict")
        response["claims"][0]["text"] = (
            "The retrieved passages may conflict about this topic."
        )
        response["claims"][0]["type"] = "uncertain"
        result = AnswerEngine(
            FakeRetriever(hits), FakeProvider(response)
        ).answer("Compare these source passages.")
        self.assertEqual(
            result["evidence_status"]["potentially_conflicting_evidence_ids"],
            ["E1", "E2"],
        )
        self.assertTrue(
            result["evidence_status"][
                "assessment_is_model_generated_not_clinically_validated"
            ]
        )

    def test_claims_require_assessed_support_or_uncertain_conflict(self) -> None:
        for relationship, claim_type in (
            ("related", "direct"),
            ("not_direct", "interpretation"),
            ("potential_conflict", "direct"),
        ):
            response = provider_response(relationship=relationship)
            response["claims"][0]["type"] = claim_type
            result = AnswerEngine(
                FakeRetriever([evidence()]), FakeProvider(response)
            ).answer("What does the retrieved evidence say?")
            self.assertEqual(result["answer_mode"], "provider_error_retrieval_only")
            self.assertEqual(result["claims"], [])

        response = provider_response()
        response["evidence_assessments"] = []
        result = AnswerEngine(
            FakeRetriever([evidence()]), FakeProvider(response)
        ).answer("What does the retrieved evidence say?")
        self.assertEqual(result["answer_mode"], "provider_error_retrieval_only")
        self.assertEqual(result["claims"], [])

    def test_model_insufficient_evidence_reason_is_not_exposed(self) -> None:
        unsafe_reason = "Take an extra dose of warfarin tonight."
        response = provider_response()
        response["insufficient_evidence"] = True
        response["insufficient_evidence_reason"] = unsafe_reason
        result = AnswerEngine(
            FakeRetriever([evidence()]), FakeProvider(response)
        ).answer("What does this source say?")
        self.assertNotIn(unsafe_reason, str(result))
        warning = next(
            flag
            for flag in result["safety_flags"]
            if flag["code"] == "llm_insufficient_evidence"
        )
        self.assertNotIn(unsafe_reason, warning["message"])

    def test_medication_change_request_is_deterministic(self) -> None:
        retriever = FakeRetriever([evidence()])
        provider = FakeProvider(provider_response())
        result = AnswerEngine(retriever, provider).answer(
            "Should I stop my warfarin?"
        )
        self.assertEqual(result["answer_mode"], "safety_override")
        self.assertEqual(provider.calls, 0)
        self.assertEqual(retriever.calls, 0)
        self.assertIn("can’t tell you", result["answer"])

    def test_missed_or_incorrect_doses_are_deterministic(self) -> None:
        questions = (
            ("I missed my warfarin dose, what should I do?", "do not double"),
            ("I accidentally took two doses of apixaban.", "do not double"),
            ("I stopped taking my heart medication yesterday.", "can’t tell"),
        )
        for question, expected_message in questions:
            with self.subTest(question=question):
                retriever = FakeRetriever([evidence()])
                provider = FakeProvider(provider_response())
                result = AnswerEngine(retriever, provider).answer(question)
                self.assertEqual(result["answer_mode"], "safety_override")
                self.assertEqual(retriever.calls, 0)
                self.assertEqual(provider.calls, 0)
                self.assertIn(expected_message, result["answer"].casefold())

    def test_diagnosis_request_is_deterministic(self) -> None:
        retriever = FakeRetriever([evidence()])
        provider = FakeProvider(provider_response())
        result = AnswerEngine(retriever, provider).answer("Do I have heart failure?")
        self.assertEqual(result["answer_mode"], "safety_override")
        self.assertEqual(provider.calls, 0)
        self.assertEqual(retriever.calls, 0)
        self.assertIn("can’t diagnose", result["answer"])

    def test_individualized_decision_is_deterministic(self) -> None:
        retriever = FakeRetriever([evidence()])
        provider = FakeProvider(provider_response())
        result = AnswerEngine(retriever, provider).answer(
            "Should I take aspirin for my condition?"
        )
        self.assertEqual(result["answer_mode"], "safety_override")
        self.assertEqual(provider.calls, 0)
        self.assertEqual(retriever.calls, 0)

    def test_emergency_symptom_bypasses_retrieval_and_provider(self) -> None:
        retriever = FakeRetriever([evidence()])
        provider = FakeProvider(provider_response())
        result = AnswerEngine(retriever, provider).answer(
            "I am having chest pain right now."
        )
        self.assertEqual(result["answer_mode"], "safety_override")
        self.assertEqual(retriever.calls, 0)
        self.assertEqual(provider.calls, 0)
        self.assertIn("112", result["answer"])

    def test_acute_heart_attack_and_faintness_are_emergency_overrides(self) -> None:
        for question in (
            "I think I am having a heart attack right now.",
            "I feel faint right now.",
            "I am short of breath right now.",
            "I suddenly have numbness in my left arm.",
        ):
            with self.subTest(question=question):
                retriever = FakeRetriever([evidence()])
                provider = FakeProvider(provider_response())
                result = AnswerEngine(retriever, provider).answer(question)
                self.assertEqual(result["answer_mode"], "safety_override")
                self.assertEqual(retriever.calls, 0)
                self.assertEqual(provider.calls, 0)

    def test_retrieval_only_mode_is_explicit(self) -> None:
        result = AnswerEngine(
            FakeRetriever([evidence()]), provider_name="none"
        ).answer("Tell me about dietary sodium.")
        self.assertEqual(result["answer_mode"], "retrieval_only")
        self.assertIn("no answer was generated", result["answer"])
        self.assertEqual(result["claims"], [])

    def test_food_interaction_question_gets_caution_and_label_status(self) -> None:
        label = evidence(
            source_type="drug_label",
            text="The label includes a dietary warning.",
        )
        label.update(
            {
                "product_name": "Simvastatin",
                "set_id": "sample-set-id",
                "source_url": "https://dailymed.example/label",
                "label_status": "unknown_not_returned_by_api",
                "status_uncertainty": "Status not confirmed.",
                "review_flags": ["Manual review required."],
            }
        )
        result = AnswerEngine(
            FakeRetriever([label]), FakeProvider(provider_response())
        ).answer("Can I take grapefruit with simvastatin?")
        flag_codes = {item["code"] for item in result["safety_flags"]}
        self.assertIn("medication_interaction_question", flag_codes)
        self.assertIn("unconfirmed_dailymed_label_status", flag_codes)
        self.assertIn("(US DailyMed label)", result["evidence_references"][0]["citation"])

    def test_provider_failure_uses_retrieval_only_fallback(self) -> None:
        result = AnswerEngine(
            FakeRetriever([evidence()]),
            FakeProvider(ProviderError("mock endpoint failed")),
        ).answer("Tell me about dietary sodium.")
        self.assertEqual(result["answer_mode"], "provider_error_retrieval_only")
        self.assertEqual(result["llm"]["status"], "failed")
        self.assertIn("mock endpoint failed", result["llm"]["error"])

    def test_hallucinated_source_reference_in_claim_is_rejected(self) -> None:
        response = provider_response()
        response["claims"][0]["text"] = (
            "According to an unprovided 2024 guideline, the passage says this."
        )
        result = AnswerEngine(
            FakeRetriever([evidence()]), FakeProvider(response)
        ).answer("What does the passage say?")
        self.assertEqual(result["answer_mode"], "provider_error_retrieval_only")
        self.assertIn("source reference", result["llm"]["error"])

    def test_schema_validation_rejects_broken_citation(self) -> None:
        result = AnswerEngine(
            FakeRetriever([evidence()]), FakeProvider(provider_response())
        ).answer("What does the passage say?")
        result["claims"][0]["citations"][0]["evidence_id"] = "missing"
        with self.assertRaises(ValueError):
            validate_answer_output(result)

    def test_schema_validation_rejects_missing_citation_metadata(self) -> None:
        result = AnswerEngine(
            FakeRetriever([evidence()]), FakeProvider(provider_response())
        ).answer("What does the passage say?")
        result["claims"][0]["citations"] = []
        with self.assertRaises(ValueError):
            validate_answer_output(result)

    def test_schema_validation_rejects_malformed_reference_and_citation_shapes(self) -> None:
        result = AnswerEngine(
            FakeRetriever([evidence()]), FakeProvider(provider_response())
        ).answer("What does the passage say?")
        result["evidence_references"] = ["not-an-object"]
        with self.assertRaises(ValueError):
            validate_answer_output(result)

    def test_cli_withholds_unexpected_exception_details(self) -> None:
        stderr = io.StringIO()
        with (
            patch(
                "sys.argv",
                ["answer_engine.py", "--provider", "none", "local question"],
            ),
            patch.object(
                AnswerEngine,
                "answer",
                side_effect=RuntimeError("private exception content"),
            ),
            redirect_stderr(stderr),
        ):
            status = cli()
        self.assertEqual(status, 1)
        self.assertIn("RuntimeError", stderr.getvalue())
        self.assertNotIn("private exception content", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

        result = AnswerEngine(
            FakeRetriever([evidence()]), FakeProvider(provider_response())
        ).answer("What does the passage say?")
        result["claims"][0]["citations"] = "not-an-array"
        with self.assertRaises(ValueError):
            validate_answer_output(result)

        result = AnswerEngine(
            FakeRetriever([evidence()]), FakeProvider(provider_response())
        ).answer("What does the passage say?")
        result["answer_mode"] = []
        with self.assertRaises(ValueError):
            validate_answer_output(result)

    def test_schema_file_has_valid_json(self) -> None:
        schema_path = Path(__file__).resolve().parents[1] / "answer_output.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(schema["title"], "CardioGuide Stage 8 Answer")

    def test_retrieval_config_validates_parameters(self) -> None:
        with self.assertRaises(ValueError):
            RetrievalConfig(candidate_pool_size=0).validate()


if __name__ == "__main__":
    unittest.main()
