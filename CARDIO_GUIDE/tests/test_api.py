import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from answer_engine import AnswerEngine, ProviderError
from api.main import create_app
from test_answer_engine import FakeProvider, FakeRetriever, evidence, provider_response


class RuntimeFailureEngine:
    def __init__(self, error: Exception) -> None:
        self.error = error
        self.retriever = build_test_retriever()
        self.provider = None
        self.provider_configuration_error = None

    def answer(self, question: str) -> dict:
        raise self.error


def build_test_retriever() -> FakeRetriever:
    retriever = FakeRetriever([evidence()])
    retriever.index = SimpleNamespace(ntotal=1)
    retriever.mapping = [{"unified_chunk_id": "chunk-1"}]
    return retriever


class FakeBM25:
    def __init__(self, rows: list[tuple[int, float]]) -> None:
        self.rows = rows
        self.calls = 0

    def search(self, query: str, limit: int) -> list[tuple[int, float]]:
        self.calls += 1
        return self.rows[:limit]


def build_test_engine(provider: FakeProvider | None = None) -> AnswerEngine:
    return AnswerEngine(
        retriever=build_test_retriever(),
        provider=provider,
    )


class CardioGuideAPITests(unittest.TestCase):
    def setUp(self) -> None:
        self.client_context = patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "",
                "ANTHROPIC_API_KEY": "",
                "GOOGLE_API_KEY": "",
                "CARDIOGUIDE_LLM_PROVIDER": "none",
                "CARDIOGUIDE_API_MAX_QUESTION_LENGTH": "2000",
                "CARDIOGUIDE_API_DOCS_ENABLED": "true",
            },
            clear=False,
        )
        self.client_context.start()
        self.addCleanup(self.client_context.stop)

    def make_client(self, factory) -> TestClient:
        return TestClient(create_app(engine_factory=factory))

    def test_root_returns_identity_and_version(self) -> None:
        with self.make_client(lambda: build_test_engine()) as client:
            response = client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"name": "CardioGuide API", "version": "0.1.0"})

    def test_health_reports_retrieval_only_without_key(self) -> None:
        with self.make_client(lambda: build_test_engine()) as client:
            response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["answer_engine_available"])
        self.assertTrue(body["components"]["retrieval_pipeline"])
        self.assertFalse(body["provider"]["credentials_configured"])
        self.assertEqual(body["provider"]["status"], "retrieval_only")
        self.assertNotIn("api_key", str(body).casefold())

    def test_health_reports_google_provider_without_exposing_credentials(self) -> None:
        secret = "local-google-test-key"
        provider = FakeProvider(provider_response())
        provider.provider_name = "google"
        provider.model_name = "gemini-3.5-flash-lite"
        engine = build_test_engine(provider)
        with patch.dict(
            os.environ,
            {
                "GOOGLE_API_KEY": secret,
                "CARDIOGUIDE_LLM_PROVIDER": "none",
            },
            clear=False,
        ):
            with self.make_client(lambda: engine) as client:
                response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["provider"]["provider"], "google")
        self.assertEqual(
            response.json()["provider"]["model"], "gemini-3.5-flash-lite"
        )
        self.assertTrue(response.json()["provider"]["credentials_configured"])
        self.assertNotIn(secret, response.text)

    def test_docs_and_redoc_enabled(self) -> None:
        with self.make_client(lambda: build_test_engine()) as client:
            self.assertEqual(client.get("/docs").status_code, 200)
            self.assertEqual(client.get("/redoc").status_code, 200)

    def test_frontend_origin_is_allowed_for_api_requests(self) -> None:
        with self.make_client(lambda: build_test_engine()) as client:
            response = client.options(
                "/ask",
                headers={
                    "Origin": "http://127.0.0.1:5173",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers["access-control-allow-origin"],
            "http://127.0.0.1:5173",
        )

    def test_valid_question_preserves_structured_citations_and_provenance(self) -> None:
        with self.make_client(lambda: build_test_engine()) as client:
            response = client.post(
                "/ask",
                json={"question": "What does this source say about sodium?"},
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer_mode"], "retrieval_only")
        self.assertEqual(body["evidence_references"][0]["unified_chunk_id"], "chunk-1")
        self.assertEqual(body["evidence_references"][0]["source_document_name"], "Cardiac nutrition guidance.pdf")
        self.assertEqual(body["evidence_references"][0]["page_numbers"], [4])
        self.assertEqual(body["claims"], [])
        self.assertEqual(body["evidence_references"][0]["evidence_id"], "E1")

    def test_safety_instructions_use_label_retrieval_without_provider(self) -> None:
        retriever = build_test_retriever()
        label = evidence(
            source_type="drug_label",
            text="Retrieved label warning for warfarin.",
        )
        label["generic_drug_names"] = ["Warfarin"]
        combination_label = evidence(
            chunk_id="combination-label",
            source_type="drug_label",
            text="Retrieved label warning for sacubitril and valsartan.",
        )
        combination_label["generic_drug_names"] = ["Sacubitril/valsartan"]
        retriever.evidence = [label, combination_label]
        retriever.index.ntotal = 2
        retriever.mapping = [label, combination_label]
        retriever.bm25 = FakeBM25([(0, 2.0), (1, 1.0)])
        retriever.evidence = [
            {"text": label["evidence_text"]},
            {"text": combination_label["evidence_text"]},
        ]
        provider = FakeProvider(provider_response())
        engine = AnswerEngine(retriever=retriever, provider=provider)

        with self.make_client(lambda: engine) as client:
            response = client.post(
                "/safety-instructions",
                json={
                    "drug_names": ["warfarin", "Sacubitril-Valsartan"]
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["retrieval_only"])
        self.assertFalse(body["llm_used"])
        self.assertEqual(body["items"][0]["drug_name"], "Warfarin")
        self.assertEqual(
            body["items"][0]["evidence"][0]["text"],
            "Retrieved label warning for warfarin.",
        )
        self.assertEqual(
            body["items"][1]["evidence"][0]["text"],
            "Retrieved label warning for sacubitril and valsartan.",
        )
        self.assertEqual(retriever.bm25.calls, 2)
        self.assertEqual(retriever.calls, 0)
        self.assertEqual(provider.calls, 0)

    def test_safety_instructions_prioritize_patient_counseling_sections(self) -> None:
        retriever = build_test_retriever()
        contraindication = evidence(
            chunk_id="contraindication",
            source_type="drug_label",
            text="Warfarin contraindication passage.",
        )
        contraindication["generic_drug_names"] = ["Warfarin"]
        contraindication["source_section"] = "4 CONTRAINDICATIONS"
        counseling = evidence(
            chunk_id="counseling",
            source_type="drug_label",
            text="Patient counseling passage for warfarin.",
        )
        counseling["generic_drug_names"] = ["Warfarin"]
        counseling["source_section"] = "17 PATIENT COUNSELING INFORMATION"
        retriever.index.ntotal = 2
        retriever.mapping = [contraindication, counseling]
        retriever.evidence = [
            {"text": contraindication["evidence_text"]},
            {"text": counseling["evidence_text"]},
        ]
        retriever.bm25 = FakeBM25([(0, 10.0), (1, 2.0)])
        engine = AnswerEngine(retriever=retriever)

        with self.make_client(lambda: engine) as client:
            response = client.post(
                "/safety-instructions",
                json={"drug_names": ["Warfarin"]},
            )

        self.assertEqual(response.status_code, 200)
        item = response.json()["items"][0]
        self.assertEqual(
            item["evidence"][0]["source_section"],
            "17 PATIENT COUNSELING INFORMATION",
        )
        self.assertEqual(
            item["evidence"][0]["text"],
            "Patient counseling passage for warfarin.",
        )

    def test_safety_instructions_reject_unsupported_drugs(self) -> None:
        retriever = build_test_retriever()
        engine = AnswerEngine(retriever=retriever)
        with self.make_client(lambda: engine) as client:
            response = client.post(
                "/safety-instructions",
                json={"drug_names": ["unlisted medicine"]},
            )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(retriever.calls, 0)

    def test_empty_and_whitespace_questions_are_rejected(self) -> None:
        with self.make_client(lambda: build_test_engine()) as client:
            empty = client.post("/ask", json={"question": ""})
            whitespace = client.post("/ask", json={"question": "  \t "})
        self.assertEqual(empty.status_code, 422)
        self.assertEqual(whitespace.status_code, 422)

    def test_question_length_limit_is_enforced(self) -> None:
        with self.make_client(lambda: build_test_engine()) as client:
            response = client.post("/ask", json={"question": "x" * 2001})
        self.assertEqual(response.status_code, 422)

    def test_malformed_request_fields_are_rejected(self) -> None:
        with self.make_client(lambda: build_test_engine()) as client:
            missing = client.post("/ask", json={})
            extra = client.post(
                "/ask",
                json={"question": "General question", "safety_override": False},
            )
        self.assertEqual(missing.status_code, 422)
        self.assertEqual(extra.status_code, 422)

    def test_emergency_question_uses_deterministic_override(self) -> None:
        provider = FakeProvider(provider_response())
        engine = build_test_engine(provider)
        with self.make_client(lambda: engine) as client:
            response = client.post(
                "/ask",
                json={"question": "I have chest pain right now."},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer_mode"], "safety_override")
        self.assertIn("112", response.json()["answer"])
        self.assertEqual(engine.retriever.calls, 0)
        self.assertEqual(provider.calls, 0)

    def test_medication_change_request_is_routed_safely(self) -> None:
        provider = FakeProvider(provider_response())
        engine = build_test_engine(provider)
        with self.make_client(lambda: engine) as client:
            response = client.post(
                "/ask",
                json={"question": "Should I stop my warfarin?"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer_mode"], "safety_override")
        self.assertEqual(engine.retriever.calls, 0)
        self.assertEqual(provider.calls, 0)

    def test_missed_dose_request_uses_deterministic_safety_route(self) -> None:
        provider = FakeProvider(provider_response())
        engine = build_test_engine(provider)
        with self.make_client(lambda: engine) as client:
            response = client.post(
                "/ask",
                json={"question": "I missed my warfarin dose, what should I do?"},
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["answer_mode"], "safety_override")
        self.assertEqual(engine.retriever.calls, 0)
        self.assertEqual(provider.calls, 0)
        self.assertIn("do not double", body["answer"].casefold())

    def test_provider_failure_returns_gateway_error_with_structured_fallback(self) -> None:
        provider = FakeProvider(ProviderError("mock endpoint failed"))
        with self.make_client(lambda: build_test_engine(provider)) as client:
            response = client.post("/ask", json={"question": "General diet question"})
        self.assertEqual(response.status_code, 502)
        body = response.json()
        self.assertEqual(body["error"]["code"], "provider_failure")
        self.assertEqual(body["fallback_result"]["answer_mode"], "provider_error_retrieval_only")
        self.assertEqual(body["fallback_result"]["evidence_references"][0]["unified_chunk_id"], "chunk-1")

    def test_provider_diagnostics_are_sanitized_in_api_fallback(self) -> None:
        diagnostics = {
            "http_status": 404,
            "code": "model_not_found",
            "message": "The requested model is not available.",
            "request_id": "req_abc123",
        }
        provider = FakeProvider(
            ProviderError(
                "openai_compatible provider returned HTTP 404.",
                upstream_error=diagnostics,
            )
        )
        with self.make_client(lambda: build_test_engine(provider)) as client:
            response = client.post("/ask", json={"question": "General diet question"})

        self.assertEqual(response.status_code, 502)
        body = response.json()
        self.assertEqual(
            body["fallback_result"]["llm"]["upstream_error"],
            diagnostics,
        )
        self.assertEqual(
            body["error"]["message"],
            "The configured answer provider failed or returned invalid output. "
            "A retrieval-only result is included.",
        )
        self.assertNotIn("api_key", str(body).casefold())
        self.assertNotIn("authorization", str(body).casefold())

    def test_provider_timeout_returns_gateway_timeout(self) -> None:
        provider = FakeProvider(ProviderError("provider timed out."))
        with self.make_client(lambda: build_test_engine(provider)) as client:
            response = client.post("/ask", json={"question": "General diet question"})
        self.assertEqual(response.status_code, 504)
        self.assertEqual(response.json()["error"]["code"], "provider_timeout")

    def test_retrieval_failure_returns_service_unavailable(self) -> None:
        with self.make_client(
            lambda: RuntimeFailureEngine(RuntimeError("internal detail"))
        ) as client:
            response = client.post("/ask", json={"question": "General diet question"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "retrieval_unavailable")
        self.assertNotIn("internal detail", response.text)

    def test_unexpected_engine_failure_does_not_expose_details(self) -> None:
        with self.make_client(
            lambda: RuntimeFailureEngine(ValueError("secret details"))
        ) as client:
            response = client.post("/ask", json={"question": "General diet question"})
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("secret details", response.text)

    def test_invalid_engine_response_returns_bad_gateway(self) -> None:
        class InvalidEngine:
            retriever = build_test_retriever()
            provider = None
            provider_configuration_error = None

            def answer(self, question: str) -> dict:
                return {"answer": "missing required fields"}

        with self.make_client(lambda: InvalidEngine()) as client:
            response = client.post("/ask", json={"question": "General diet question"})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["error"]["code"], "invalid_answer_output")

    def test_unavailable_pipeline_reports_degraded_health_and_503(self) -> None:
        def fail_startup():
            raise FileNotFoundError("missing protected corpus")

        with self.make_client(fail_startup) as client:
            health = client.get("/health")
            ask_response = client.post(
                "/ask", json={"question": "General diet question"}
            )
        self.assertEqual(health.status_code, 503)
        self.assertEqual(health.json()["status"], "degraded")
        self.assertFalse(health.json()["components"]["retrieval_pipeline"])
        self.assertEqual(ask_response.status_code, 503)

    def test_engine_is_initialized_once_for_app_lifecycle(self) -> None:
        calls = []

        def factory():
            calls.append(1)
            return build_test_engine()

        with self.make_client(factory) as client:
            client.get("/health")
            client.post("/ask", json={"question": "Question one"})
            client.post("/ask", json={"question": "Question two"})
        self.assertEqual(len(calls), 1)

    def test_dynamic_question_limit_from_configuration(self) -> None:
        with patch.dict(
            os.environ,
            {"CARDIOGUIDE_API_MAX_QUESTION_LENGTH": "10"},
            clear=False,
        ):
            with self.make_client(lambda: build_test_engine()) as client:
                response = client.post(
                    "/ask", json={"question": "question longer than 10"}
                )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "question_too_long")


if __name__ == "__main__":
    unittest.main()
