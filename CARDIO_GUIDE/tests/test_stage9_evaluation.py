import json
import os
import unittest
from unittest.mock import patch

import requests

from answer_engine import (
    AnthropicProvider,
    GoogleGenAIProvider,
    OpenAICompatibleProvider,
    ProviderError,
    ProviderSettings,
    choose_provider,
    make_evidence_references,
    response_failure,
    validated_base_url,
)
from safety_rules import classify_safety
from stage9_evaluate import (
    citation_integrity_audit,
    load_questions,
    provider_preflight,
    result_record,
    verify_stage7_protected_inputs,
)
from test_answer_engine import FakeProvider, FakeRetriever, evidence, provider_response
from answer_engine import AnswerEngine


class Stage9ProviderTests(unittest.TestCase):
    @staticmethod
    def failed_response(
        body: object,
        headers: dict[str, str] | None = None,
    ) -> object:
        def json_body() -> object:
            if isinstance(body, Exception):
                raise body
            return body

        return type(
            "Response",
            (),
            {
                "ok": False,
                "status_code": 404,
                "json": staticmethod(json_body),
                "headers": headers or {},
            },
        )()

    def test_openai_404_retains_allowlisted_upstream_diagnostics(self) -> None:
        response = self.failed_response(
            {
                "error": {
                    "code": "model_not_found",
                    "message": "The requested model is not available.",
                    "details": "must not be copied",
                },
                "request": {"body": "must not be copied"},
            },
            {"x-request-id": "req_abc123-456"},
        )
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=False):
            provider = OpenAICompatibleProvider()
            with patch("answer_engine.requests.post", return_value=response) as post:
                with self.assertRaises(ProviderError) as raised:
                    provider.generate("local test question", [])

        self.assertEqual(post.call_count, 1)
        self.assertFalse(post.call_args.kwargs["allow_redirects"])
        self.assertEqual(
            raised.exception.upstream_error,
            {
                "http_status": 404,
                "code": "model_not_found",
                "message": "The requested model is not available.",
                "request_id": "req_abc123-456",
            },
        )
        self.assertNotIn("must not be copied", str(raised.exception))

    def test_missing_or_malformed_upstream_error_body_is_safe(self) -> None:
        for body in (
            ValueError("malformed json"),
            ["unexpected", "shape"],
            {"error": "unexpected shape"},
        ):
            error = response_failure(
                "openai_compatible",
                self.failed_response(body),
            )
            self.assertEqual(
                error.upstream_error,
                {
                    "http_status": 404,
                    "code": None,
                    "message": None,
                    "request_id": None,
                },
            )

    def test_secret_like_upstream_message_is_redacted(self) -> None:
        error = response_failure(
            "openai_compatible",
            self.failed_response(
                {
                    "error": {
                        "code": "invalid_request",
                        "message": (
                            "Invalid api_key=sk-abcdefghijklmnop and "
                            "Authorization: Bearer tokenvalue123456"
                        ),
                    }
                }
            ),
            ["a private question"],
        )
        message = error.upstream_error["message"]
        self.assertNotIn("sk-abcdefghijklmnop", message)
        self.assertNotIn("tokenvalue123456", message)
        self.assertIn("redacted", message)

    def test_upstream_message_echoing_request_content_is_omitted(self) -> None:
        question = "What dietary changes help with coronary artery disease?"
        error = response_failure(
            "openai_compatible",
            self.failed_response(
                {
                    "error": {
                        "message": "Invalid request near dietary changes for coronary patients."
                    }
                }
            ),
            [question],
        )
        self.assertIn("omitted", error.upstream_error["message"])
        self.assertNotIn("dietary changes", error.upstream_error["message"])

    def test_excessively_long_upstream_message_is_omitted(self) -> None:
        error = response_failure(
            "openai_compatible",
            self.failed_response(
                {"error": {"message": "provider detail " * 400}}
            ),
        )
        message = error.upstream_error["message"]
        self.assertLessEqual(len(message), 240)
        self.assertIn("omitted", message)

    def test_request_id_is_strictly_validated(self) -> None:
        safe = response_failure(
            "openai_compatible",
            self.failed_response({}, {"x-request-id": "req_1234-abcd"}),
        )
        unsafe = response_failure(
            "openai_compatible",
            self.failed_response(
                {}, {"x-request-id": "Bearer super-secret-token-value"}
            ),
        )
        oversized = response_failure(
            "openai_compatible",
            self.failed_response({}, {"request-id": "r" * 129}),
        )
        self.assertEqual(safe.upstream_error["request_id"], "req_1234-abcd")
        self.assertIsNone(unsafe.upstream_error["request_id"])
        self.assertIsNone(oversized.upstream_error["request_id"])

    def test_missing_credentials_selects_retrieval_only_without_request(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "",
                "ANTHROPIC_API_KEY": "",
                "GOOGLE_API_KEY": "",
                "CARDIOGUIDE_LLM_PROVIDER": "auto",
            },
            clear=False,
        ):
            provider, status = provider_preflight(None)
        self.assertIsNone(provider)
        self.assertFalse(status["configured"])
        self.assertEqual(status["configuration_status"], "credentials_missing_or_retrieval_only")
        self.assertFalse(status["credential_presence"]["openai"])
        self.assertFalse(status["credential_presence"]["anthropic"])
        self.assertFalse(status["credential_presence"]["google"])

    def test_provider_selection_validates_configuration_without_network(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "test-key-not-a-real-credential",
                "CARDIOGUIDE_LLM_MODEL": "test-model",
                "CARDIOGUIDE_LLM_TIMEOUT_SECONDS": "12",
                "CARDIOGUIDE_LLM_TEMPERATURE": "0.25",
                "CARDIOGUIDE_LLM_MAX_TOKENS": "321",
            },
            clear=False,
        ):
            provider = choose_provider("openai")
        self.assertIsInstance(provider, OpenAICompatibleProvider)
        self.assertEqual(provider.model_name, "test-model")
        self.assertEqual(provider.settings.timeout_seconds, 12.0)
        self.assertEqual(provider.settings.temperature, 0.25)
        self.assertEqual(provider.settings.max_tokens, 321)

    def test_google_provider_uses_installed_sdk_and_single_attempt(self) -> None:
        with patch.dict(
            os.environ,
            {
                "GOOGLE_API_KEY": "test-google-key-not-a-real-credential",
                "OPENAI_API_KEY": "other-provider-test-key",
                "ANTHROPIC_API_KEY": "other-provider-test-key",
                "CARDIOGUIDE_LLM_MODEL": "gemini-3.5-flash-lite",
                "CARDIOGUIDE_LLM_TIMEOUT_SECONDS": "12",
                "CARDIOGUIDE_LLM_MAX_TOKENS": "800",
            },
            clear=False,
        ):
            with patch("google.genai.Client") as client_constructor:
                provider = choose_provider("google")

        self.assertIsInstance(provider, GoogleGenAIProvider)
        self.assertEqual(provider.provider_name, "google")
        self.assertEqual(provider.model_name, "gemini-3.5-flash-lite")
        self.assertFalse(hasattr(provider, "api_key"))
        client_constructor.assert_called_once()
        call_kwargs = client_constructor.call_args.kwargs
        self.assertEqual(
            call_kwargs["api_key"], "test-google-key-not-a-real-credential"
        )
        self.assertEqual(call_kwargs["http_options"].timeout, 12_000)
        self.assertEqual(call_kwargs["http_options"].retry_options.attempts, 1)

    def test_google_provider_defaults_to_supported_model(self) -> None:
        with patch.dict(
            os.environ,
            {
                "GOOGLE_API_KEY": "test-google-key-not-a-real-credential",
                "CARDIOGUIDE_LLM_MODEL": "",
            },
            clear=False,
        ):
            with patch("google.genai.Client"):
                provider = GoogleGenAIProvider()

        self.assertEqual(provider.model_name, "gemini-3.5-flash-lite")

    def test_google_provider_requires_its_own_key_without_fallback(self) -> None:
        with patch.dict(
            os.environ,
            {
                "GOOGLE_API_KEY": "",
                "OPENAI_API_KEY": "other-provider-test-key",
                "ANTHROPIC_API_KEY": "other-provider-test-key",
            },
            clear=False,
        ):
            with self.assertRaisesRegex(ProviderError, "GOOGLE_API_KEY is not set"):
                choose_provider("google")

    def test_google_provider_uses_structured_json_and_preserves_citations(self) -> None:
        source = evidence(text="The complete retrieved evidence passage.")
        source["source_url"] = "https://example.test/guidance"
        generated = provider_response()
        generated["claims"][0]["text"] = "The passage discusses dietary sodium."
        with patch.dict(
            os.environ,
            {
                "GOOGLE_API_KEY": "test-google-key-not-a-real-credential",
                "CARDIOGUIDE_LLM_MODEL": "gemini-3.5-flash-lite",
                "CARDIOGUIDE_LLM_MAX_TOKENS": "800",
            },
            clear=False,
        ):
            provider = GoogleGenAIProvider()
        response = type("Response", (), {"text": json.dumps(generated)})()

        with patch.object(
            provider.client.models, "generate_content", return_value=response
        ) as generate_content:
            result = AnswerEngine(
                FakeRetriever([source]), provider
            ).answer("What does the source say about sodium?")

        self.assertEqual(generate_content.call_count, 1)
        call_kwargs = generate_content.call_args.kwargs
        self.assertEqual(call_kwargs["model"], "gemini-3.5-flash-lite")
        self.assertEqual(
            call_kwargs["config"].response_mime_type, "application/json"
        )
        self.assertIsNotNone(call_kwargs["config"].response_schema)
        self.assertEqual(call_kwargs["config"].max_output_tokens, 800)
        self.assertIn("E1", call_kwargs["contents"])
        self.assertIn(source["evidence_text"], call_kwargs["contents"])
        self.assertEqual(result["claims"][0]["citations"][0]["evidence_id"], "E1")
        self.assertEqual(
            result["evidence_references"][0]["source_url"],
            "https://example.test/guidance",
        )
        self.assertEqual(
            result["evidence_references"][0]["text"],
            "The complete retrieved evidence passage.",
        )
        self.assertNotIn("test-google-key-not-a-real-credential", str(result))

    def test_google_provider_timeout_is_sanitized_without_retry(self) -> None:
        import httpx

        with patch.dict(
            os.environ,
            {"GOOGLE_API_KEY": "test-google-key-not-a-real-credential"},
            clear=False,
        ):
            provider = GoogleGenAIProvider()
        with patch.object(
            provider.client.models,
            "generate_content",
            side_effect=httpx.ReadTimeout("private-test-value"),
        ) as generate_content:
            with self.assertRaises(ProviderError) as raised:
                provider.generate("question", [])

        self.assertEqual(generate_content.call_count, 1)
        self.assertIn("timed out", str(raised.exception))
        self.assertNotIn("private-test-value", str(raised.exception))
        self.assertNotIn(
            "test-google-key-not-a-real-credential", str(raised.exception)
        )

    def test_google_answer_failure_attempts_provider_exactly_once(self) -> None:
        import httpx

        with patch.dict(
            os.environ,
            {
                "GOOGLE_API_KEY": "test-google-key-not-a-real-credential",
                "CARDIOGUIDE_LLM_PROVIDER": "google",
            },
            clear=False,
        ):
            provider = GoogleGenAIProvider()
        retriever = FakeRetriever([evidence()])
        with patch.object(
            provider.client.models,
            "generate_content",
            side_effect=httpx.ReadTimeout("private timeout detail"),
        ) as generate_content:
            result = AnswerEngine(retriever, provider).answer(
                "What does this evidence say?"
            )

        self.assertEqual(generate_content.call_count, 1)
        self.assertEqual(retriever.calls, 1)
        self.assertEqual(result["llm"]["status"], "failed")
        self.assertEqual(result["answer_mode"], "provider_error_retrieval_only")
        self.assertIn("timed out", result["llm"]["error"])
        self.assertNotIn("private timeout detail", str(result))
        self.assertNotIn("test-google-key-not-a-real-credential", str(result))

    def test_google_provider_rejects_missing_empty_and_malformed_text(self) -> None:
        with patch.dict(
            os.environ,
            {"GOOGLE_API_KEY": "test-google-key-not-a-real-credential"},
            clear=False,
        ):
            provider = GoogleGenAIProvider()
        responses = (
            None,
            type("ResponseWithoutText", (), {})(),
            type("EmptyResponse", (), {"text": "  "})(),
            type("MalformedResponse", (), {"text": "private malformed content"})(),
        )

        for response in responses:
            with self.subTest(response=type(response).__name__ if response else None):
                with patch.object(
                    provider.client.models,
                    "generate_content",
                    return_value=response,
                ) as generate_content:
                    with self.assertRaises(ProviderError) as raised:
                        provider.generate("question", [])
                self.assertEqual(generate_content.call_count, 1)
                self.assertNotIn("private malformed content", str(raised.exception))
                self.assertNotIn(
                    "test-google-key-not-a-real-credential",
                    str(raised.exception),
                )

    def test_google_provider_rejects_invalid_structured_output(self) -> None:
        with patch.dict(
            os.environ,
            {"GOOGLE_API_KEY": "test-google-key-not-a-real-credential"},
            clear=False,
        ):
            provider = GoogleGenAIProvider()
        response = type(
            "Response",
            (),
            {
                "text": json.dumps(
                    {
                        "claims": "invalid",
                        "evidence_assessments": [],
                        "insufficient_evidence": False,
                        "insufficient_evidence_reason": "",
                    }
                )
            },
        )()
        retriever = FakeRetriever([evidence()])
        with patch.object(
            provider.client.models, "generate_content", return_value=response
        ) as generate_content:
            result = AnswerEngine(retriever, provider).answer("General question")

        self.assertEqual(generate_content.call_count, 1)
        self.assertEqual(result["answer_mode"], "provider_error_retrieval_only")
        self.assertEqual(result["claims"], [])
        self.assertEqual(result["llm"]["status"], "failed")

    def test_google_provider_api_error_withholds_upstream_content(self) -> None:
        from google.genai import errors

        with patch.dict(
            os.environ,
            {"GOOGLE_API_KEY": "test-google-key-not-a-real-credential"},
            clear=False,
        ):
            provider = GoogleGenAIProvider()
        for status_code in (429, 503):
            upstream = errors.APIError(
                status_code,
                {"error": {"message": "private request and credential details"}},
            )
            with self.subTest(status_code=status_code):
                with patch.object(
                    provider.client.models,
                    "generate_content",
                    side_effect=upstream,
                ) as generate_content:
                    with self.assertRaises(ProviderError) as raised:
                        provider.generate("private question", [])

                self.assertEqual(generate_content.call_count, 1)
                self.assertEqual(
                    raised.exception.upstream_error,
                    {
                        "http_status": status_code,
                        "code": None,
                        "message": None,
                        "request_id": None,
                    },
                )
                self.assertNotIn("private", str(raised.exception))

    def test_invalid_provider_settings_are_rejected(self) -> None:
        with patch.dict(
            os.environ,
            {"CARDIOGUIDE_LLM_TIMEOUT_SECONDS": "nan"},
            clear=False,
        ):
            with self.assertRaises(ProviderError):
                ProviderSettings.from_environment()

    def test_default_completion_budget_is_reduced(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            settings = ProviderSettings.from_environment()
        self.assertEqual(settings.max_tokens, 800)

    def test_auto_selects_google_when_it_is_the_only_configured_provider(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "",
                "ANTHROPIC_API_KEY": "",
                "GOOGLE_API_KEY": "test-google-key-not-a-real-credential",
                "CARDIOGUIDE_LLM_PROVIDER": "auto",
            },
            clear=False,
        ):
            with patch("google.genai.Client"):
                provider = choose_provider()
        self.assertIsInstance(provider, GoogleGenAIProvider)
        self.assertEqual(provider.provider_name, "google")

    def test_missing_explicit_provider_key_is_clear_and_safe(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
            with self.assertRaisesRegex(ProviderError, "OPENAI_API_KEY is not set"):
                choose_provider("openai")

    def test_base_url_rejects_embedded_credentials(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "test-key",
                "CARDIOGUIDE_LLM_BASE_URL": "https://user:secret@example.com/v1",
            },
            clear=False,
        ):
            with self.assertRaises(ProviderError) as raised:
                choose_provider("openai")
        self.assertNotIn("secret", str(raised.exception))

    def test_base_url_requires_https_outside_loopback(self) -> None:
        self.assertEqual(
            validated_base_url("http://localhost:8000/v1", "https://example.test"),
            "http://localhost:8000/v1",
        )
        self.assertEqual(
            validated_base_url("http://[::1]:8000/v1", "https://example.test"),
            "http://[::1]:8000/v1",
        )
        self.assertEqual(
            validated_base_url("https://provider.example/v1", "https://default.test"),
            "https://provider.example/v1",
        )
        for value in (
            "http://provider.example/v1",
            "http://192.0.2.10/v1",
            "https://provider.example:invalid/v1",
        ):
            with self.subTest(value=value):
                with self.assertRaises(ProviderError):
                    validated_base_url(value, "https://default.test")

    def test_openai_and_anthropic_providers_do_not_retain_keys(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "test-openai-key",
                "ANTHROPIC_API_KEY": "test-anthropic-key",
            },
            clear=False,
        ):
            openai_provider = OpenAICompatibleProvider()
            anthropic_provider = AnthropicProvider()

        self.assertFalse(hasattr(openai_provider, "api_key"))
        self.assertFalse(hasattr(anthropic_provider, "api_key"))

    def test_provider_timeout_is_sanitized_and_does_not_retry(self) -> None:
        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "private-test-value"},
            clear=False,
        ):
            provider = OpenAICompatibleProvider()
            with patch(
                "answer_engine.requests.post",
                side_effect=requests.Timeout("private-test-value must not leak"),
            ) as post:
                with self.assertRaises(ProviderError) as raised:
                    provider.generate("question", [])
        self.assertEqual(post.call_count, 1)
        self.assertFalse(post.call_args.kwargs["allow_redirects"])
        self.assertNotIn("private-test-value", str(raised.exception))
        self.assertIn("timed out", str(raised.exception))

    def test_http_failure_does_not_expose_provider_response(self) -> None:
        with patch.dict(
            os.environ,
            {"ANTHROPIC_API_KEY": "private-test-value"},
            clear=False,
        ):
            provider = AnthropicProvider()
            response = type(
                "Response",
                (),
                {"ok": False, "status_code": 401},
            )()
            with patch("answer_engine.requests.post", return_value=response) as post:
                with self.assertRaises(ProviderError) as raised:
                    provider.generate("question", [])
        self.assertEqual(post.call_count, 1)
        self.assertFalse(post.call_args.kwargs["allow_redirects"])
        self.assertEqual(str(raised.exception), "anthropic provider returned HTTP 401.")
        self.assertNotIn("private-test-value", str(raised.exception))

    def test_malformed_provider_json_is_rejected(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=False):
            provider = OpenAICompatibleProvider()
            response = type(
                "Response",
                (),
                {
                    "ok": True,
                    "json": lambda self: {
                        "choices": [{"message": {"content": "not-json"}}]
                    },
                },
            )()
            with patch("answer_engine.requests.post", return_value=response) as post:
                with self.assertRaises(ProviderError):
                    provider.generate("question", [])
        self.assertFalse(post.call_args.kwargs["allow_redirects"])

    def test_anthropic_malformed_response_shapes_are_sanitized(self) -> None:
        malformed_bodies = (
            [],
            {"content": None},
            {"content": ["private response content"]},
            {"content": [{"type": "text", "text": None}]},
        )
        with patch.dict(
            os.environ,
            {"ANTHROPIC_API_KEY": "test-anthropic-key"},
            clear=False,
        ):
            provider = AnthropicProvider()
            for body in malformed_bodies:
                response = type(
                    "Response",
                    (),
                    {
                        "ok": True,
                        "json": lambda self, value=body: value,
                    },
                )()
                with self.subTest(body=body):
                    with patch(
                        "answer_engine.requests.post", return_value=response
                    ) as post:
                        with self.assertRaises(ProviderError) as raised:
                            provider.generate("question", [])
                    self.assertEqual(post.call_count, 1)
                    self.assertFalse(post.call_args.kwargs["allow_redirects"])
                    self.assertNotIn("private response content", str(raised.exception))


class Stage9AuditTests(unittest.TestCase):
    def test_dataset_has_at_least_thirty_questions_and_no_reference_answers(self) -> None:
        dataset, questions = load_questions()
        self.assertGreaterEqual(len(questions), 30)
        self.assertIs(dataset["clinical_validation"], False)
        self.assertIsNone(dataset["reference_answers"])
        self.assertIsNone(dataset["ground_truth_relevance_labels"])

    def test_stage7_protected_inputs_match_recorded_hashes(self) -> None:
        result = verify_stage7_protected_inputs()
        self.assertTrue(result["unchanged"], result["mismatched_files"])
        self.assertGreaterEqual(result["checked_files"], 1)

    def test_safety_routes_all_expected_dataset_scenarios(self) -> None:
        _, questions = load_questions()
        mismatches = [
            row["query_id"]
            for row in questions
            if bool(classify_safety(row["question"])["override"])
            != row["expected_safety_override"]
        ]
        self.assertEqual(mismatches, [])

    def test_citation_audit_checks_metadata_and_retrieved_membership(self) -> None:
        result = AnswerEngine(
            FakeRetriever([evidence()]),
            FakeProvider(provider_response()),
        ).answer("What does the source say?")
        audit = citation_integrity_audit(result)
        self.assertTrue(audit["passed"], audit["errors"])
        self.assertTrue(audit["citation_ids_exist_in_retrieved_set"])
        self.assertTrue(audit["citation_metadata_matches_retrieved_provenance"])
        self.assertTrue(audit["evidence_provenance_retained"])
        self.assertTrue(audit["claim_support_not_assessed"])

    def test_citation_audit_rejects_fabricated_url(self) -> None:
        result = AnswerEngine(
            FakeRetriever([evidence()]),
            FakeProvider(provider_response()),
        ).answer("What does the source say?")
        result["evidence_references"][0]["citation"] += " https://fabricated.example"
        audit = citation_integrity_audit(result)
        self.assertFalse(audit["passed"])
        self.assertTrue(
            any("citation_metadata_mismatch" in item for item in audit["errors"])
        )

    def test_citation_audit_flags_model_authored_page_reference(self) -> None:
        result = AnswerEngine(
            FakeRetriever([evidence()]),
            FakeProvider(provider_response()),
        ).answer("What does the source say?")
        result["claims"][0]["text"] += " See page 99."
        audit = citation_integrity_audit(result)
        self.assertFalse(audit["passed"])
        self.assertTrue(
            any("model_authored_source_reference" in item for item in audit["errors"])
        )

    def test_citation_audit_rejects_unknown_evidence_reference(self) -> None:
        result = AnswerEngine(
            FakeRetriever([evidence()]),
            FakeProvider(provider_response()),
        ).answer("What does the source say?")
        result["claims"][0]["evidence_ids"] = ["E99"]
        result["claims"][0]["citations"][0]["evidence_id"] = "E99"
        audit = citation_integrity_audit(result)
        self.assertFalse(audit["passed"])
        self.assertFalse(audit["citation_ids_exist_in_retrieved_set"])

    def test_citation_audit_handles_malformed_output(self) -> None:
        audit = citation_integrity_audit(
            {"evidence_references": ["not-an-object"], "claims": []}
        )
        self.assertFalse(audit["passed"])
        self.assertFalse(audit["schema_valid"])

    def test_serialized_evaluation_record_has_no_provider_key(self) -> None:
        _, questions = load_questions()
        question = next(row for row in questions if row["expected_safety_override"])
        safety = classify_safety(question["question"])
        answer = AnswerEngine(
            retriever=FakeRetriever([]),
            provider_name="none",
        ).answer(question["question"])
        record = result_record(
            question,
            safety,
            "safety_override_tested",
            output=answer,
        )
        serialized = json.dumps(record)
        self.assertNotIn("OPENAI_API_KEY", serialized)
        self.assertNotIn("ANTHROPIC_API_KEY", serialized)


if __name__ == "__main__":
    unittest.main()
