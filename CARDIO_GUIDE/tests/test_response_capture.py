import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from stage12_response_capture import capture_json_response


class ResponseCaptureTests(unittest.TestCase):
    def test_unicode_response_is_captured_as_utf8_without_headers(self) -> None:
        response_body = {
            "answer": "The ﬁrst retrieved passage says to compare food labels.",
            "evidence_references": [{"evidence_id": "E1", "text": "Retrieved text."}],
        }

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "response.json"
            capture_json_response(200, response_body, output_path)

            captured_bytes = output_path.read_bytes()
            captured = json.loads(captured_bytes.decode("utf-8"))

        self.assertIn("ﬁrst", captured_bytes.decode("utf-8"))
        self.assertEqual(captured["http_status"], 200)
        self.assertEqual(captured["response"], response_body)
        self.assertNotIn("headers", captured)
        with self.assertRaises(UnicodeEncodeError):
            "The ﬁrst retrieved passage.".encode("cp1252")

    def test_response_containing_configured_secret_is_not_written(self) -> None:
        secret = "local-test-secret-value"
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "response.json"
            with patch.dict(os.environ, {"GOOGLE_API_KEY": secret}):
                with self.assertRaisesRegex(ValueError, "configured secret"):
                    capture_json_response(
                        200,
                        {"answer": f"Unexpected value: {secret}"},
                        output_path,
                    )

            self.assertFalse(output_path.exists())

    def test_sensitive_body_fields_are_not_written(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "response.json"
            with self.assertRaisesRegex(ValueError, "sensitive field"):
                capture_json_response(
                    200,
                    {"headers": {"Authorization": "not captured"}},
                    output_path,
                )
            self.assertFalse(output_path.exists())


if __name__ == "__main__":
    unittest.main()
