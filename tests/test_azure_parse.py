from __future__ import annotations

import base64
import json
import unittest
from unittest.mock import patch
import urllib.error

from addon.azure_client import (
    AzureError,
    assess_pronunciation_azure,
    build_assessment_header,
    build_endpoint_url,
    normalize_azure_locale,
    parse_azure_response,
)


class TestAzureClient(unittest.TestCase):
    def test_normalize_azure_locale(self) -> None:
        self.assertEqual(normalize_azure_locale("en"), "en-US")
        self.assertEqual(normalize_azure_locale(""), "en-US")
        self.assertEqual(normalize_azure_locale("en-GB"), "en-GB")

    def test_build_assessment_header(self) -> None:
        hdr = build_assessment_header("Engineers discussed damming the river.")
        decoded = json.loads(base64.b64decode(hdr).decode("utf-8"))
        self.assertEqual(decoded["ReferenceText"], "Engineers discussed damming the river.")
        self.assertEqual(decoded["Granularity"], "Phoneme")
        self.assertTrue(decoded["EnableMiscue"])

    def test_build_endpoint_url(self) -> None:
        url = build_endpoint_url("BrazilSouth", "en")
        self.assertEqual(
            url,
            "https://brazilsouth.stt.speech.microsoft.com/speech/recognition/conversation/cognitiveservices/v1?language=en-US&format=detailed",
        )

    def test_parse_detailed_response(self) -> None:
        payload = {
            "RecognitionStatus": "Success",
            "DisplayText": "There was once a farmer.",
            "NBest": [
                {
                    "Display": "There was once a farmer.",
                    "PronScore": 84.5,
                    "AccuracyScore": 82.0,
                    "FluencyScore": 91.0,
                    "CompletenessScore": 80.0,
                    "ProsodyScore": 85.0,
                    "Words": [
                        {
                            "Word": "There",
                            "AccuracyScore": 95.0,
                            "ErrorType": "None",
                            "Phonemes": [{"Phoneme": "dh", "AccuracyScore": 92.0}],
                        },
                        {"Word": "was", "AccuracyScore": 88.0, "ErrorType": "None"},
                        {"Word": "once", "AccuracyScore": 45.0, "ErrorType": "Mispronunciation"},
                        {"Word": "a", "AccuracyScore": 0.0, "ErrorType": "Omission"},
                        {"Word": "uh", "AccuracyScore": 0.0, "ErrorType": "Insertion"},
                        {"Word": "farmer", "AccuracyScore": 92.0, "ErrorType": "None"},
                    ],
                }
            ],
        }
        res = parse_azure_response(payload, elapsed_ms=340.0, region="brazilsouth")
        self.assertEqual(res.provider, "azure")
        self.assertEqual(res.recognition_status, "Success")
        self.assertAlmostEqual(res.pron_score, 84.5)
        self.assertAlmostEqual(res.prosody or 0.0, 85.0)
        self.assertEqual(res.total_ref_words, 5)
        self.assertEqual(res.matched_count, 3)
        self.assertEqual(res.words[0].phonemes, (("dh", 92.0),))

    def test_parse_nomatch(self) -> None:
        res = parse_azure_response({"RecognitionStatus": "NoMatch"})
        self.assertEqual(res.recognition_status, "NoMatch")
        self.assertEqual(res.words, [])
        self.assertEqual(res.provider, "azure")

    def test_missing_key_and_http_401(self) -> None:
        with self.assertRaises(AzureError):
            assess_pronunciation_azure(b"RIFF", "hello", azure_key="", azure_region="brazilsouth")

        err = urllib.error.HTTPError("https://x", 401, "Unauthorized", hdrs=None, fp=None)
        with patch("urllib.request.urlopen", side_effect=err):
            with self.assertRaises(AzureError) as ctx:
                assess_pronunciation_azure(b"RIFF", "hello", azure_key="bad", azure_region="brazilsouth")
        self.assertIn("401/403", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
