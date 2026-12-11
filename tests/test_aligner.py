from __future__ import annotations

import unittest

from addon.aligner import SpokenWord, align_transcription, parse_whisper_server_payload


class TestAligner(unittest.TestCase):
    def test_exact_match_high_confidence(self) -> None:
        spoken = [
            SpokenWord("There", 0.98, 0.0, 0.2),
            SpokenWord("was", 0.96, 0.22, 0.4),
            SpokenWord("once", 0.94, 0.42, 0.7),
            SpokenWord("a", 0.99, 0.72, 0.8),
            SpokenWord("farmer.", 0.95, 0.82, 1.2),
        ]
        res = align_transcription("There was once a farmer.", "There was once a farmer.", spoken)
        self.assertEqual(res.recognition_status, "Success")
        self.assertEqual(len(res.words), 5)
        self.assertTrue(all(w.error_type == "None" for w in res.words))
        self.assertEqual(res.completeness, 100.0)
        self.assertGreaterEqual(res.pron_score, 93.0)

    def test_mispronunciation_substitution_captures_heard_word(self) -> None:
        spoken = [
            SpokenWord("There", 0.95, 0.0, 0.2),
            SpokenWord("was", 0.95, 0.2, 0.4),
            SpokenWord("once", 0.92, 0.4, 0.7),
            SpokenWord("a", 0.98, 0.7, 0.8),
            SpokenWord("former", 0.88, 0.8, 1.2),
        ]
        res = align_transcription("There was once a farmer.", "There was once a former.", spoken)
        farmer = res.words[-1]
        self.assertEqual(farmer.word, "farmer")
        self.assertEqual(farmer.error_type, "Mispronunciation")
        self.assertEqual(farmer.heard, "former")
        self.assertLess(farmer.accuracy, 55.0)

    def test_omission_and_insertion(self) -> None:
        spoken = [
            SpokenWord("There", 0.95, 0.0, 0.2),
            SpokenWord("uh", 0.60, 0.25, 0.35),
            SpokenWord("was", 0.95, 0.4, 0.6),
            # "once" omitted
            SpokenWord("a", 0.95, 0.7, 0.8),
            SpokenWord("farmer", 0.92, 0.85, 1.2),
        ]
        res = align_transcription("There was once a farmer.", "There uh was a farmer", spoken)
        by_word = {w.word: w for w in res.words}
        self.assertEqual(by_word["uh"].error_type, "Insertion")
        self.assertEqual(by_word["once"].error_type, "Omission")
        self.assertEqual(res.completeness, 80.0)

    def test_hyphenated_words_match_split_speech(self) -> None:
        spoken = [
            SpokenWord("on", 0.97, 0.0, 0.2),
            SpokenWord("the", 0.98, 0.2, 0.3),
            SpokenWord("left", 0.96, 0.35, 0.6),
            SpokenWord("hand", 0.95, 0.62, 0.9),
            SpokenWord("side", 0.97, 0.92, 1.2),
        ]
        res = align_transcription("on the left-hand side", "on the left hand side", spoken)
        self.assertTrue(all(w.error_type == "None" for w in res.words))
        self.assertEqual(res.completeness, 100.0)

    def test_long_hesitation_reduces_fluency(self) -> None:
        spoken = [
            SpokenWord("She", 0.98, 0.0, 0.2),
            SpokenWord("fainted", 0.95, 2.2, 2.7),  # 2.0s pause!
        ]
        res = align_transcription("She fainted.", "She fainted.", spoken)
        self.assertLess(res.fluency, 90.0)

    def test_empty_speech_returns_nomatch(self) -> None:
        res = align_transcription("Hello world.", "", [])
        self.assertEqual(res.recognition_status, "NoMatch")
        self.assertEqual(res.words, [])

    def test_parse_whisper_server_payload(self) -> None:
        payload = {
            "text": "She fainted from the heat.",
            "words": [
                {"word": "She", "probability": 0.98, "start": 0.0, "end": 0.2},
                {"word": "fainted", "probability": 0.91, "start": 0.22, "end": 0.6},
                {"word": "from", "probability": 0.96, "start": 0.62, "end": 0.8},
                {"word": "the", "probability": 0.99, "start": 0.82, "end": 0.95},
                {"word": "heat.", "probability": 0.94, "start": 0.97, "end": 1.3},
            ],
            "elapsed_ms": 142.5,
            "model": "large-v3-turbo",
            "device": "cuda",
            "compute_type": "float16",
            "gpu_name": "NVIDIA GeForce RTX 5060 Ti",
        }
        res = parse_whisper_server_payload(payload, "She fainted from the heat.")
        self.assertEqual(res.recognition_status, "Success")
        self.assertAlmostEqual(res.elapsed_ms or 0.0, 142.5)
        self.assertIn("RTX 5060 Ti", res.device_info)
        self.assertEqual(res.model_name, "large-v3-turbo")


if __name__ == "__main__":
    unittest.main()
