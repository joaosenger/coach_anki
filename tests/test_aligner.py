from __future__ import annotations

import unittest

from addon.aligner import SpokenWord, align_transcription, parse_whisper_server_payload


class TestAligner(unittest.TestCase):
    def test_exact_match_is_always_100_even_with_low_whisper_probability(self) -> None:
        spoken = [
            SpokenWord("She", 0.55),
            SpokenWord("packed", 0.99),
            SpokenWord("the", 0.97),
            SpokenWord("delicate", 0.62),
            SpokenWord("glassware", 0.97),
            SpokenWord("in", 0.98),
            SpokenWord("bubble", 0.94),
            SpokenWord("wrap.", 0.99),
        ]
        res = align_transcription(
            "She packed the delicate glassware in bubble wrap.",
            "She packed the delicate glassware in bubble wrap.",
            spoken,
        )
        self.assertEqual(res.recognition_status, "Success")
        self.assertEqual(res.matched_count, 8)
        self.assertEqual(res.total_ref_words, 8)
        self.assertEqual(res.pron_score, 100.0)
        self.assertTrue(all(w.error_type == "None" and w.accuracy == 100.0 for w in res.words))

    def test_homophones_and_contractions_count_as_correct(self) -> None:
        # "Their" instead of "There", "I am" instead of "I'm", "two" instead of "to"
        res1 = align_transcription(
            "There was once a farmer.",
            "Their was once a farmer.",
            [SpokenWord(w) for w in "Their was once a farmer.".split()],
        )
        self.assertEqual(res1.matched_count, 5)
        self.assertEqual(res1.pron_score, 100.0)

        res2 = align_transcription(
            "I'm going to solve this.",
            "I am going too solve this.",
            [SpokenWord(w) for w in "I am going too solve this.".split()],
        )
        self.assertEqual(res2.matched_count, 5)
        self.assertEqual(res2.pron_score, 100.0)

    def test_near_match_vs_clear_mispronunciation(self) -> None:
        # "former" vs "farmer" (similarity 0.83) -> NearMatch (yellow, 65)
        res_near = align_transcription(
            "There was once a farmer.",
            "There was once a former.",
            [SpokenWord(w) for w in "There was once a former.".split()],
        )
        farmer = res_near.words[-1]
        self.assertEqual(farmer.word, "farmer")
        self.assertEqual(farmer.error_type, "NearMatch")
        self.assertEqual(farmer.heard, "former")
        self.assertEqual(farmer.accuracy, 65.0)

        # Totally different word ("banana" vs "farmer") -> Mispronunciation (red, 0)
        res_bad = align_transcription(
            "There was once a farmer.",
            "There was once a banana.",
            [SpokenWord(w) for w in "There was once a banana.".split()],
        )
        farmer_bad = res_bad.words[-1]
        self.assertEqual(farmer_bad.error_type, "Mispronunciation")
        self.assertEqual(farmer_bad.heard, "banana")
        self.assertEqual(farmer_bad.accuracy, 0.0)

    def test_omission_and_insertion(self) -> None:
        spoken = [SpokenWord(w) for w in "There uh was a farmer".split()]
        res = align_transcription("There was once a farmer.", "There uh was a farmer", spoken)
        by_word = {w.word: w for w in res.words}
        self.assertEqual(by_word["uh"].error_type, "Insertion")
        self.assertEqual(by_word["once"].error_type, "Omission")
        self.assertEqual(res.completeness, 80.0)
        self.assertEqual(res.matched_count, 4)

    def test_hyphenated_words_match_split_speech(self) -> None:
        spoken = [SpokenWord(w) for w in "on the left hand side".split()]
        res = align_transcription("on the left-hand side", "on the left hand side", spoken)
        self.assertTrue(all(w.error_type == "None" for w in res.words))
        self.assertEqual(res.completeness, 100.0)

    def test_compound_words_split_and_glued(self) -> None:
        # Reference has "hydro power" (2 words), Whisper returns "hydropower" (1 word)
        res1 = align_transcription(
            "Engineers discussed damming the river for hydro power.",
            "Engineers discussed damning the river for hydropower.",
            [SpokenWord(w) for w in "Engineers discussed damning the river for hydropower.".split()],
        )
        self.assertEqual(res1.matched_count, 8)
        self.assertEqual(res1.pron_score, 100.0)

        # Reverse: reference has "hydropower" (1 word), Whisper returns "hydro power" (2 words)
        res2 = align_transcription(
            "They generate hydropower.",
            "They generate hydro power.",
            [SpokenWord(w) for w in "They generate hydro power.".split()],
        )
        self.assertEqual(res2.matched_count, 3)
        self.assertEqual(res2.pron_score, 100.0)

    def test_empty_speech_returns_nomatch(self) -> None:
        res = align_transcription("Hello world.", "", [])
        self.assertEqual(res.recognition_status, "NoMatch")
        self.assertEqual(res.words, [])

    def test_parse_whisper_server_payload(self) -> None:
        payload = {
            "text": "She fainted from the heat.",
            "words": [
                {"word": "She", "probability": 1.0},
                {"word": "fainted", "probability": 1.0},
                {"word": "from", "probability": 1.0},
                {"word": "the", "probability": 1.0},
                {"word": "heat.", "probability": 1.0},
            ],
            "elapsed_ms": 210.5,
            "model": "large-v3-turbo",
            "device": "cuda",
            "compute_type": "float16",
            "gpu_name": "NVIDIA GeForce RTX 5060 Ti",
        }
        res = parse_whisper_server_payload(payload, "She fainted from the heat.")
        self.assertEqual(res.recognition_status, "Success")
        self.assertEqual(res.matched_count, 5)
        self.assertEqual(res.pron_score, 100.0)
        self.assertAlmostEqual(res.elapsed_ms or 0.0, 210.5)
        self.assertIn("RTX 5060 Ti", res.device_info)


if __name__ == "__main__":
    unittest.main()
