from __future__ import annotations

import unittest

from addon.aligner import AssessmentResult, WordAssessment
from addon.config_model import parse_config
from addon.scoring import evaluate_report


def _mk_result(
    pron: float,
    words: list[tuple[str, float, str]],
    completeness: float = 100.0,
    status: str = "Success",
) -> AssessmentResult:
    return AssessmentResult(
        recognition_status=status,
        recognized_text=" ".join(w for w, _, e in words if e != "Omission"),
        pron_score=pron,
        accuracy=pron,
        fluency=pron,
        completeness=completeness,
        words=[WordAssessment(word=w, accuracy=a, error_type=e) for w, a, e in words],
    )


class TestScoring(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = parse_config({"thresholds": {"easy": 90, "good": 75, "hard": 55}, "target_weight": 0.4})

    def test_easy_good_hard_again_thresholds(self) -> None:
        words_easy = [("There", 95, "None"), ("was", 94, "None"), ("once", 96, "None")]
        r_easy = evaluate_report(_mk_result(94, words_easy), ["There was once"], ["There", "was", "once"], self.cfg)
        self.assertEqual(r_easy.button, "Easy")

        words_good = [("There", 80, "None"), ("was", 82, "None"), ("once", 78, "None")]
        r_good = evaluate_report(_mk_result(80, words_good), ["There was once"], ["There", "was", "once"], self.cfg)
        self.assertEqual(r_good.button, "Good")

        words_hard = [("There", 65, "None"), ("was", 60, "None"), ("once", 62, "None")]
        r_hard = evaluate_report(_mk_result(64, words_hard), ["There was once"], ["There", "was", "once"], self.cfg)
        self.assertEqual(r_hard.button, "Hard")

        words_again = [("There", 40, "Mispronunciation"), ("was", 45, "Mispronunciation")]
        r_again = evaluate_report(_mk_result(42, words_again), ["There"], ["There"], self.cfg)
        self.assertEqual(r_again.button, "Again")

    def test_target_omission_forces_again(self) -> None:
        words = [("She", 98, "None"), ("fainted", 0, "Omission"), ("from", 95, "None"), ("the", 95, "None"), ("heat", 95, "None")]
        rep = evaluate_report(_mk_result(85, words, completeness=80), ["fainted"], ["fainted"], self.cfg)
        self.assertEqual(rep.button, "Again")
        self.assertIn("palavra-alvo", rep.reason)

    def test_low_completeness_forces_again(self) -> None:
        words = [("Hello", 95, "None"), ("world", 0, "Omission")]
        rep = evaluate_report(_mk_result(80, words, completeness=40), [], [], self.cfg)
        self.assertEqual(rep.button, "Again")

    def test_nomatch_returns_again_and_no_speech_flag(self) -> None:
        rep = evaluate_report(_mk_result(0, [], completeness=0, status="NoMatch"), ["test"], ["test"], self.cfg)
        self.assertEqual(rep.button, "Again")
        self.assertTrue(rep.no_speech)

    def test_target_weight_pulls_score_down_when_target_is_poor(self) -> None:
        words = [("The", 95, "None"), ("yappy", 40, "Mispronunciation"), ("dog", 95, "None")]
        rep = evaluate_report(_mk_result(85, words), ["yappy"], ["yappy"], self.cfg)
        self.assertAlmostEqual(rep.combined_score, 67.0, places=1)
        self.assertEqual(rep.button, "Hard")
        self.assertEqual(rep.words[1].status, "bad")
        self.assertTrue(rep.words[1].is_target)
        self.assertFalse(rep.words[0].is_target)

    def test_contiguous_target_match_avoids_duplicate_common_words(self) -> None:
        words = [("I", 95, "None"), ("want", 95, "None"), ("to", 95, "None"), ("try", 95, "None"), ("to", 90, "None"), ("agree", 85, "None")]
        rep = evaluate_report(_mk_result(92, words), ["to agree"], ["to", "agree"], self.cfg)
        flags = [w.is_target for w in rep.words]
        self.assertEqual(flags, [False, False, False, False, True, True])


if __name__ == "__main__":
    unittest.main()
