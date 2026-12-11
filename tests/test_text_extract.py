from __future__ import annotations

import unittest

from addon.text_extract import extract_card_text, is_chromatic_css_color, normalize_word


class TestTextExtract(unittest.TestCase):
    def test_colored_span_basic(self) -> None:
        raw = (
            '<strong><span style="color: rgb(35, 151, 173);">There was once</span>'
            '&nbsp;a farmer and his wife.</strong>[sound:001 There was once.mp3]'
        )
        res = extract_card_text(raw)
        self.assertEqual(res.sentence, "There was once a farmer and his wife.")
        self.assertEqual(res.target_phrases, ["There was once"])
        self.assertEqual(res.target_words, ["There", "was", "once"])
        self.assertTrue(res.has_sound)

    def test_outer_gray_span_ignored_inner_color_picked(self) -> None:
        raw = (
            '<span style="color: rgb(51, 51, 51); background-color: rgb(255, 255, 255);">'
            '<strong><span style="color: rgb(35, 151, 173);">Listen to the story</span>'
            '&nbsp;and decide for yourself.</strong></span>[sound:008.mp3]'
        )
        res = extract_card_text(raw)
        self.assertEqual(res.sentence, "Listen to the story and decide for yourself.")
        self.assertEqual(res.target_phrases, ["Listen to the story"])
        self.assertEqual(res.target_words, ["Listen", "to", "the", "story"])

    def test_multiple_colored_spans(self) -> None:
        raw = (
            '<strong><span style="color: rgb(35, 151, 173);">In those days</span>, '
            'there also lived&nbsp;<span style="color: rgb(35, 151, 173);">an old soldier</span>'
            '&nbsp;called Jack.</strong>[sound:009.mp3]'
        )
        res = extract_card_text(raw)
        self.assertEqual(res.sentence, "In those days, there also lived an old soldier called Jack.")
        self.assertEqual(res.target_phrases, ["In those days", "an old soldier"])
        self.assertEqual(res.target_words, ["In", "those", "days", "an", "old", "soldier"])

    def test_underline_inside_global_strong(self) -> None:
        raw = "<strong><u>Off they ran</u>&nbsp;down the alleyway.</strong>[sound:42.mp3]"
        res = extract_card_text(raw)
        self.assertEqual(res.sentence, "Off they ran down the alleyway.")
        self.assertEqual(res.target_phrases, ["Off they ran"])
        self.assertEqual(res.target_words, ["Off", "they", "ran"])

    def test_partial_bold_and_strong(self) -> None:
        raw1 = "This project will&nbsp;<b>go beyond</b>&nbsp;our initial scope. [sound:x.mp3]"
        res1 = extract_card_text(raw1)
        self.assertEqual(res1.sentence, "This project will go beyond our initial scope.")
        self.assertEqual(res1.target_words, ["go", "beyond"])

        raw2 = '<div><strong></strong></div>\nShe <strong>fainted</strong> from the heat.<br> [sound:y.mp3]'
        res2 = extract_card_text(raw2)
        self.assertEqual(res2.sentence, "She fainted from the heat.")
        self.assertEqual(res2.target_words, ["fainted"])

    def test_whole_sentence_strong_has_no_specific_target(self) -> None:
        raw = "<strong>Jack’s mother was very angry.</strong>[sound:10.mp3]"
        res = extract_card_text(raw)
        self.assertEqual(res.sentence, "Jack’s mother was very angry.")
        self.assertEqual(res.target_words, [])
        self.assertTrue(res.has_sound)

    def test_no_sound_flag(self) -> None:
        res = extract_card_text("The store is on the <b>left-hand side</b>.")
        self.assertFalse(res.has_sound)
        self.assertEqual(res.target_words, ["left-hand", "side"])

    def test_chromatic_color_detection(self) -> None:
        self.assertTrue(is_chromatic_css_color("rgb(35, 151, 173)"))
        self.assertTrue(is_chromatic_css_color("rgb(0, 85, 255)"))
        self.assertTrue(is_chromatic_css_color("#2397ad"))
        self.assertTrue(is_chromatic_css_color("teal"))
        self.assertFalse(is_chromatic_css_color("rgb(51, 51, 51)"))
        self.assertFalse(is_chromatic_css_color("rgb(255, 255, 255)"))
        self.assertFalse(is_chromatic_css_color("rgb(10, 10, 10)"))
        self.assertFalse(is_chromatic_css_color("#333333"))
        self.assertFalse(is_chromatic_css_color("transparent"))

    def test_normalize_word_handles_curly_apostrophe(self) -> None:
        self.assertEqual(normalize_word("Jack’s,"), "jack's")
        self.assertEqual(normalize_word('"wouldn’t."'), "wouldn't")


if __name__ == "__main__":
    unittest.main()
