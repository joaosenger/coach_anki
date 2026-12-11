from __future__ import annotations

import unittest

from addon.shortcuts import normalize_shortcut, validate_shortcut


class TestShortcuts(unittest.TestCase):
    def test_normalize_case_and_modifier_order(self) -> None:
        self.assertEqual(normalize_shortcut("ctrl+r"), "Ctrl+R")
        self.assertEqual(normalize_shortcut("shift+ctrl+g"), "Ctrl+Shift+G")
        self.assertEqual(normalize_shortcut("alt+f8"), "Alt+F8")
        self.assertEqual(normalize_shortcut("space"), "Space")

    def test_valid_non_conflicting_shortcuts(self) -> None:
        for sc in ("Ctrl+R", "Ctrl+G", "Alt+Shift+R", "F8"):
            res = validate_shortcut(sc)
            self.assertTrue(res.ok, sc)
            self.assertIsNone(res.conflict_description, sc)

    def test_detects_anki_reviewer_conflicts(self) -> None:
        for sc in ("R", "Space", "1", "Ctrl+Z", "Shift+V"):
            res = validate_shortcut(sc)
            self.assertTrue(res.ok)
            self.assertIsNotNone(res.conflict_description, sc)

    def test_rejects_empty_and_multi_chord(self) -> None:
        empty = validate_shortcut("   ")
        self.assertFalse(empty.ok)

        multi = validate_shortcut("Ctrl+K, Ctrl+R")
        self.assertFalse(multi.ok)

        mods_only = validate_shortcut("Ctrl+Shift")
        self.assertFalse(mods_only.ok)


if __name__ == "__main__":
    unittest.main()
