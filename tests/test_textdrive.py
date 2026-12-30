# -*- coding: utf-8 -*-
"""v1.5.0 tests: text-driven lip sync, queue ops, product matching."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.lipsync import clamp_settings
from core.textdrive import (build_text_timeline, move_item, partition_queue,
                            script_matches_product, text_mouth_target,
                            timeline_curves, unit_at)

MARKS = [{"t": 0.10, "d": 0.60, "w": "爸爸妈妈"},
         {"t": 0.90, "d": 0.45, "w": "买面包"},
         {"t": 1.60, "d": 0.40, "w": "大家好"}]
TEXT = "爸爸妈妈，买面包。大家好！"


class TextTimelineTest(unittest.TestCase):
    def setUp(self):
        self.tl = build_text_timeline(TEXT, MARKS, 2.2)
        self.settings = clamp_settings(None)

    def test_units_cover_text_with_indices(self):
        idx = [u["index"] for u in self.tl["units"]]
        self.assertEqual(idx, sorted(idx))
        self.assertEqual("".join(u["ch"] for u in self.tl["units"]), TEXT)
        self.assertFalse(self.tl["estimated"])

    def test_mouth_and_highlight_same_character(self):
        # at any time, the highlighted unit is the one whose mouth curve
        # is active: gate on inside char units, off in pauses
        _open, _closure, gate = timeline_curves(self.tl, 220)
        for t10 in range(0, 220, 7):
            t = t10 / 100.0
            unit = unit_at(self.tl, t)
            if unit and unit["kind"] == "char" and unit["start"] + 0.03 < t < unit["end"] - 0.03:
                self.assertGreater(gate[t10], 0.5, f"t={t} unit={unit}")
                self.assertEqual(TEXT[unit["index"]], unit["ch"])

    def test_bilabial_chars_close(self):
        for ch in "爸妈买包":
            unit = next(u for u in self.tl["units"] if u["ch"] == ch)
            self.assertEqual(unit["closure"], 1.0, ch)
            target = text_mouth_target(unit["openness"], unit["closure"], 1.0, self.settings)
            self.assertLessEqual(target, 0.03, ch)

    def test_punctuation_pause_closes_mouth(self):
        _open, _closure, gate = timeline_curves(self.tl, 220)
        comma = next(u for u in self.tl["units"] if u["ch"] == "，")
        mid = int((comma["start"] + comma["end"]) / 2 * 100)
        self.assertEqual(gate[mid], 0.0)
        self.assertEqual(text_mouth_target(0.0, 0.0, 0.0, self.settings), 0.0)
        self.assertEqual(unit_at(self.tl, (comma["start"] + comma["end"]) / 2)["kind"], "pause")

    def test_wide_vowel_opens_without_audio(self):
        unit = next(u for u in self.tl["units"] if u["ch"] == "大")
        target = text_mouth_target(unit["openness"], 0.0, 1.0, self.settings)
        self.assertGreater(target, 0.6)

    def test_estimated_timeline_without_marks(self):
        tl = build_text_timeline("欢迎来到直播间。", [], 2.0)
        self.assertTrue(tl["estimated"])
        self.assertEqual("".join(u["ch"] for u in tl["units"]), "欢迎来到直播间。")
        self.assertLess(tl["units"][0]["start"], 0.2)
        self.assertLessEqual(tl["units"][-1]["end"], 2.0)

    def test_drive_mode_default_text_and_switchable(self):
        self.assertEqual(clamp_settings(None)["drive_mode"], "text")
        self.assertEqual(clamp_settings({"drive_mode": "audio"})["drive_mode"], "audio")
        self.assertEqual(clamp_settings({"drive_mode": "bogus"})["drive_mode"], "text")


class QueueAndProductTest(unittest.TestCase):
    def setUp(self):
        self.chair = {"id": "p1", "name": "办公椅"}
        self.desk = {"id": "p2", "name": "办公桌"}
        self.items = [
            {"id": "a", "title": "椅子介绍", "product_id": "p1"},
            {"id": "b", "title": "桌子介绍", "product_id": "p2"},
            {"id": "c", "title": "通用开场", "product_id": None},
        ]
        self.names = {"p1": "办公椅", "p2": "办公桌"}

    def test_generic_always_matches(self):
        self.assertTrue(script_matches_product({"product_id": None}, None))
        self.assertTrue(script_matches_product({"product_id": "p1"}, "p1"))
        self.assertFalse(script_matches_product({"product_id": "p1"}, "p2"))
        self.assertFalse(script_matches_product({"product_id": "p1"}, None))

    def test_mismatched_held_with_reason(self):
        playable, held = partition_queue(self.items, self.chair, self.names)
        self.assertEqual([i["id"] for i in playable], ["a", "c"])
        self.assertEqual([i["id"] for i in held], ["b"])
        self.assertIn("办公桌", held[0]["held_reason"])
        self.assertIn("办公椅", held[0]["held_reason"])

    def test_switch_product_refilters(self):
        _playable, held = partition_queue(self.items, self.chair, self.names)
        remaining = [i for i in self.items if i["id"] == "c"] + held
        playable2, held2 = partition_queue(remaining, self.desk, self.names)
        self.assertEqual([i["id"] for i in playable2], ["c", "b"])
        self.assertEqual(held2, [])
        self.assertNotIn("held_reason", playable2[1])

    def test_reorder_move(self):
        out = move_item(self.items, 2, 0)
        self.assertEqual([i["id"] for i in out], ["c", "a", "b"])
        out = move_item(self.items, 0, 99)
        self.assertEqual([i["id"] for i in out], ["b", "c", "a"])
        self.assertEqual(move_item(self.items, 9, 0), self.items)


if __name__ == "__main__":
    unittest.main()
