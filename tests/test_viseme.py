# -*- coding: utf-8 -*-
"""v1.6.0 tests: multi-dimensional viseme mapping + mouth-width geometry."""
import os
import sys
import importlib.util
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.lipsync import clamp_settings, smooth_viseme
from core.textdrive import (build_text_timeline, text_viseme_target,
                            timeline_viseme_curves, viseme_for)


class VisemeMappingTest(unittest.TestCase):
    def test_round_finals_are_round_not_wide_open(self):
        for fin in ("o", "ou", "uo", "u", "v"):
            v = viseme_for("", fin)
            self.assertGreaterEqual(v["round"], 0.85, fin)
            self.assertLessEqual(v["open"], 0.42, fin)   # not a half-open "a"
            self.assertEqual(v["wide"], 0.0, fin)

    def test_a_is_open_but_converged(self):
        v = viseme_for("", "a")
        self.assertGreater(v["open"], 0.6)
        self.assertLessEqual(v["open"], 0.75)            # normal speech cap
        self.assertEqual(v["round"], 0.0)

    def test_i_is_wide_flat(self):
        v = viseme_for("", "i")
        self.assertGreaterEqual(v["wide"], 0.8)
        self.assertLessEqual(v["open"], 0.3)

    def test_bilabial_close_and_labiodental_teeth(self):
        self.assertEqual(viseme_for("b", "a")["close"], 1.0)
        self.assertEqual(viseme_for("m", "a")["close"], 1.0)
        self.assertEqual(viseme_for("f", "a")["teeth"], 1.0)
        self.assertEqual(viseme_for("d", "a")["close"], 0.0)

    @unittest.skipUnless(importlib.util.find_spec("pypinyin"),
                         "pypinyin not installed in this environment")
    def test_curves_carry_round_dimension(self):
        tl = build_text_timeline("我去学校。", None, 1.6)
        curves = timeline_viseme_curves(tl, 160)
        self.assertGreater(float(curves["round"].max()), 0.8)
        # punctuation tail: gate shut, mouth closed
        self.assertEqual(float(curves["gate"][-1]), 0.0)
        self.assertEqual(float(curves["open"][-1]), 0.0)

    def test_target_applies_round_strength_and_width(self):
        s = clamp_settings({"round_strength": 1.5, "mouth_width": 0.85})
        t = text_viseme_target(viseme_for("", "o"), 1.0, s)
        self.assertEqual(t["round"], 1.0)                # 0.85*1.5 clamped
        self.assertEqual(t["width"], 0.85)
        self.assertLessEqual(t["open"], 0.45)
        s0 = clamp_settings({"round_strength": 0.0})
        self.assertEqual(text_viseme_target(viseme_for("", "u"), 1.0, s0)["round"], 0.0)

    def test_settings_clamp_new_keys(self):
        s = clamp_settings({"round_strength": 99, "mouth_width": 0.1})
        self.assertEqual(s["round_strength"], 1.6)
        self.assertEqual(s["mouth_width"], 0.7)
        self.assertEqual(clamp_settings(None)["round_strength"], 1.0)
        self.assertEqual(clamp_settings(None)["mouth_width"], 1.0)

    def test_smooth_viseme_glides_round(self):
        s = clamp_settings(None)
        cur = {"open": 0.0, "round": 0.0, "wide": 0.0, "close": 0.0, "teeth": 0.0, "width": 1.0}
        tgt = dict(cur, open=0.3, round=1.0)
        out = smooth_viseme(cur, tgt, 0.016, s)
        self.assertGreater(out["round"], 0.0)
        self.assertLess(out["round"], 1.0)               # glides, no snap


class MouthGeometryTest(unittest.TestCase):
    """Round viseme must numerically narrow the mouth vs a/i (renderer)."""

    @classmethod
    def setUpClass(cls):
        try:
            import cv2  # noqa: F401
        except Exception:
            raise unittest.SkipTest("cv2 unavailable")
        from core import assets
        from core.renderer import AvatarPack
        cls.pack = AvatarPack(assets.get_avatar_meta("zhixia"))

    def test_round_narrows_mouth(self):
        w_a = self.pack.mouth_width_px(viseme_for("", "a"))
        w_o = self.pack.mouth_width_px({"open": 0.30, "round": 0.5, "wide": 0.0})
        w_u = self.pack.mouth_width_px(viseme_for("", "u"))
        w_i = self.pack.mouth_width_px(viseme_for("", "i"))
        self.assertLess(w_o, w_a - 15)
        self.assertLess(w_u, w_o - 10)
        self.assertGreater(w_i, w_a)

    def test_compose_shapes_differ(self):
        import numpy as np
        a = self.pack.compose(dict(viseme_for("", "a"), width=1.0), 0.0)
        u = self.pack.compose(dict(viseme_for("", "u"), width=1.0), 0.0)
        self.assertEqual(a.shape, u.shape)
        cx, cy = int(self.pack.mx), int(self.pack.my)
        roi_a = a[cy - 60:cy + 90, cx - 110:cx + 110].astype(int)
        roi_u = u[cy - 60:cy + 90, cx - 110:cx + 110].astype(int)
        self.assertGreater(float(np.abs(roi_a - roi_u).mean()), 3.0)


if __name__ == "__main__":
    unittest.main()
