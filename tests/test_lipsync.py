# -*- coding: utf-8 -*-
"""Unit tests for the lip-sync timing core (no sound card / camera needed).

Run:  python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.lipsync import (DEFAULT_SETTINGS, audible_clock_position, clamp_settings,
                          estimate_lag_ms, mouth_target, recommended_offset_ms,
                          smooth_step, smooth_viseme)


def syllable_curve(n=800, seed=7):
    """Irregular syllable-like openness curve at 100 Hz."""
    rng = np.random.default_rng(seed)
    curve = np.zeros(n)
    t = 40
    while t < n - 60:
        width = int(rng.integers(10, 22))
        amp = float(rng.uniform(0.45, 1.0))
        curve[t:t + width] = np.maximum(curve[t:t + width], np.hanning(width) * amp)
        t += width + int(rng.integers(6, 30))
    return curve


class EstimateLagTest(unittest.TestCase):
    def test_recovers_known_positive_lag(self):
        ref = syllable_curve()
        env = np.roll(ref, 12)          # audio 120 ms later than the marks
        est = estimate_lag_ms(env, ref)
        self.assertAlmostEqual(est["lag_ms"], 120.0, delta=15.0)
        self.assertGreater(est["confidence"], 0.5)

    def test_recovers_known_negative_lag(self):
        ref = syllable_curve()
        env = np.roll(ref, -7)          # audio 70 ms earlier than the marks
        est = estimate_lag_ms(env, ref)
        self.assertAlmostEqual(est["lag_ms"], -70.0, delta=15.0)

    def test_zero_lag(self):
        ref = syllable_curve()
        est = estimate_lag_ms(ref.copy(), ref)
        self.assertAlmostEqual(est["lag_ms"], 0.0, delta=10.0)
        self.assertGreater(est["confidence"], 0.8)

    def test_noisy_envelope_still_recovers_lag(self):
        rng = np.random.default_rng(3)
        ref = syllable_curve()
        env = np.clip(np.roll(ref, 9) * rng.uniform(0.75, 1.15, len(ref))
                      + rng.normal(0, 0.02, len(ref)), 0, None)
        est = estimate_lag_ms(env, ref)
        self.assertAlmostEqual(est["lag_ms"], 90.0, delta=20.0)

    def test_silence_has_no_confidence(self):
        est = estimate_lag_ms(np.zeros(500), syllable_curve(500))
        self.assertEqual(est["confidence"], 0.0)

    def test_recommended_offset_sign(self):
        # audio lags marks by 120 ms -> advance mouth less: 60 - 120 = -60
        self.assertEqual(recommended_offset_ms(120.0), -60.0)
        # audio ahead of marks -> advance more
        self.assertEqual(recommended_offset_ms(-40.0), 100.0)
        # clamped to the slider range
        self.assertEqual(recommended_offset_ms(-900.0), 500.0)


class MouthTargetTest(unittest.TestCase):
    def setUp(self):
        self.s = clamp_settings(None)

    def test_silence_closes_mouth(self):
        self.assertEqual(mouth_target(0.01, 1.0, 0.9, 0.0, self.s), 0.0)
        self.assertEqual(mouth_target(0.9, 0.0, 0.9, 0.0, self.s), 0.0)

    def test_bilabial_closure_overrides(self):
        self.assertLessEqual(mouth_target(0.9, 1.0, 0.95, 1.0, self.s), 0.03)

    def test_wide_vowel_opens(self):
        self.assertGreater(mouth_target(0.9, 1.0, 0.95, 0.0, self.s), 0.6)

    def test_amplitude_scales(self):
        big = clamp_settings({"amplitude": 1.6})
        self.assertGreater(mouth_target(0.5, 1.0, 0.6, 0.0, big),
                           mouth_target(0.5, 1.0, 0.6, 0.0, self.s))

    def test_close_threshold_configurable(self):
        strict = clamp_settings({"close_threshold": 0.25})
        self.assertEqual(mouth_target(0.2, 1.0, 0.9, 0.0, strict), 0.0)
        self.assertGreater(mouth_target(0.2, 1.0, 0.9, 0.0, self.s), 0.0)


class SettingsAndSmoothingTest(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(DEFAULT_SETTINGS["offset_ms"], 60.0)

    def test_clamp(self):
        s = clamp_settings({"offset_ms": 9999, "amplitude": 0.01, "attack_ms": -5})
        self.assertEqual(s["offset_ms"], 500.0)
        self.assertEqual(s["amplitude"], 0.3)
        self.assertEqual(s["attack_ms"], 5.0)

    def test_attack_faster_than_release(self):
        s = clamp_settings(None)
        opened = smooth_step(0.0, 1.0, 0.02, s)
        closed = 1.0 - smooth_step(1.0, 0.0, 0.02, s)
        self.assertGreater(opened, closed)

    def test_smooth_reaches_zero(self):
        s = clamp_settings(None)
        v = 0.5
        for _ in range(200):
            v = smooth_step(v, 0.0, 0.01, s)
        self.assertEqual(v, 0.0)


class ContinuousAudioClockTest(unittest.TestCase):
    def test_pending_callback_block_and_latency_are_not_audible(self):
        # 4800 samples were queued, but the current 1024-sample callback and
        # 30 ms DAC latency are still pending at 24 kHz.
        pos = audible_clock_position(4800, 1024, 0.030, 24000)
        self.assertEqual(pos, 3056.0)  # 4800 - 1024 - 720

    def test_clock_interpolates_between_callbacks(self):
        start = audible_clock_position(4800, 1024, 0.030, 24000)
        later = audible_clock_position(4800, 1024, 0.030, 24000,
                                       elapsed_since_callback=0.010)
        self.assertEqual(later - start, 240.0)

    def test_preroll_can_be_negative(self):
        self.assertLess(audible_clock_position(-6000, 1024, 0.03, 24000), 0.0)


class PhonemeResponsiveSmoothingTest(unittest.TestCase):
    def test_bilabial_closure_is_fast(self):
        settings = clamp_settings(None)
        cur = {"open": 0.8, "round": 0.2, "wide": 0.2,
               "close": 0.0, "teeth": 0.0, "width": 1.0}
        tgt = {"open": 0.0, "round": 0.0, "wide": 0.0,
               "close": 1.0, "teeth": 0.0, "width": 1.0}
        out = cur
        for _ in range(2):  # 32 ms: well inside one 25 fps neural frame
            out = smooth_viseme(out, tgt, 0.016, settings)
        self.assertLess(out["open"], 0.12)
        self.assertGreater(out["close"], 0.95)

    def test_pause_closes_faster_than_legacy_release(self):
        settings = clamp_settings(None)
        cur = {"open": 0.7, "round": 0.0, "wide": 0.2,
               "close": 0.0, "teeth": 0.0, "width": 1.0}
        tgt = {"open": 0.0, "round": 0.0, "wide": 0.0,
               "close": 0.0, "teeth": 0.0, "width": 1.0}
        out = cur
        for _ in range(3):  # 48 ms
            out = smooth_viseme(out, tgt, 0.016, settings)
        legacy = smooth_step(0.7, 0.0, 0.048, settings)
        self.assertLess(out["open"], legacy * 0.5)


if __name__ == "__main__":
    unittest.main()
