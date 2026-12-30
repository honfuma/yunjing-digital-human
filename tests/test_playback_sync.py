# -*- coding: utf-8 -*-
"""Playback-driver clock integration tests; no sound card is required."""
import os
import sys
import threading
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.drivers import PlaybackDriver


def bare_driver(sample_count=48000):
    d = PlaybackDriver.__new__(PlaybackDriver)
    d.sr = 24000
    d.samples = np.zeros(sample_count, dtype=np.float32)
    d.n = sample_count
    d.loop = False
    d.gain = 1.0
    d.stop_evt = threading.Event()
    d._src_lock = threading.Lock()
    d._cursor = 0
    d._played = 0
    d._latency_sec = 0.0
    d._clock_anchor_pos = 0.0
    d._clock_anchor_time = 0.0
    d._clock_callback_frames = 0
    d._stream = None
    d.audio_ok = True
    return d


class PlaybackClockIntegrationTest(unittest.TestCase):
    def test_positions_use_continuous_callback_anchor(self):
        d = bare_driver()
        d._clock_anchor_pos = 3056.0
        d._clock_anchor_time = 100.0
        audible, mouth, settings = d._positions(0.0, now=100.010)
        self.assertEqual(audible, 3296)  # 10 ms = 240 samples
        self.assertEqual(mouth - audible,
                         round(settings["offset_ms"] * d.sr / 1000.0))

    def test_trailing_silence_advances_output_timeline(self):
        d = bare_driver()
        # Only 512 speech samples remain in a 1024-frame callback.
        d._cursor = d.n - 512
        d._played = d.n - 512
        out = np.ones((1024, 1), dtype=np.float32)
        timing = SimpleNamespace(outputBufferDacTime=1.03, currentTime=1.0)
        d._callback(out, 1024, timing, None)
        self.assertEqual(d._played, d.n + 512)
        self.assertEqual(d._clock_callback_frames, 1024)
        self.assertTrue(np.all(out[512:] == 0.0))
        # 30 ms latency is 720 samples; the whole callback remains pending.
        self.assertEqual(d._clock_anchor_pos, d.n + 512 - 1024 - 720)


if __name__ == "__main__":
    unittest.main()
