# -*- coding: utf-8 -*-
"""神经引擎优化单测：静音帧检测/跳过计划、ROI alpha 混合、去抖默认值。"""
import os
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.neural_engine import (  # noqa: E402
    MuseTalkBackend, active_batch_positions, blend_preserve_alpha,
    composite_face_bgra, detect_silent_frames,
)


def _write_wav(path, segments, sr=16000):
    """segments: [(秒, 振幅0..1或0静音), ...]"""
    chunks = []
    for dur, amp in segments:
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float32) / sr
        wave_data = (np.sin(2 * np.pi * 220 * t) * amp * 32767).astype("<i2")
        chunks.append(wave_data)
    data = np.concatenate(chunks) if chunks else np.zeros(0, dtype="<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(data.tobytes())


class SilenceSkipTest(unittest.TestCase):
    def test_detect_pause_run_and_keep_short_gaps(self):
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "a.wav"
            # 25fps: 0.4s 有声(10帧) + 0.2s 静音(5帧) + 0.4s 有声(10帧)
            _write_wav(wav, [(0.4, 0.5), (0.2, 0.0), (0.4, 0.5)])
            flags = detect_silent_frames(wav, fps=25)
            self.assertEqual(len(flags), 25)
            self.assertTrue(all(not f for f in flags[:9]))
            self.assertTrue(all(flags[10:15]))
            self.assertTrue(all(not f for f in flags[16:]))

    def test_single_quiet_frame_not_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "b.wav"
            _write_wav(wav, [(0.32, 0.5), (0.04, 0.0), (0.4, 0.5)])
            flags = detect_silent_frames(wav, fps=25, min_run=2)
            # 单个静音帧（0.04s）不足以构成停顿，保留神经重绘
            self.assertFalse(any(flags))

    def test_all_silent_marks_all_skip(self):
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "c.wav"
            _write_wav(wav, [(0.4, 0.0)])
            self.assertTrue(all(detect_silent_frames(wav, fps=25)))

    def test_active_batch_positions(self):
        silent = [False, True, True, False, False, True]
        self.assertEqual(active_batch_positions(0, 3, silent), [0])
        self.assertEqual(active_batch_positions(3, 3, silent), [0, 1])
        self.assertEqual(active_batch_positions(1, 2, None), [0, 1])
        self.assertEqual(active_batch_positions(5, 3, silent), [1, 2])

    def test_backend_opt_defaults(self):
        b = MuseTalkBackend(Path("x") / "models")
        self.assertTrue(b.skip_silence)
        self.assertGreater(b.dejitter, 0.0)
        self.assertLess(b.dejitter, 1.0)


class CompositeFaceTest(unittest.TestCase):
    @staticmethod
    def _official(orig, face, face_box, mask, crop_box):
        from PIL import Image
        x, y, x1, y1 = [int(v) for v in face_box]
        x_s, y_s, x_e, y_e = [int(v) for v in crop_box]
        body = Image.fromarray(orig[:, :, :3][:, :, ::-1])
        fimg = Image.fromarray(face[:, :, :3][:, :, ::-1])
        face_large = body.crop((x_s, y_s, x_e, y_e))
        mask_image = Image.fromarray(mask).convert("L")
        face_large.paste(fimg, (x - x_s, y - y_s))
        body.paste(face_large, (x_s, y_s), mask_image)
        arr = np.array(body)[:, :, ::-1]
        out = orig.copy()
        out[:, :, :3] = arr
        return out

    def test_matches_official_pil_blending_and_preserves_alpha(self):
        rng = np.random.default_rng(11)
        orig = rng.integers(0, 256, (200, 180, 4), dtype=np.uint8)
        face_box = (60, 50, 140, 120)
        crop_box = (20, 10, 180, 160)
        face = rng.integers(0, 256, (70, 80, 3), dtype=np.uint8)
        mask = np.zeros((150, 160), dtype=np.uint8)
        mask[30:110, 35:125] = 255
        got = composite_face_bgra(orig, face, face_box, mask, crop_box)
        exp = self._official(orig, face, face_box, mask, crop_box)
        np.testing.assert_allclose(got[:, :, :3].astype(int),
                                   exp[:, :, :3].astype(int), atol=1)
        np.testing.assert_array_equal(got[:, :, 3], orig[:, :, 3])

    def test_crop_box_can_extend_outside_frame(self):
        rng = np.random.default_rng(13)
        orig = rng.integers(0, 256, (120, 140, 4), dtype=np.uint8)
        face_box = (20, 15, 80, 95)
        crop_box = (-10, -5, 110, 110)
        face = rng.integers(0, 256, (80, 60, 3), dtype=np.uint8)
        mask = np.zeros((115, 120), dtype=np.uint8)
        mask[20:100, 30:90] = 200
        # 逐帧人脸实际位于 frame 坐标，mask 局部坐标从 crop 原点算起
        got = composite_face_bgra(orig, face, face_box, mask, crop_box)
        exp = self._official(orig, face, face_box, mask, crop_box)
        np.testing.assert_allclose(got[:, :, :3].astype(int),
                                   exp[:, :, :3].astype(int), atol=1)
        np.testing.assert_array_equal(got[:, :, 3], orig[:, :, 3])


class RoiBlendTest(unittest.TestCase):
    @staticmethod
    def _old_blend(orig, red, mask):
        out = orig.copy()
        src = red[:, :, :3].astype(np.float32)
        if mask is None:
            out[:, :, :3] = np.clip(src, 0, 255).astype(np.uint8)
        else:
            m = np.asarray(mask).astype(np.float32)
            if m.ndim == 2:
                m = m[:, :, None]
            if m.max(initial=0) > 1.0:
                m = m / 255.0
            m = np.clip(m, 0.0, 1.0)
            base = orig[:, :, :3].astype(np.float32)
            out[:, :, :3] = np.clip(base * (1.0 - m) + src * m, 0, 255).astype(np.uint8)
        out[:, :, 3] = orig[:, :, 3]
        return out

    def test_masked_roi_matches_full_frame_blend(self):
        rng = np.random.default_rng(7)
        orig = rng.integers(0, 256, (120, 160, 4), dtype=np.uint8)
        red = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
        mask = np.zeros((120, 160), dtype=np.uint8)
        mask[40:80, 50:95] = 255
        mask[40:44, 50:95] = 128
        got = blend_preserve_alpha(orig, red, mask)
        exp = self._old_blend(orig, red, mask)
        np.testing.assert_array_equal(got, exp)
        np.testing.assert_array_equal(got[:, :, 3], orig[:, :, 3])

    def test_mask_outside_area_is_untouched(self):
        orig = np.full((40, 50, 4), 10, dtype=np.uint8)
        orig[:, :, 3] = 200
        red = np.full((40, 50, 3), 250, dtype=np.uint8)
        mask = np.zeros((40, 50), dtype=np.float32)
        mask[10:20, 10:20] = 0.5
        got = blend_preserve_alpha(orig, red, mask)
        self.assertTrue(np.all(got[:10, :, :3] == 10))
        self.assertTrue(np.all(got[:, :10, :3] == 10))
        self.assertTrue(np.allclose(got[10:20, 10:20, :3], 130, atol=1))
        self.assertTrue(np.all(got[:, :, 3] == 200))

    def test_mask_none_fast_copy_matches(self):
        rng = np.random.default_rng(3)
        orig = rng.integers(0, 256, (30, 40, 4), dtype=np.uint8)
        red = rng.integers(0, 256, (30, 40, 3), dtype=np.uint8)
        got = blend_preserve_alpha(orig, red)
        np.testing.assert_array_equal(got[:, :, :3], red)
        np.testing.assert_array_equal(got[:, :, 3], orig[:, :, 3])
        # 入参不能被修改
        self.assertEqual(orig.shape, (30, 40, 4))


class _FakeTensor:
    dtype = "float16"

    def __init__(self, rows, device="cuda"):
        self.rows = [int(r) for r in rows]
        self.device = device

    @property
    def shape(self):
        return (len(self.rows), 1)

    def index_select(self, dim, index):
        return _FakeTensor([self.rows[int(k)] for k in index.rows],
                           device=self.device)

    def __getitem__(self, sl):
        if isinstance(sl, slice):
            return _FakeTensor(self.rows[sl], device=self.device)
        return self.rows[sl]

    def __setitem__(self, sl, other):
        if isinstance(sl, slice):
            self.rows[sl] = list(other.rows)
        else:
            self.rows[sl] = int(other)

    def to(self, device=None, dtype=None):
        return self

    def __len__(self):
        return len(self.rows)


class _FakeCtx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _FakeTorch:
    long = "long"

    def inference_mode(self):
        return _FakeCtx()

    def no_grad(self):
        return _FakeCtx()

    def tensor(self, data, device=None, dtype=None):
        return _FakeTensor(data, device="cuda")

    def zeros(self, shape, dtype=None, device=None):
        return _FakeTensor([0] * int(shape[0]), device="cuda")


class _FakeUNetModel:
    dtype = "float16"

    def __init__(self):
        self.calls = []

    def __call__(self, latent_batch, timesteps, encoder_hidden_states=None):
        self.calls.append(list(latent_batch.rows))
        from types import SimpleNamespace
        return SimpleNamespace(sample=encoder_hidden_states)


class _FakeVAE:
    def decode_latents(self, pred):
        return [np.full((40, 50, 3), (r % 200) + 20, dtype=np.uint8)
                for r in pred.rows]


class _FakeAudioProc:
    def __init__(self, total):
        self.total = total

    def get_audio_feature(self, wav_path, weight_dtype=None):
        return (["feat"], 16000)

    def get_whisper_chunk(self, whisper_input_features, device=None,
                          weight_dtype=None, whisper=None,
                          librosa_length=None, fps=25,
                          audio_padding_length_left=2,
                          audio_padding_length_right=2):
        return [_FakeTensor([i]) for i in range(self.total)]


class _FakeUtils:
    @staticmethod
    def datagen(whisper_chunks, vae_encode_latents, batch_size=8,
                delay_frame=0, device="cuda"):
        for i in range(0, len(whisper_chunks), batch_size):
            chunk = whisper_chunks[i:i + batch_size]
            latent_rows = [(i + k) % len(vae_encode_latents)
                           for k in range(len(chunk))]
            yield _FakeTensor([c.rows[0] for c in chunk]), \
                _FakeTensor(latent_rows)


class MuseTalkInferLoopTest(unittest.TestCase):
    """不依赖 torch/GPU 的推理主循环测试：静音跳过 + 批内切片 + ROI 合成。"""

    def _run(self, wav_segments, skip_silence=True):
        from core.neural_engine import AvatarPrep, FrameRingBuffer
        backend = MuseTalkBackend(
            Path("x") / "models", batch_size=8, root="x",
            skip_silence=skip_silence, dejitter=0.0, face_sharpen=0.0)
        backend._loaded = True
        backend._mods = {"torch": _FakeTorch(), "utils": _FakeUtils}
        unet_model = _FakeUNetModel()
        backend._unet = type("U", (), {"model": unet_model})()
        backend._vae = _FakeVAE()
        backend._pe = lambda x: x
        total = int(round(sum(d for d, _ in wav_segments) * 25))
        backend._audio_processor = _FakeAudioProc(total)
        H, W = 120, 160
        frames = [np.full((H, W, 4), 1, np.uint8),
                  np.full((H, W, 4), 2, np.uint8)]
        frames[0][:, :, 3] = 255
        frames[1][:, :, 3] = 255
        mask = np.full((100, 120), 255, np.uint8)
        prep = AvatarPrep(
            avatar_id="a", cache_key="k", frame_count=2,
            latents=[_FakeTensor([0]), _FakeTensor([1])],
            coords=[(10, 5, 70, 65), (12, 6, 72, 66)],
            masks=[mask, mask],
            mask_coords=[(0, 0, 120, 100), (0, 0, 120, 100)],
            frames=frames, shape=(H, W, 4), ready=True)
        emitted = []
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "u.wav"
            _write_wav(wav, wav_segments)
            n = backend.infer_utterance(
                prep, str(wav), FrameRingBuffer(fps=25),
                threading.Event(),
                frame_sink=lambda pts, img: emitted.append((pts, img)) or True)
        return backend, unet_model, emitted, prep, n

    def test_mixed_batch_skips_silence_and_keeps_all_frames(self):
        backend, unet, emitted, prep, n = self._run(
            [(0.64, 0.5), (0.24, 0.0), (0.12, 0.5)])  # 16 有声 + 6 静音 + 3 有声
        self.assertEqual(n, 25)
        self.assertEqual(len(emitted), 25)
        self.assertEqual(backend.last_infer_stats["skipped_silent"], 6)
        self.assertEqual(backend.last_infer_stats["active_frames"], 19)
        # 静音帧 16..21 直接复用待机帧
        for i in range(16, 22):
            self.assertTrue(np.array_equal(emitted[i][1], prep.frames[i % 2]))
        # 有声帧走神经重绘（人脸区域被替换为 VAE 输出色块）
        for i in (0, 15, 22, 24):
            img = emitted[i][1]
            self.assertNotEqual(int(img[30, 30, 0]), int(prep.frames[i % 2][30, 30, 0]))
            self.assertTrue(np.all(img[:, :, 3] == 255))   # alpha 保留
        # 有效帧各批 8/8/2/1，UNet 前按 4 的倍数 pad 到 8/8/4/4
        self.assertEqual([len(c) for c in unet.calls], [8, 8, 4, 4])
        # pts 连续 1/25
        self.assertAlmostEqual(emitted[1][0], 1 / 25)
        self.assertEqual(emitted[0][1].shape, (120, 160, 4))

    def test_skip_silence_off_keeps_full_batches(self):
        backend, unet, emitted, _prep, n = self._run(
            [(0.64, 0.5), (0.24, 0.0), (0.12, 0.5)], skip_silence=False)
        self.assertEqual(n, 25)
        self.assertEqual(backend.last_infer_stats["skipped_silent"], 0)
        # 关闭静音跳过：每批 8/8/8/1 帧，UNet 前 pad 到 4 的倍数 8/8/8/4
        self.assertEqual([len(c) for c in unet.calls], [8, 8, 8, 4])


if __name__ == "__main__":
    unittest.main()