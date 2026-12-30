# -*- coding: utf-8 -*-
"""神经口型引擎单元测试（mock 推理，无需 torch/显卡）。

前 10 个用例移植自原型 test_neural_engine.py，另加降级阶梯、
alpha 保留、形象缓存落盘、worker 协议（注入 mock backend）。

Run:  python -m unittest tests.test_neural_engine -v
"""
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.neural_engine import (  # noqa: E402
    MODEL_MANIFEST, TOTAL_DOWNLOAD_BYTES, DegradationController, EngineState,
    FallbackPolicy, FrameRingBuffer, MockBackend, MuseTalkBackend,
    NeuralLipEngine, NeuralUnavailableError, avatar_cache_key,
    blend_preserve_alpha, check_model_files, pingpong, probe_engine,
    read_cached_frames, write_idle_frames,
)
from core.neural_worker import NeuralWorker  # noqa: E402


def _make_fake_models(root: Path) -> None:
    for m in MODEL_MANIFEST:
        p = root / m.rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            f.truncate(m.size)  # 稀疏文件，只占逻辑大小


class PrototypePortTest(unittest.TestCase):
    """原型 10 测试原样移植（import 路径适配 core.neural_engine）。"""

    def test_manifest_total_size(self):
        assert 4.3e9 < TOTAL_DOWNLOAD_BYTES < 4.5e9
        paths = [m.rel_path for m in MODEL_MANIFEST]
        assert "musetalkV15/unet.pth" in paths
        assert not any("syncnet" in p for p in paths)

    def test_check_missing_and_corrupt(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            missing, corrupt = check_model_files(root)
            assert len(missing) == len(MODEL_MANIFEST) and not corrupt
            _make_fake_models(root)
            missing, corrupt = check_model_files(root)
            assert not missing and not corrupt
            victim = root / "whisper/config.json"
            victim.write_bytes(b"{}")
            missing, corrupt = check_model_files(root)
            assert corrupt == ["whisper/config.json"]

    def test_probe_unavailable_without_models(self):
        with tempfile.TemporaryDirectory() as d:
            r = probe_engine(d)
            assert r.state is EngineState.UNAVAILABLE
            assert not r.usable
            assert len(r.missing_files) == len(MODEL_MANIFEST)

    def test_probe_degraded_when_models_ok_but_no_torch(self):
        with tempfile.TemporaryDirectory() as d:
            _make_fake_models(Path(d))
            r = probe_engine(d)
            assert r.state in (EngineState.DEGRADED, EngineState.READY)

    def test_avatar_cache_key_stable_and_sensitive(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "base.png"
            f.write_bytes(b"x" * 1000)
            k1 = avatar_cache_key("zhixia", [f])
            k2 = avatar_cache_key("zhixia", [f])
            k3 = avatar_cache_key("zhixia", [f], bbox_shift=-5)
            assert k1 == k2 and k1 != k3

    def test_ring_buffer_start_watermark_and_late_drop(self):
        buf = FrameRingBuffer(fps=25, start_buffer_frames=3)
        assert not buf.can_start_audio
        for i in range(3):
            assert buf.put(pts=i / 25, image=f"f{i}")
        assert buf.can_start_audio
        assert buf.take_for_time(1.0) is None
        assert buf.dropped_late == 3 and buf.underruns == 1
        buf.put(pts=1.0, image="now")
        frame = buf.take_for_time(1.0)
        assert frame is not None and frame.image == "now"

    def test_ring_buffer_selects_nearest_not_systematically_future(self):
        buf = FrameRingBuffer(fps=25, start_buffer_frames=1)
        buf.put(0.00, "past")
        buf.put(0.04, "future")
        # 19 ms is closer to 0 ms; the old whole-frame threshold also did this.
        assert buf.take_for_time(0.019).image == "past"
        buf.put(0.04, "future")
        buf.put(0.08, "next")
        # 21 ms is closer to 40 ms, but must not jump a whole 40 ms frame early.
        assert buf.take_for_time(0.021).image == "future"

    def test_fallback_policy_thresholds(self):
        p = FallbackPolicy(max_consecutive_underruns=3, max_failed_utterances=2)
        assert p.on_underrun() is False
        p.on_frame_ok()
        assert p.on_underrun() is False
        assert p.on_underrun() is False
        assert p.on_underrun() is True
        assert not p.session_disabled
        p.on_utterance_start()
        for _ in range(3):
            p.on_underrun()
        assert p.session_disabled

    def test_engine_end_to_end_with_mock(self):
        with tempfile.TemporaryDirectory() as d:
            _make_fake_models(Path(d))
            engine = NeuralLipEngine(d, backend=MockBackend(fps=25))
            assert engine.enabled
            assert engine.set_avatar("zhixia", idle_frames=["a", "b"])
            assert engine.start_utterance("dummy.wav")
            deadline = time.time() + 5
            while not engine.buffer.can_start_audio and time.time() < deadline:
                time.sleep(0.01)
            assert engine.buffer.can_start_audio
            img = engine.frame_for_time(0.0)
            assert img == "frame-0"
            engine.stop_utterance()
            st = engine.status()
            assert st["state"] in ("degraded", "ready")
            assert st["download_bytes"] == TOTAL_DOWNLOAD_BYTES

    def test_engine_disabled_without_backend(self):
        with tempfile.TemporaryDirectory() as d:
            _make_fake_models(Path(d))
            engine = NeuralLipEngine(d, backend=None)
            assert not engine.enabled
            assert engine.start_utterance("x.wav") is False
            assert engine.frame_for_time(0.0) is None

    def test_mock_backend_cancel(self):
        backend = MockBackend(fps=25, frame_delay=0.01)
        prep = backend.prepare_avatar("a", ["x"])
        buf = FrameRingBuffer(fps=25)
        cancel = threading.Event()
        cancel.set()
        assert backend.infer_utterance(prep, "x.wav", buf, cancel,
                                       duration_sec=2.0) == 0


class DegradationLadderTest(unittest.TestCase):
    def test_batch_up_then_20fps_then_fallback_then_session_disable(self):
        policy = FallbackPolicy(max_consecutive_underruns=25,
                                max_failed_utterances=3)
        ctl = DegradationController(policy, base_batch=8, max_batch=16,
                                    start_buffer_frames=12)
        # 缓冲水位持续低（<6）3 次 → ① batch 上调请求
        action = None
        for _ in range(3):
            action = ctl.observe(buffered=2)
        self.assertEqual(action.level, 1)
        self.assertEqual(action.requested_batch, 12)
        self.assertFalse(action.fallback)
        # 欠载累计 → ② 20fps 复用
        for _ in range(5):
            action = ctl.observe(buffered=0, underrun=True)
        self.assertEqual(action.level, 2)
        self.assertEqual(action.output_fps, 20)
        self.assertTrue(action.reuse_last_frame)
        # 连续欠载达 25 → ③ 本句回退
        for _ in range(20):
            action = ctl.observe(buffered=0, underrun=True)
        self.assertEqual(action.level, 3)
        self.assertTrue(action.fallback)
        self.assertFalse(policy.session_disabled)
        # 再失败 2 句 → ④ 本场禁用（连续 3 句）
        for _ in range(2):
            policy.on_utterance_start()
            ctl.reset_utterance()
            for _ in range(25):
                ctl.observe(buffered=0, underrun=True)
        self.assertTrue(policy.session_disabled)

    def test_engine_applies_batch_request_and_reuses_frame(self):
        with tempfile.TemporaryDirectory() as d:
            _make_fake_models(Path(d))
            backend = MockBackend(fps=25, frame_shape=(4, 4, 4))
            engine = NeuralLipEngine(d, backend=backend)
            self.assertTrue(engine.set_avatar(
                "zhixia", [np.zeros((4, 4, 4), np.uint8)]))
            self.assertTrue(engine.start_utterance("x.wav", utterance_id="u1"))
            self.assertTrue(engine.wait_buffer(5))
            first = engine.frame_for_time(0.0, utterance_id="u1")
            self.assertIsNotNone(first)
            # 进入 20fps 降级后，复用窗口内返回同一帧且不算欠载
            engine.degradation.level = 2
            underruns = engine.buffer.underruns
            reused = engine.frame_for_time(0.01, utterance_id="u1")
            self.assertIs(reused, first)
            self.assertEqual(engine.buffer.underruns, underruns)
            engine.stop_utterance()

    def test_utterance_id_mismatch_returns_none(self):
        with tempfile.TemporaryDirectory() as d:
            _make_fake_models(Path(d))
            engine = NeuralLipEngine(d, backend=MockBackend(frame_shape=(4, 4, 4)))
            engine.set_avatar("a", [np.zeros((4, 4, 4), np.uint8)])
            engine.start_utterance("x.wav", utterance_id="u1")
            engine.wait_buffer(5)
            self.assertIsNone(engine.frame_for_time(0.0, utterance_id="other"))
            engine.stop_utterance()


class AlphaPreserveTest(unittest.TestCase):
    def test_blend_preserves_alpha_exactly(self):
        orig = np.zeros((6, 6, 4), np.uint8)
        orig[:, :, 0] = 10
        orig[:, :, 3] = ((np.arange(36, dtype=np.uint16).reshape(6, 6) * 7) % 256).astype(np.uint8)
        redrawn = np.full((6, 6, 3), 200, np.uint8)
        out = blend_preserve_alpha(orig, redrawn)
        self.assertTrue(np.array_equal(out[:, :, 3], orig[:, :, 3]))
        self.assertTrue(np.all(out[:, :, :3] == 200))
        # 入参不被修改
        self.assertTrue(np.all(orig[:, :, 0] == 10))

    def test_blend_with_mask_and_bgra_input_alpha_ignored(self):
        orig = np.zeros((4, 4, 4), np.uint8)
        orig[:, :, 3] = 128
        redrawn = np.full((4, 4, 4), 255, np.uint8)  # alpha=255 应被忽略
        mask = np.zeros((4, 4), np.float32)
        mask[:2] = 1.0
        out = blend_preserve_alpha(orig, redrawn, mask=mask)
        self.assertTrue(np.all(out[:, :, 3] == 128))
        self.assertTrue(np.all(out[:2, :, :3] == 255))
        self.assertTrue(np.all(out[2:, :, :3] == 0))


class AvatarCacheTest(unittest.TestCase):
    def test_idle_frames_png_roundtrip_and_manifest_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            frames = []
            for i in range(3):
                f = np.zeros((8, 6, 4), np.uint8)
                f[:, :, 0] = 30 + i      # B
                f[:, :, 2] = 90 + i      # R
                f[:, :, 3] = 200 - i     # alpha
                frames.append(f)
            manifest = write_idle_frames(d, "key123", "zhixia", frames)
            self.assertEqual(manifest["idle_frame_count"], 3)
            self.assertEqual(manifest["frame_count"], len(pingpong(frames)))
            loaded, manifest2 = read_cached_frames(d, "key123")
            self.assertEqual(len(loaded), 3)
            self.assertTrue(np.array_equal(loaded[1], frames[1]))
            # 再次写同 key/帧数 → 复用 manifest，不重写
            again = write_idle_frames(d, "key123", "zhixia", frames)
            self.assertEqual(again["created_at"], manifest["created_at"])
            # 空帧但缓存存在 → 返回已有 manifest（worker prepare 路径）
            self.assertEqual(write_idle_frames(d, "key123", "zhixia", [])["cache_key"],
                             "key123")


class MuseTalkBackendGuardTest(unittest.TestCase):
    def test_load_without_source_or_models_clear_error(self):
        with tempfile.TemporaryDirectory() as d:
            backend = MuseTalkBackend(Path(d) / "models", root=d)
            with self.assertRaises(NeuralUnavailableError) as ctx:
                backend.load_models()
            msg = str(ctx.exception)
            self.assertIn("MuseTalk", msg)
            self.assertTrue("精灵口型" in msg or "安装" in msg)


class WorkerProtocolTest(unittest.TestCase):
    def _worker(self, root):
        out = io.StringIO()
        backend = MockBackend(fps=25, frame_shape=(4, 5, 4))
        worker = NeuralWorker(root, backend=backend, stdout=out)
        return worker, out

    @staticmethod
    def _messages(out):
        return [json.loads(line) for line in out.getvalue().splitlines() if line]

    def _wait_idle(self, worker, timeout=5):
        deadline = time.time() + timeout
        while worker._busy_cmd is not None and time.time() < deadline:
            time.sleep(0.01)
        self.assertIsNone(worker._busy_cmd)

    def test_ping_set_batch_cancel_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            worker, out = self._worker(d)
            worker.handle({"id": 1, "cmd": "ping"})
            worker.handle({"id": 2, "cmd": "set_batch", "batch_size": 12})
            worker.handle({"id": 3, "cmd": "cancel"})
            worker.handle({"id": 4, "cmd": "nope"})
            msgs = self._messages(out)
            self.assertTrue(msgs[0]["result"]["pong"])
            self.assertEqual(msgs[1]["result"]["batch_size"], 12)
            self.assertTrue(msgs[2]["result"]["cancelled"])
            self.assertFalse(msgs[3]["ok"])

    def test_prepare_infer_frame_events_and_benchmark(self):
        with tempfile.TemporaryDirectory() as d:
            worker, out = self._worker(d)
            worker.handle({"id": 1, "cmd": "prepare", "avatar_id": "a",
                           "cache_key": "k1"})
            self._wait_idle(worker)
            mmap_path = str(Path(d) / "frames.mmap")
            worker.handle({"id": 2, "cmd": "infer", "wav_path": "x.wav",
                           "utterance_id": "u1", "cache_key": "k1",
                           "mmap_path": mmap_path, "slots": 8,
                           "shape": [4, 5, 4]})
            # 模拟主进程背压 ack
            for seq in range(0, 25, 8):
                worker.handle({"cmd": "frame_ack", "seq": seq})
            self._wait_idle(worker)
            worker.handle({"id": 3, "cmd": "benchmark", "wav_path": "x.wav",
                           "cache_key": "k1"})
            self._wait_idle(worker)
            msgs = self._messages(out)
            frames = [m for m in msgs if m.get("type") == "frame"]
            self.assertEqual(len(frames), 25)          # Mock 1 秒 @25fps
            self.assertEqual(frames[0]["pts"], 0.0)
            self.assertAlmostEqual(frames[1]["pts"], 1 / 25)
            self.assertEqual(frames[3]["slot"], 3)
            infer_ok = [m for m in msgs if m.get("id") == 2][0]
            self.assertTrue(infer_ok["ok"])
            self.assertEqual(infer_ok["result"]["frames"], 25)
            bench = [m for m in msgs if m.get("id") == 3][0]["result"]
            for key in ("fps", "vram_mb", "first_frame_ms", "frames"):
                self.assertIn(key, bench)
            # mmap 里最后一帧 alpha=255（BGRA 写入）
            raw = Path(mmap_path).read_bytes()
            frame_bytes = 4 * 5 * 4
            last = np.frombuffer(raw[24 % 8 * frame_bytes:][:frame_bytes],
                                 np.uint8).reshape(4, 5, 4)
            self.assertTrue(np.all(last[:, :, 3] == 255))


if __name__ == "__main__":
    unittest.main()
