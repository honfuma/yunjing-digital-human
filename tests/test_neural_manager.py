# -*- coding: utf-8 -*-
"""NeuralManager 测试：模式回退、mock 端到端、预渲染、子进程 IPC/崩溃回退。

Run:  python -m unittest tests.test_neural_manager -v
"""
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
    MODEL_MANIFEST, MockBackend, SubprocessBackend,
)
from core.neural_manager import NeuralManager  # noqa: E402


def _make_fake_models(root: Path) -> None:
    for m in MODEL_MANIFEST:
        p = root / "models" / m.rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            f.truncate(m.size)


def _idle_frames(n=3, shape=(8, 6, 4)):
    frames = []
    for i in range(n):
        f = np.zeros(shape, np.uint8)
        f[:, :, 3] = 255
        frames.append(f)
    return frames


class ManagerFallbackTest(unittest.TestCase):
    def test_sprite_mode_frame_none(self):
        with tempfile.TemporaryDirectory() as d:
            mgr = NeuralManager(d, settings={"mode": "sprite"})
            self.assertEqual(mgr.active_engine, "sprite")
            self.assertFalse(mgr.start_utterance("x.wav"))
            self.assertIsNone(mgr.frame_for_time(0.0))
            self.assertFalse(mgr.wait_buffer(0.01))
            st = mgr.status()
            for key in ("settings", "probe", "job", "engine", "test",
                        "active_engine", "fallback_reason"):
                self.assertIn(key, st)
            self.assertIn("精灵", st["fallback_reason"])

    def test_no_models_clean_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            mgr = NeuralManager(d, settings={"mode": "auto"})
            info = mgr.prepare_avatar("zhixia", _idle_frames())
            self.assertFalse(info["ok"])
            self.assertIn("模型", info["reason"])
            self.assertFalse(mgr.start_utterance("x.wav"))
            self.assertIsNone(mgr.frame_for_time(0.0))
            self.assertEqual(mgr.active_engine, "sprite")

    def test_settings_dict_and_callbacks(self):
        with tempfile.TemporaryDirectory() as d:
            settings = {"neural": {"mode": "sprite", "batch_size": 4}}
            mgr = NeuralManager(d, settings=settings)
            self.assertEqual(mgr.settings()["batch_size"], 4)
            mgr.set_mode("auto")
            self.assertEqual(settings["neural"]["mode"], "auto")
            mgr.update_settings({"mode": "bogus", "batch_size": 999})
            self.assertEqual(mgr.settings()["mode"], "auto")
            self.assertEqual(mgr.settings()["batch_size"], 32)

        store = {"mode": "neural"}
        with tempfile.TemporaryDirectory() as d:
            mgr = NeuralManager(d, get_settings=lambda: dict(store),
                                set_settings=lambda s: store.update(s))
            mgr.set_mode("sprite")
            self.assertEqual(store["mode"], "sprite")


class ManagerMockEndToEndTest(unittest.TestCase):
    def _manager(self, root, backend=None):
        _make_fake_models(Path(root))
        backend = backend or MockBackend(fps=25, frame_shape=(8, 6, 4))
        mgr = NeuralManager(root, settings={"mode": "auto"},
                            backend_factory=lambda: backend)
        return mgr, backend

    def test_prepare_start_frame_finish(self):
        with tempfile.TemporaryDirectory() as d:
            mgr, _ = self._manager(d)
            info = mgr.prepare_avatar("zhixia", _idle_frames())
            self.assertTrue(info["ok"], info)
            self.assertEqual(info["frame_count"], 4)   # 3 帧乒乓 → 4
            self.assertTrue(mgr.start_utterance("x.wav", utterance_id="u1"))
            self.assertTrue(mgr.wait_buffer(5))
            frame = mgr.frame_for_time(0.0, utterance_id="u1")
            self.assertIsNotNone(frame)
            self.assertEqual(frame.shape, (8, 6, 4))
            self.assertTrue(np.all(frame[:, :, 3] == 255))
            self.assertIsNone(mgr.frame_for_time(0.0, utterance_id="other"))
            mgr.finish_utterance()
            self.assertEqual(mgr.active_engine, "neural")
            mgr.shutdown()

    def test_prerender_adopted_without_reinfer(self):
        with tempfile.TemporaryDirectory() as d:
            mgr, backend = self._manager(d)
            mgr.prepare_avatar("zhixia", _idle_frames())
            self.assertTrue(mgr.prerender_next("next.wav", utterance_id="u2"))
            mgr._prerender["thread"].join(5)
            self.assertEqual(backend.infer_calls, 1)
            self.assertTrue(mgr.start_utterance("next.wav", utterance_id="u2"))
            self.assertEqual(backend.infer_calls, 1)   # 接管缓冲，未重推理
            self.assertIsNotNone(mgr.frame_for_time(0.0, utterance_id="u2"))
            mgr.stop_utterance()

    def test_run_test_benchmark(self):
        with tempfile.TemporaryDirectory() as d:
            mgr, _ = self._manager(d)
            mgr.prepare_avatar("zhixia", _idle_frames())
            result = mgr.run_test("x.wav", wait=True)
            self.assertTrue(result["ok"])
            for key in ("fps", "vram_mb", "first_frame_ms", "frames"):
                self.assertIn(key, result)
            self.assertEqual(mgr.status()["test"]["frames"], 25)

    def test_run_test_prepare_fn_auto_prepares(self):
        with tempfile.TemporaryDirectory() as d:
            mgr, _ = self._manager(d)
            calls = []

            def prep_fn(progress_cb=None, cancel=None):
                calls.append(1)
                if progress_cb:
                    progress_cb({"progress": 0.2, "message": "预计算"})
                return mgr.prepare_avatar("zhixia", _idle_frames())

            result = mgr.run_test("x.wav", wait=True, prepare_fn=prep_fn)
            self.assertTrue(result["ok"])
            self.assertEqual(len(calls), 1)
            self.assertEqual(mgr.status()["test"]["frames"], 25)
            failed = mgr.run_test(
                "x.wav", wait=True,
                prepare_fn=lambda **kw: {"ok": False, "reason": "boom"})
            self.assertFalse(failed["ok"])
            self.assertIn("boom", failed["error"])

    def test_continuous_underrun_disables_session(self):
        class StarvingBackend(MockBackend):
            def infer_utterance(self, prep, wav, out, cancel,
                                utterance_id=None, frame_sink=None):
                return 0    # 永远产不出帧

        with tempfile.TemporaryDirectory() as d:
            mgr, _ = self._manager(d, StarvingBackend(frame_shape=(8, 6, 4)))
            mgr.prepare_avatar("zhixia", _idle_frames())
            for utt in range(3):
                self.assertTrue(mgr.start_utterance("x.wav",
                                                    utterance_id=f"u{utt}"))
                for i in range(25):
                    self.assertIsNone(
                        mgr.frame_for_time(i / 25, utterance_id=f"u{utt}"))
                mgr.finish_utterance()
            st = mgr.status()
            self.assertTrue(st["session_disabled"])
            self.assertEqual(st["active_engine"], "sprite")
            self.assertIn("本场已禁用", st["fallback_reason"])
            self.assertFalse(mgr.start_utterance("x.wav"))

    def test_install_download_jobs_injected(self):
        with tempfile.TemporaryDirectory() as d:
            mgr = NeuralManager(
                d, settings={"mode": "auto"},
                installer=lambda root, progress_cb, log_cb, cancel: {"ok": 1},
                downloader=lambda root, mirror, progress_cb, log_cb, cancel:
                {"mirror": mirror})
            self.assertTrue(mgr.start_install())
            self.assertTrue(mgr.jobs.wait(5))
            self.assertEqual(mgr.status()["job"]["state"], "done")
            self.assertTrue(mgr.start_download(mirror="huggingface"))
            self.assertTrue(mgr.jobs.wait(5))
            self.assertEqual(mgr.status()["job"]["result"]["mirror"],
                             "huggingface")
            self.assertEqual(mgr.settings()["mirror"], "huggingface")


FAKE_WORKER = r'''
import json, mmap, os, sys
marker = sys.argv[1] if len(sys.argv) > 1 else ""
shape = [8, 6, 4]
for line in sys.stdin:
    msg = json.loads(line)
    cmd = msg.get("cmd")
    mid = msg.get("id")
    if cmd == "frame_ack":
        continue
    if cmd == "ping":
        print(json.dumps({"id": mid, "ok": True, "result": {"pong": True}}), flush=True)
    elif cmd == "prepare":
        print(json.dumps({"id": mid, "ok": True, "result": {
            "frame_count": 4, "shape": shape, "cache_hit": False}}), flush=True)
    elif cmd == "infer":
        if marker and not os.path.exists(marker):
            open(marker, "w").write("crashed-once")
            os._exit(3)          # 模拟子进程崩溃/OOM
        h, w, c = shape
        fb = h * w * c
        slots = int(msg["slots"])
        fh = open(msg["mmap_path"], "r+b")
        mm = mmap.mmap(fh.fileno(), fb * slots)
        for i in range(25):
            frame = bytearray(fb)
            for px in range(h * w):
                frame[px * 4 + 3] = 255     # alpha
                frame[px * 4 + 0] = i       # B 通道编码帧号
            slot = i % slots
            mm[slot * fb:(slot + 1) * fb] = bytes(frame)
            print(json.dumps({"type": "frame",
                              "utterance_id": msg.get("utterance_id"),
                              "seq": i, "pts": i / 25, "slot": slot,
                              "shape": shape}), flush=True)
        mm.close(); fh.close()
        print(json.dumps({"id": mid, "ok": True,
                          "result": {"frames": 25}}), flush=True)
    elif cmd == "benchmark":
        print(json.dumps({"id": mid, "ok": True, "result": {
            "fps": 30.0, "vram_mb": 3500.0, "first_frame_ms": 120.0,
            "frames": 25}}), flush=True)
    elif cmd in ("cancel", "set_batch"):
        print(json.dumps({"id": mid, "ok": True, "result": {}}), flush=True)
    elif cmd == "shutdown":
        print(json.dumps({"id": mid, "ok": True, "result": {}}), flush=True)
        break
'''


class SubprocessIpcTest(unittest.TestCase):
    def _manager(self, root, marker=""):
        _make_fake_models(Path(root))
        script = Path(root) / "fake_worker.py"
        script.write_text(FAKE_WORKER, encoding="utf-8")
        backend = SubprocessBackend(
            root, worker_cmd=[sys.executable, str(script), marker])
        mgr = NeuralManager(root, settings={"mode": "auto"},
                            backend_factory=lambda: backend)
        return mgr, backend

    def test_ipc_prepare_infer_mmap_frames(self):
        with tempfile.TemporaryDirectory() as d:
            mgr, backend = self._manager(d)
            info = mgr.prepare_avatar("zhixia", _idle_frames())
            self.assertTrue(info["ok"], info)
            # idle_frames 已落盘 PNG 缓存
            cache = Path(d) / "runtime" / "neural_cache" / info["cache_key"]
            self.assertTrue((cache / "manifest.json").is_file())
            self.assertEqual(len(list((cache / "frames").glob("*.png"))), 3)
            self.assertTrue(mgr.start_utterance("x.wav", utterance_id="u1"))
            self.assertTrue(mgr.wait_buffer(10))
            frame = mgr.frame_for_time(0.0, utterance_id="u1")
            self.assertIsNotNone(frame)
            self.assertEqual(frame.shape, (8, 6, 4))
            self.assertTrue(np.all(frame[:, :, 3] == 255))
            self.assertEqual(int(frame[0, 0, 0]), 0)
            mgr.finish_utterance()
            result = mgr.run_test("x.wav", wait=True)
            self.assertEqual(result["fps"], 30.0)
            mgr.shutdown()
            self.assertFalse(backend.running)

    def test_worker_crash_fallback_and_relaunch(self):
        with tempfile.TemporaryDirectory() as d:
            marker = str(Path(d) / "crashed.marker")
            mgr, backend = self._manager(d, marker=marker)
            self.assertTrue(mgr.prepare_avatar("zhixia", _idle_frames())["ok"])
            # 第一句：worker 在 infer 时崩溃 → 本句回退，主进程无恙
            self.assertTrue(mgr.start_utterance("x.wav", utterance_id="u1"))
            deadline = time.time() + 10
            while time.time() < deadline:
                if mgr._engine.policy.utterance_fallback:
                    break
                time.sleep(0.02)
            self.assertTrue(mgr._engine.policy.utterance_fallback)
            self.assertIsNone(mgr.frame_for_time(0.0, utterance_id="u1"))
            self.assertIn("子进程", mgr._engine.last_error)
            mgr.finish_utterance()
            # 第二句：自动重启子进程，推理恢复
            self.assertTrue(mgr.start_utterance("x.wav", utterance_id="u2"))
            self.assertTrue(mgr.wait_buffer(10))
            self.assertIsNotNone(mgr.frame_for_time(0.0, utterance_id="u2"))
            mgr.finish_utterance()
            mgr.shutdown()


if __name__ == "__main__":
    unittest.main()
