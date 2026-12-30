# -*- coding: utf-8 -*-
"""神经引擎安装/下载/探测/Job 状态机测试（全 mock，无网络无 GPU）。

Run:  python -m unittest tests.test_neural_install -v
"""
import hashlib
import io
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from collections import namedtuple
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.neural_engine import ModelFile  # noqa: E402
from core.neural_install import (  # noqa: E402
    DownloadError, InstallError, JobCancelled, JobManager, download_file,
    download_models, find_python310, install_dependencies, model_url,
    parse_nvidia_smi, probe_environment,
)

Usage = namedtuple("Usage", ["total", "used", "free"])


class FakeResponse:
    def __init__(self, data: bytes, status=200):
        self._buf = io.BytesIO(data)
        self.status = status
        self.headers = {}

    def read(self, n=-1):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class ProbeTest(unittest.TestCase):
    def test_parse_nvidia_smi(self):
        gpus = parse_nvidia_smi(
            "NVIDIA GeForce RTX 4060, 8188, 551.86\n"
            "NVIDIA GeForce RTX 3060, 12288, 551.86\n")
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0]["name"], "NVIDIA GeForce RTX 4060")
        self.assertAlmostEqual(gpus[0]["vram_gb"], 8.0, places=1)
        self.assertEqual(gpus[0]["driver"], "551.86")
        self.assertEqual(parse_nvidia_smi(""), [])
        self.assertEqual(parse_nvidia_smi("garbage"), [])

    def test_probe_environment_mocked(self):
        with tempfile.TemporaryDirectory() as d:
            def runner(cmd, timeout=15):
                if "nvidia-smi" in cmd[0]:
                    return 0, "NVIDIA GeForce RTX 4060, 8188, 551.86\n", ""
                if cmd[-1].endswith("sys.executable)"):
                    return 0, "/fake/python310\n", ""
                return 0, "3.10\n", ""

            def which(name):
                return {"nvidia-smi": "/usr/bin/nvidia-smi",
                        "ffmpeg": "/usr/bin/ffmpeg", "py": "/usr/bin/py"}.get(name)

            result = probe_environment(
                d, runner=runner, which=which,
                disk_usage=lambda p: Usage(100 << 30, 0, 50 << 30),
                environ={})
            self.assertTrue(result["gpu"]["ok"])
            self.assertEqual(result["gpu"]["name"], "NVIDIA GeForce RTX 4060")
            self.assertTrue(result["disk"]["ok"])
            self.assertTrue(result["ffmpeg"]["ok"])
            self.assertTrue(result["python310"]["ok"])
            self.assertFalse(result["venv"]["ok"])
            self.assertFalse(result["models"]["ok"])
            self.assertTrue(result["ready_to_install"])
            self.assertFalse(result["ready_to_run"])

    def test_probe_no_gpu(self):
        with tempfile.TemporaryDirectory() as d:
            result = probe_environment(
                d, runner=lambda cmd, timeout=15: (-1, "", "no"),
                which=lambda name: None,
                disk_usage=lambda p: Usage(10 << 30, 0, 1 << 30),
                environ={})
            self.assertFalse(result["gpu"]["ok"])
            self.assertIn("精灵口型", result["gpu"]["reason"])
            self.assertFalse(result["disk"]["ok"])
            self.assertFalse(result["python310"]["ok"])

    def test_find_python310_via_py_launcher(self):
        def runner(cmd, timeout=15):
            if cmd[1:3] == ["-3.10", "-c"]:
                return 0, r"C:\Python310\python.exe" + "\n", ""
            return 0, "3.10\n", ""
        exe = find_python310(runner=runner,
                             which=lambda n: "py.exe" if n == "py" else None,
                             environ={}, exists=lambda p: False)
        self.assertEqual(exe, r"C:\Python310\python.exe")

    def test_find_python310_rejects_wrong_version(self):
        exe = find_python310(runner=lambda cmd, timeout=15: (0, "3.11\n", ""),
                             which=lambda n: "/usr/bin/python3.10",
                             environ={}, exists=lambda p: False)
        self.assertIsNone(exe)


class DownloadTest(unittest.TestCase):
    def _mf(self, data: bytes) -> ModelFile:
        return ModelFile("sub/model.bin", "org/repo", "model.bin",
                         len(data), hashlib.sha256(data).hexdigest())

    def test_mirror_urls(self):
        mf = self._mf(b"x")
        self.assertEqual(model_url(mf, "hf-mirror"),
                         "https://hf-mirror.com/org/repo/resolve/main/model.bin")
        self.assertEqual(model_url(mf, "huggingface"),
                         "https://huggingface.co/org/repo/resolve/main/model.bin")

    def test_range_resume(self):
        data = b"A" * 1000 + b"B" * 1000
        mf = self._mf(data)
        seen_headers = []
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "model.bin"
            part = Path(d) / "model.bin.part"
            part.write_bytes(data[:1000])   # 已下 1000 字节断点

            def opener(req, timeout=60):
                seen_headers.append(dict(req.headers))
                rng = req.headers.get("Range")
                if rng:
                    start = int(rng.split("=")[1].split("-")[0])
                    return FakeResponse(data[start:], status=206)
                return FakeResponse(data)

            progress = []
            out = download_file(model_url(mf), dest, size=mf.size,
                                sha256=mf.sha256, opener=opener,
                                progress_cb=progress.append)
            self.assertEqual(out.read_bytes(), data)
            self.assertEqual(seen_headers[0].get("Range"), "bytes=1000-")
            self.assertTrue(progress[-1]["done"])
            self.assertFalse(part.exists())

    def test_checksum_mismatch_redownloads(self):
        data = b"good-data" * 100
        mf = self._mf(data)
        calls = [0]

        def opener(req, timeout=60):
            calls[0] += 1
            if calls[0] == 1:
                return FakeResponse(b"bad-data!" * 100)  # 同大小、sha 不符
            return FakeResponse(data)

        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "model.bin"
            out = download_file("https://hf-mirror.com/x", dest, size=mf.size,
                                sha256=mf.sha256, opener=opener)
            self.assertEqual(out.read_bytes(), data)
            self.assertEqual(calls[0], 2)

    def test_checksum_always_bad_fails_with_reason(self):
        mf = self._mf(b"good" * 10)

        def opener(req, timeout=60):
            return FakeResponse(b"bad!" * 10)

        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(DownloadError) as ctx:
                download_file("https://x/y", Path(d) / "m.bin", size=mf.size,
                              sha256=mf.sha256, opener=opener, max_retries=2)
            self.assertIn("校验不符", str(ctx.exception))

    def test_cancel_keeps_part(self):
        data = b"Z" * 5000
        cancel = threading.Event()

        class SlowResponse(FakeResponse):
            def read(self, n=-1):
                cancel.set()
                return super().read(100)

        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "m.bin"
            with self.assertRaises(JobCancelled):
                download_file("https://x/y", dest, size=len(data),
                              opener=lambda req, timeout=60: SlowResponse(data),
                              cancel=cancel, chunk_size=100)
            self.assertTrue((Path(d) / "m.bin.part").exists())

    def test_download_models_progress_and_disk_precheck(self):
        data1, data2 = b"1" * 300, b"2" * 700
        manifest = (ModelFile("a.bin", "o/r", "a.bin", len(data1),
                              hashlib.sha256(data1).hexdigest()),
                    ModelFile("sub/b.bin", "o/r", "b.bin", len(data2),
                              hashlib.sha256(data2).hexdigest()))
        payloads = {"a.bin": data1, "b.bin": data2}

        def opener(req, timeout=60):
            name = req.full_url.rsplit("/", 1)[-1]
            return FakeResponse(payloads[name])

        with tempfile.TemporaryDirectory() as d:
            progress = []
            result = download_models(
                d, mirror="huggingface", manifest=manifest, opener=opener,
                progress_cb=progress.append,
                disk_usage=lambda p: Usage(1 << 40, 0, 1 << 40))
            self.assertEqual(len(result["files"]), 2)
            self.assertEqual(progress[-1]["progress"], 1.0)
            self.assertTrue((Path(d) / "models" / "sub" / "b.bin").is_file())
            # 磁盘预检：空间不足直接报错，不发请求
            with tempfile.TemporaryDirectory() as d2:
                def boom(req, timeout=60):
                    raise AssertionError("不应发起下载")
                with self.assertRaises(DownloadError) as ctx:
                    download_models(d2, manifest=manifest, opener=boom,
                                    disk_usage=lambda p: Usage(0, 0, 10))
                self.assertIn("磁盘空间不足", str(ctx.exception))


class JobManagerTest(unittest.TestCase):
    def test_success_progress_log(self):
        jobs = JobManager()

        def fn(progress_cb, log_cb, cancel):
            progress_cb({"progress": 0.5, "message": "一半"})
            log_cb("hello")
            return {"ok": True}

        self.assertTrue(jobs.start("install", fn))
        self.assertTrue(jobs.wait(5))
        st = jobs.status()
        self.assertEqual(st["state"], "done")
        self.assertEqual(st["progress"], 1.0)
        self.assertEqual(st["log_tail"], ["hello"])
        self.assertEqual(st["result"], {"ok": True})

    def test_failure_then_retry(self):
        jobs = JobManager()
        attempts = [0]

        def fn(progress_cb, log_cb, cancel):
            attempts[0] += 1
            if attempts[0] == 1:
                raise InstallError("mmcv 装失败")
            return {"ok": True}

        jobs.start("install", fn)
        jobs.wait(5)
        self.assertEqual(jobs.status()["state"], "failed")
        self.assertIn("mmcv", jobs.status()["error"])
        self.assertTrue(jobs.retry())
        jobs.wait(5)
        self.assertEqual(jobs.status()["state"], "done")

    def test_cancel_and_single_job(self):
        jobs = JobManager()
        started = threading.Event()

        def fn(progress_cb, log_cb, cancel):
            started.set()
            while not cancel.is_set():
                time.sleep(0.01)
            raise JobCancelled("已取消")

        self.assertTrue(jobs.start("download", fn))
        self.assertTrue(started.wait(5))
        self.assertFalse(jobs.start("install", fn))   # 已有 job 在跑
        self.assertTrue(jobs.cancel())
        self.assertIn(jobs.status()["state"], ("cancelling", "cancelled"))
        jobs.wait(5)
        self.assertEqual(jobs.status()["state"], "cancelled")


class InstallDependenciesTest(unittest.TestCase):
    def _fake_stream(self, calls, fail_on=None):
        def stream(cmd, log_cb, cancel):
            calls.append(list(cmd))
            log_cb(" ".join(str(c) for c in cmd))
            if fail_on and any(fail_on in str(c) for c in cmd):
                return 1
            # 建 venv 时造出 venv python 占位，让后续步骤路径成立
            if "venv" in cmd:
                venv_dir = Path(cmd[-1])
                (venv_dir / "Scripts").mkdir(parents=True, exist_ok=True)
                (venv_dir / "bin").mkdir(parents=True, exist_ok=True)
                (venv_dir / "Scripts" / "python.exe").write_bytes(b"")
                (venv_dir / "bin" / "python").write_bytes(b"")
            return 0
        return stream

    def _fake_source_opener(self):
        import zipfile
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("MuseTalk-main/musetalk/__init__.py", "")
            zf.writestr("MuseTalk-main/LICENSE", "MIT")
        data = buf.getvalue()
        return lambda req, timeout=60: FakeResponse(data)

    def test_install_happy_path_mocked(self):
        with tempfile.TemporaryDirectory() as d:
            calls = []
            result = install_dependencies(
                d, python310="/fake/python3.10",
                stream_runner=self._fake_stream(calls),
                runner=lambda cmd, timeout=15: (0, "1.0\n", ""),
                opener=self._fake_source_opener())
            joined = [" ".join(c) for c in calls]
            self.assertTrue(any("-m venv" in c for c in joined))
            self.assertTrue(any("torch==2.0.1+cu118" in c for c in joined))
            self.assertTrue(any("mmcv==2.0.1" in c for c in joined))
            self.assertTrue(any("mmpose==1.1.0" in c for c in joined))
            self.assertTrue((Path(d) / "neural-engine" / "MuseTalk"
                             / "musetalk").is_dir())
            self.assertEqual(len(result["verified"]), 10)

    def test_install_step_failure_reports_step(self):
        with tempfile.TemporaryDirectory() as d:
            calls = []
            with self.assertRaises(InstallError) as ctx:
                install_dependencies(
                    d, python310="/fake/python3.10",
                    stream_runner=self._fake_stream(calls, fail_on="mmcv"),
                    runner=lambda cmd, timeout=15: (0, "1.0\n", ""),
                    opener=self._fake_source_opener())
            self.assertIn("mmcv", str(ctx.exception))
            self.assertIn("精灵口型", str(ctx.exception))

    def test_install_without_python310(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(InstallError) as ctx:
                install_dependencies(
                    d, python310=None,
                    runner=lambda cmd, timeout=15: (0, "3.11\n", ""),
                    which=lambda n: None)
            self.assertIn("Python 3.10", str(ctx.exception))

    def test_install_verify_failure(self):
        with tempfile.TemporaryDirectory() as d:
            calls = []

            def runner(cmd, timeout=15):
                if "import mmpose" in cmd[-1]:
                    return 1, "", "ModuleNotFoundError: mmpose"
                return 0, "1.0\n", ""

            with self.assertRaises(InstallError) as ctx:
                install_dependencies(
                    d, python310="/fake/python3.10",
                    stream_runner=self._fake_stream(calls),
                    runner=runner, opener=self._fake_source_opener())
            self.assertIn("mmpose", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
