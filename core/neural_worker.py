# -*- coding: utf-8 -*-
"""云镜神经口型推理子进程（在 neural-venv Python 3.10 内运行）。

启动：``<root>/neural-venv/Scripts/python.exe -m core.neural_worker --root <root>``
（主进程 SubprocessBackend 拉起，cwd=root，PYTHONPATH 含 root。）

协议：stdin/stdout JSON Lines。
  请求 {"id":n,"cmd":"ping|load|prepare|infer|cancel|set_batch|benchmark|shutdown",...}
  应答 {"id":n,"ok":true,"result":{...}}
       {"id":n,"ok":false,"error":{"type":..,"message":"可读原因+怎么修"}}
  帧事件 {"type":"frame","utterance_id":..,"seq":i,"pts":i/25,"slot":s,"shape":[h,w,4]}
       帧本体在 mmap 环形文件 slot 处（BGRA），主进程复制后回 frame_ack 背压。
  背压 {"cmd":"frame_ack","seq":i}（无 id，不应答）

长命令（load/prepare/infer/benchmark）在工作线程执行，cancel/set_batch/ping
在读循环内即时处理；infer 批间由 backend 检查 cancel 事件。
所有 torch/musetalk import 延迟在 MuseTalkBackend 方法内，本模块 import
不依赖 torch，缺依赖时错误信息说明缺什么、怎么修，进程不崩、命令逐个报错。
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, TextIO

# 允许以脚本方式直接运行（python core/neural_worker.py）时找到 core 包
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.neural_engine import (  # noqa: E402
    AvatarPrep, FrameRingBuffer, MuseTalkBackend, NeuralError,
    NeuralUnavailableError, neural_paths,
)

LONG_COMMANDS = {"load", "prepare", "infer", "benchmark"}


class MmapFrameWriter:
    """mmap 环形帧写入器：槽位 = seq % slots，frame_ack 背压防覆盖未读帧。"""

    def __init__(self, path: str, slots: int, shape: tuple,
                 ack_state: dict, ack_cond: threading.Condition,
                 cancel: threading.Event):
        self.path = path
        self.slots = max(1, int(slots))
        self.shape = tuple(int(x) for x in shape)
        self.frame_bytes = self.shape[0] * self.shape[1] * self.shape[2]
        self._ack_state = ack_state
        self._ack_cond = ack_cond
        self._cancel = cancel
        total = self.frame_bytes * self.slots
        if not os.path.isfile(path) or os.path.getsize(path) < total:
            # 主进程通常已建好并协商形状；缺失时自建（形状以命令为准）
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                f.truncate(total)
        self._fh = open(path, "r+b")
        self._mm = mmap.mmap(self._fh.fileno(), total)

    def write(self, seq: int, frame_bgra: Any) -> int:
        """等背压后写入槽位，返回 slot。cancel 时抛 NeuralError。"""
        # 在途帧数（已写未 ack）不得超过槽位数，否则覆盖主进程未读帧
        with self._ack_cond:
            while seq - self._ack_state.get("acked", -1) > self.slots:
                if self._cancel.is_set():
                    raise NeuralError("推理已取消")
                self._ack_cond.wait(timeout=0.05)
        slot = seq % self.slots
        start = slot * self.frame_bytes
        # 零拷贝：C 连续 ndarray 直接以 memoryview 写入 mmap，省掉每帧
        # 8MB 的 .tobytes() 临时拷贝（1080P BGRA @25fps 约 200MB/s）
        if hasattr(frame_bgra, "__array_interface__"):
            try:
                mv = memoryview(frame_bgra)
                if mv.c_contiguous and mv.nbytes == self.frame_bytes:
                    self._mm[start:start + self.frame_bytes] = mv.cast("B")
                    return slot
            except (TypeError, ValueError, BufferError):
                pass
        data = frame_bgra.tobytes() if hasattr(frame_bgra, "tobytes") \
            else bytes(frame_bgra)
        if len(data) != self.frame_bytes:
            raise NeuralError(
                f"帧字节数不符: {len(data)} vs 协商 {self.frame_bytes}"
                f"（shape={self.shape}）")
        self._mm[start:start + self.frame_bytes] = data
        return slot

    def close(self) -> None:
        try:
            self._mm.close()
        except Exception:
            pass
        try:
            self._fh.close()
        except Exception:
            pass


class NeuralWorker:
    def __init__(self, root: str | Path, batch_size: int = 8, fps: int = 25,
                 backend: Any = None,
                 stdin: Optional[TextIO] = None,
                 stdout: Optional[TextIO] = None):
        self.paths = neural_paths(root)
        self.root = self.paths.root
        self.batch_size = int(batch_size)
        self.fps = int(fps)
        self._backend = backend   # 注入（测试）或惰性建 MuseTalkBackend
        self._stdin = stdin or sys.stdin
        self._stdout = stdout or sys.stdout
        self._emit_lock = threading.Lock()
        self._busy_lock = threading.Lock()
        self._busy_cmd: Optional[str] = None
        self._cancel = threading.Event()
        self._prep: Optional[AvatarPrep] = None
        self._ack_state = {"acked": -1}
        self._ack_cond = threading.Condition()
        self._shutdown = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

    # -- 基础 --------------------------------------------------------------
    @property
    def backend(self):
        if self._backend is None:
            self._backend = MuseTalkBackend(
                self.paths.models_dir, batch_size=self.batch_size,
                fps=self.fps, root=self.root,
                source_dir=self.paths.source_dir,
                cache_dir=self.paths.cache_dir)
        return self._backend

    def emit(self, obj: dict) -> None:
        line = json.dumps(obj, ensure_ascii=False)
        with self._emit_lock:
            self._stdout.write(line + "\n")
            self._stdout.flush()

    def _ok(self, mid: Any, result: dict) -> None:
        self.emit({"id": mid, "ok": True, "result": result})

    def _err(self, mid: Any, exc: Exception) -> None:
        etype = "unavailable" if isinstance(exc, NeuralUnavailableError) \
            else type(exc).__name__
        try:
            import traceback
            traceback.print_exc()   # 完整堆栈进 neural_worker.log，便于定位
        except Exception:
            pass
        self.emit({"id": mid, "ok": False,
                   "error": {"type": etype, "message": str(exc)}})

    # -- 命令实现 ------------------------------------------------------------
    def cmd_ping(self, msg: dict) -> dict:
        return {"pong": True, "pid": os.getpid(),
                "python": sys.version.split()[0],
                "root": str(self.root), "batch_size": self.batch_size,
                "prepared": self._prep.cache_key if self._prep else None,
                "busy": self._busy_cmd}

    def cmd_load(self, msg: dict) -> dict:
        self.backend.load_models()
        return {"loaded": True,
                "vram_mb": getattr(self.backend, "vram_mb", lambda: None)()}

    def cmd_prepare(self, msg: dict) -> dict:
        avatar_id = msg.get("avatar_id") or "avatar"
        cache_key = msg.get("cache_key")
        if msg.get("batch_size"):
            self.cmd_set_batch(msg)
        if msg.get("cache_dir") and hasattr(self.backend, "cache_dir"):
            self.backend.cache_dir = Path(msg["cache_dir"])
        # idle_frames 已由主进程落盘 PNG 到 runtime/neural_cache/<key>/，
        # backend 从缓存读帧并 torch.save 预计算产物，命中免重算。
        prep = self.backend.prepare_avatar(avatar_id, [],
                                           cache_key=cache_key)
        self._prep = prep
        return {"avatar_id": avatar_id, "cache_key": prep.cache_key,
                "frame_count": prep.frame_count,
                "shape": list(prep.shape) if prep.shape else None,
                "cache_hit": bool(prep.cache_hit)}

    def _ensure_prep(self, msg: dict) -> AvatarPrep:
        cache_key = msg.get("cache_key")
        if self._prep is not None and (not cache_key
                                       or self._prep.cache_key == cache_key):
            return self._prep
        if cache_key:
            self.cmd_prepare({"avatar_id": msg.get("avatar_id") or "avatar",
                              "cache_key": cache_key})
            return self._prep
        raise NeuralUnavailableError("形象尚未预计算：请先 prepare_avatar")

    def cmd_infer(self, msg: dict) -> dict:
        prep = self._ensure_prep(msg)
        if msg.get("batch_size"):
            self.cmd_set_batch(msg)
        wav_path = msg.get("wav_path") or ""
        shape = tuple(int(x) for x in (msg.get("shape") or prep.shape or ()))
        if not shape:
            raise NeuralUnavailableError("帧形状未知，请重新 prepare_avatar")
        self._cancel = threading.Event()
        with self._ack_cond:
            self._ack_state["acked"] = -1
        writer = MmapFrameWriter(msg.get("mmap_path") or str(self.paths.mmap_path),
                                 int(msg.get("slots") or 32), shape,
                                 self._ack_state, self._ack_cond, self._cancel)
        seq = [0]
        utterance_id = msg.get("utterance_id")
        t0 = time.monotonic()
        first_at: list[float] = []

        def sink(pts: float, image: Any) -> bool:
            if self._cancel.is_set():
                return False
            i = seq[0]
            slot = writer.write(i, image)   # 背压等待，cancel 时抛错
            seq[0] += 1
            if not first_at:
                first_at.append(time.monotonic())
            self.emit({"type": "frame", "utterance_id": utterance_id,
                       "seq": i, "pts": pts, "slot": slot,
                       "shape": list(shape)})
            return True

        try:
            frames = self.backend.infer_utterance(
                prep, wav_path, FrameRingBuffer(fps=self.fps), self._cancel,
                utterance_id=utterance_id, frame_sink=sink)
        finally:
            writer.close()
        elapsed = max(1e-6, time.monotonic() - t0)
        stats = getattr(self.backend, "last_infer_stats", None) or {}
        return {"frames": frames, "utterance_id": utterance_id,
                "cancelled": self._cancel.is_set(),
                "fps": frames / elapsed if frames else 0.0,
                "first_frame_ms": (first_at[0] - t0) * 1000.0 if first_at else None,
                "skipped_silent": int(stats.get("skipped_silent", 0) or 0),
                "active_frames": int(stats.get("active_frames", frames) or 0)}

    def cmd_benchmark(self, msg: dict) -> dict:
        prep = self._ensure_prep(msg)
        if msg.get("batch_size"):
            self.cmd_set_batch(msg)
        # backend.benchmark 内部走官方管线整句推理并计时（不含 load/prepare）
        result = self.backend.benchmark(msg.get("wav_path") or "", prep)
        return {"fps": result.get("fps"), "vram_mb": result.get("vram_mb"),
                "first_frame_ms": result.get("first_frame_ms"),
                "frames": result.get("frames"),
                "batch_size": self.batch_size,
                "skipped_silent": result.get("skipped_silent", 0),
                "active_frames": result.get("active_frames", result.get("frames")),
                "active_fps": result.get("active_fps"),
                "elapsed_ms": result.get("elapsed_ms"),
                "audio_ms": result.get("audio_ms"),
                "unet_ms": result.get("unet_ms"),
                "vae_ms": result.get("vae_ms"),
                "post_ms": result.get("post_ms"),
                "emit_ms": result.get("emit_ms"),
                "active_batches": result.get("active_batches")}

    def cmd_cancel(self, msg: dict) -> dict:
        self._cancel.set()
        with self._ack_cond:
            self._ack_cond.notify_all()
        return {"cancelled": True, "busy": self._busy_cmd}

    def cmd_set_batch(self, msg: dict) -> dict:
        n = int(msg.get("batch_size") or self.batch_size)
        self.batch_size = max(1, min(32, n))
        setter = getattr(self._backend, "set_batch", None) \
            if self._backend is not None else None
        if setter is not None:
            setter(self.batch_size)
        elif self._backend is not None:
            self._backend.batch_size = self.batch_size
        return {"batch_size": self.batch_size}

    # -- 调度 ----------------------------------------------------------------
    def handle(self, msg: dict) -> None:
        cmd = msg.get("cmd")
        mid = msg.get("id")
        if cmd == "frame_ack":
            with self._ack_cond:
                self._ack_state["acked"] = max(
                    self._ack_state.get("acked", -1), int(msg.get("seq", -1)))
                self._ack_cond.notify_all()
            return
        if cmd == "ping":
            self._ok(mid, self.cmd_ping(msg))
            return
        if cmd == "cancel":
            self._ok(mid, self.cmd_cancel(msg))
            return
        if cmd == "set_batch":
            try:
                self._ok(mid, self.cmd_set_batch(msg))
            except Exception as exc:
                self._err(mid, exc)
            return
        if cmd == "shutdown":
            self.cmd_cancel(msg)
            self._ok(mid, {"shutdown": True})
            self._shutdown.set()
            return
        if cmd in LONG_COMMANDS:
            with self._busy_lock:
                if self._busy_cmd is not None:
                    self._err(mid, NeuralError(
                        f"推理子进程忙（正在执行 {self._busy_cmd}），"
                        "请等当前句结束或先 cancel"))
                    return
                self._busy_cmd = cmd
            fn: Callable[[dict], dict] = getattr(self, f"cmd_{cmd}")

            def run() -> None:
                try:
                    self._ok(mid, fn(msg))
                except Exception as exc:
                    self._err(mid, exc)
                finally:
                    with self._busy_lock:
                        self._busy_cmd = None

            self._worker_thread = threading.Thread(
                target=run, daemon=True, name=f"neural-worker-{cmd}")
            self._worker_thread.start()
            return
        self._err(mid, NeuralError(f"未知命令: {cmd!r}"))

    def _iter_stdin_lines(self):
        """逐行读取 stdin，Windows 管道下用 PeekNamedPipe 非阻塞轮询。

        注意：Windows 上主线程若阻塞在 stdin 的 ReadFile 里，后台线程随后
        import torch/cv2 时加载 DLL 会卡死在系统 loader（表现为 worker 收到
        prepare 后长期 busy 且几乎不占内存/CPU）。因此这里不阻塞读管道，
        改为 10ms 轮询已到达字节并用 os.read 取回。
        控制台/文件重定向（非管道）或非 Windows 平台退回普通逐行迭代。
        """
        stdin = self._stdin
        if os.name == "nt":
            handle = None
            try:
                import ctypes
                import ctypes.wintypes as wt
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.GetStdHandle.restype = wt.HANDLE
                fd = stdin.fileno()
                handle = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
                peek = kernel32.PeekNamedPipe
                peek.argtypes = [wt.HANDLE, wt.LPVOID, wt.DWORD,
                                 wt.LPDWORD, wt.LPDWORD, wt.LPDWORD]
                peek.restype = wt.BOOL
            except Exception:
                handle = None
            if handle:
                avail = wt.DWORD()
                buf = b""
                while not self._shutdown.is_set():
                    if not peek(handle, None, 0, None, ctypes.byref(avail), None):
                        handle = None   # stdin 不是管道：退回普通迭代
                        break
                    if avail.value:
                        try:
                            chunk = os.read(fd, min(65536, max(1, avail.value)))
                        except OSError:
                            chunk = b""
                        if not chunk:
                            break
                        buf += chunk
                        while b"\n" in buf:
                            raw, buf = buf.split(b"\n", 1)
                            yield raw.decode("utf-8", "replace").rstrip("\r")
                    else:
                        time.sleep(0.01)
                if handle is not None:
                    if buf.strip() and not self._shutdown.is_set():
                        yield buf.decode("utf-8", "replace").rstrip("\r")
                    return
        for line in stdin:
            if self._shutdown.is_set():
                break
            yield line

    def serve(self) -> int:
        for line in self._iter_stdin_lines():
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                self.emit({"type": "log", "message": f"忽略非 JSON 输入: {line[:80]}"})
                continue
            try:
                self.handle(msg)
            except Exception as exc:   # 单条命令失败不退出进程
                self._err(msg.get("id"), exc)
            if self._shutdown.is_set():
                break
        self.cmd_cancel({})
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=3)
        return 0


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="云镜神经口型推理子进程")
    parser.add_argument("--root", default=str(Path.cwd()),
                        help="云镜程序根目录（models/neural-venv/neural-engine 所在处）")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args(argv)
    worker = NeuralWorker(args.root, batch_size=args.batch_size, fps=args.fps)
    return worker.serve()


if __name__ == "__main__":
    raise SystemExit(main())
