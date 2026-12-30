# -*- coding: utf-8 -*-
"""云镜神经口型管理器：供 app.py 集成的唯一门面。

模式：
  sprite  精灵口型（文字驱动，现状）—— frame_for_time 恒 None
  neural  神经口型（MuseTalk 本地子进程）—— 不可用时仍干净回退并报原因
  auto    神经可用则用，异常自动回退（推荐给已装模型的用户）

集成约定（drivers/renderer 侧）：
  1. 选形象后 prepare_avatar(avatar_id, idle_frames, sprite_files)
     idle_frames 为待机循环 BGRA ndarray 列表（呼吸/眨眼动画帧）。
  2. 队列下一句可 prerender_next(wav) 提前推理；当前句
     start_utterance(wav, utterance_id)，wait_buffer(超时) 等起播水位
     （默认 12 帧 ≈0.48s），音频起播后 renderer 每帧
     frame_for_time(pts, utterance_id) 取 BGRA 帧，None 则精灵补位。
  3. 一句播完 finish_utterance() 结算（成功清零连续失败计数）；
     打断/切产品 stop_utterance()（不计失败）。
无模型/无 venv/模式 sprite/子进程崩溃时 frame 恒返回 None，不抛异常。
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from core.neural_engine import (
    FrameRingBuffer, NeuralBackend, NeuralError, NeuralLipEngine,
    SubprocessBackend, avatar_cache_key, neural_paths,
)
from core.neural_install import (
    DEFAULT_MIRROR, JobManager, download_models, install_dependencies,
    probe_environment,
)

DEFAULT_SETTINGS = {
    "mode": "auto",               # auto | neural | sprite
    "batch_size": 8,              # 8GB 显存默认 8（官方实时默认 20）
    "max_batch": 16,              # 降级阶梯上调上限
    "fps": 25,
    "start_buffer_frames": 12,    # 起播预渲染水位 ≈0.48s
    "mirror": DEFAULT_MIRROR,     # hf-mirror | huggingface
    "bbox_shift": 0,
    "extra_margin": 10,
    "parsing_mode": "jaw",
}
MODES = ("auto", "neural", "sprite")


def clamp_settings(raw: Optional[dict]) -> dict:
    s = dict(DEFAULT_SETTINGS)
    if isinstance(raw, dict):
        s.update({k: v for k, v in raw.items() if k in DEFAULT_SETTINGS})
    if s["mode"] not in MODES:
        s["mode"] = "auto"
    s["batch_size"] = max(1, min(32, int(s["batch_size"] or 8)))
    s["max_batch"] = max(s["batch_size"], min(32, int(s["max_batch"] or 16)))
    s["fps"] = 25
    s["start_buffer_frames"] = max(1, min(125, int(s["start_buffer_frames"] or 12)))
    if s["mirror"] not in ("hf-mirror", "huggingface"):
        s["mirror"] = DEFAULT_MIRROR
    s["bbox_shift"] = int(s["bbox_shift"] or 0)
    s["extra_margin"] = max(0, min(40, int(s["extra_margin"] or 10)))
    if s["parsing_mode"] not in ("jaw", "raw"):
        s["parsing_mode"] = "jaw"
    return s


class NeuralManager:
    """NeuralManager(root, settings dict 或 getter/setter 回调)。

    settings 传 dict 时就地读写该 dict 的 "neural" 子键（若有）或本身；
    也可传 get_settings=/set_settings= 回调（app 的 store 集成）。
    backend_factory / probe_fn / installer / downloader 可注入（测试）。
    """

    def __init__(self, root: str | Path,
                 settings: Optional[dict] = None,
                 *,
                 get_settings: Optional[Callable[[], dict]] = None,
                 set_settings: Optional[Callable[[dict], None]] = None,
                 backend_factory: Optional[Callable[[], NeuralBackend]] = None,
                 probe_fn: Optional[Callable[[], dict]] = None,
                 job_manager: Optional[JobManager] = None,
                 installer: Optional[Callable] = None,
                 downloader: Optional[Callable] = None):
        self.paths = neural_paths(root)
        self.root = self.paths.root
        self._settings_dict = settings
        self._get_settings = get_settings
        self._set_settings = set_settings
        self._backend_factory = backend_factory
        self._probe_fn = probe_fn
        self.jobs = job_manager or JobManager()
        self._installer = installer or install_dependencies
        self._downloader = downloader or download_models
        self._engine: Optional[NeuralLipEngine] = None
        self._backend: Optional[NeuralBackend] = None
        self._lock = threading.Lock()
        self._probe_cache: Optional[dict] = None
        self._probe_at = 0.0
        self._prepared_avatar: Optional[str] = None
        self._prepared_info: Optional[dict] = None
        self._current_utterance: Optional[str] = None
        self._last_error: Optional[str] = None
        self._test_result: Optional[dict] = None
        self._prerender: Optional[dict] = None

    # -- settings ----------------------------------------------------------
    def settings(self) -> dict:
        if self._get_settings is not None:
            return clamp_settings(self._get_settings())
        raw = self._settings_dict
        if isinstance(raw, dict) and isinstance(raw.get("neural"), dict):
            raw = raw["neural"]
        return clamp_settings(raw)

    def update_settings(self, patch: dict) -> dict:
        merged = {**self.settings(), **(patch or {})}
        merged = clamp_settings(merged)
        if self._set_settings is not None:
            self._set_settings(merged)
        elif isinstance(self._settings_dict, dict):
            if isinstance(self._settings_dict.get("neural"), dict):
                self._settings_dict["neural"].update(merged)
            else:
                self._settings_dict.update(merged)
        # batch 变化即时下发子进程；模式变化不重启引擎（frame 层判定）
        if self._backend is not None:
            setter = getattr(self._backend, "set_batch", None)
            if setter is not None:
                try:
                    setter(merged["batch_size"])
                except Exception:
                    pass
        return merged

    def set_mode(self, mode: str) -> dict:
        return self.update_settings({"mode": mode})

    @property
    def mode(self) -> str:
        return self.settings()["mode"]

    # -- 探测 / 引擎 ---------------------------------------------------------
    def probe(self, refresh: bool = False) -> dict:
        now = time.monotonic()
        if not refresh and self._probe_cache is not None \
                and now - self._probe_at < 10.0:
            return self._probe_cache
        if self._probe_fn is not None:
            result = self._probe_fn()
        else:
            result = probe_environment(self.root)
        self._probe_cache = result
        self._probe_at = now
        return result

    def _fallback_reason(self) -> Optional[str]:
        s = self.settings()
        if s["mode"] == "sprite":
            return "当前为精灵口型模式"
        if self._engine is not None and self._engine.policy.session_disabled:
            return "神经引擎连续失败，本场已禁用（重启或重新试播后恢复）"
        probe = self.probe()
        if not probe.get("models", {}).get("ok", False):
            return probe["models"].get("reason") or "模型未就绪"
        if self._backend_factory is None and not probe.get("venv", {}).get("ok", False):
            return probe["venv"].get("reason") or "neural-venv 不存在"
        if self._backend_factory is None and not probe.get("source", {}).get("ok", False):
            return probe["source"].get("reason") or "MuseTalk 源码缺失"
        if self._engine is not None and self._engine.policy.utterance_fallback:
            return self._last_error or "本句神经推理失败，已回退精灵口型"
        if self._prepared_avatar is None:
            return "形象尚未预计算"
        return None

    def _ensure_engine(self) -> Optional[NeuralLipEngine]:
        """模式/环境不满足返回 None（调用方回退精灵），不抛异常。"""
        s = self.settings()
        if s["mode"] == "sprite":
            return None
        with self._lock:
            if self._engine is not None:
                self._engine.refresh_probe()
                return self._engine if self._engine.enabled else None
            probe = self.probe()
            if not probe.get("models", {}).get("ok", False):
                return None
            if self._backend_factory is None and (
                    not probe.get("venv", {}).get("ok", False)
                    or not probe.get("source", {}).get("ok", False)):
                return None
            try:
                if self._backend_factory is not None:
                    self._backend = self._backend_factory()
                else:
                    self._backend = SubprocessBackend(
                        self.root, batch_size=s["batch_size"], fps=s["fps"])
                self._engine = NeuralLipEngine(
                    self.paths.models_dir, backend=self._backend,
                    fps=s["fps"],
                    start_buffer_frames=s["start_buffer_frames"],
                    base_batch=s["batch_size"], max_batch=s["max_batch"])
            except Exception as exc:
                self._last_error = str(exc)
                self._engine = None
                self._backend = None
                return None
            return self._engine if self._engine.enabled else None

    @property
    def active_engine(self) -> str:
        if self.mode == "sprite":
            return "sprite"
        engine = self._engine
        if engine is not None and engine.enabled \
                and not engine.policy.utterance_fallback \
                and self._prepared_avatar is not None:
            return "neural"
        # 尚未建引擎但环境就绪时，auto/neural 视为 neural 待命
        if engine is None and self._fallback_reason() in (None, "形象尚未预计算"):
            return "neural"
        return "sprite"

    def status(self) -> dict:
        s = self.settings()
        engine_status = self._engine.status() if self._engine else None
        return {
            "mode": s["mode"],
            "settings": s,
            "probe": self.probe(),
            "job": self.jobs.status(),
            "engine": engine_status,
            "test": self._test_result,
            "active_engine": self.active_engine,
            "fallback_reason": self._fallback_reason(),
            "prepared_avatar": self._prepared_avatar,
            "prepared": self._prepared_info,
            "current_utterance": self._current_utterance,
            "buffered_frames": (self._engine.buffer.buffered
                                if self._engine else 0),
            "session_disabled": bool(self._engine
                                     and self._engine.policy.session_disabled),
            "last_error": self._last_error,
        }

    # -- 安装 / 下载 / 试播 ----------------------------------------------------
    def start_install(self) -> bool:
        def fn(progress_cb, log_cb, cancel):
            result = self._installer(self.root, progress_cb=progress_cb,
                                     log_cb=log_cb, cancel=cancel)
            self._probe_cache = None
            return result
        return self.jobs.start("install", fn)

    def start_download(self, mirror: Optional[str] = None) -> bool:
        chosen = mirror or self.settings()["mirror"]
        if mirror:
            self.update_settings({"mirror": mirror})

        def fn(progress_cb, log_cb, cancel):
            result = self._downloader(self.root, mirror=chosen,
                                      progress_cb=progress_cb,
                                      log_cb=log_cb, cancel=cancel)
            self._probe_cache = None
            if self._engine is not None:
                self._engine.refresh_probe()
            return result
        return self.jobs.start("download", fn)

    def cancel(self) -> bool:
        """取消当前安装/下载/试播 job。"""
        return self.jobs.cancel()

    def retry_job(self) -> bool:
        return self.jobs.retry()

    def run_test(self, wav_path: str, wait: bool = False,
                 timeout: Optional[float] = None,
                 prepare_fn: Optional[Callable] = None) -> Any:
        """试播验证：整句推理测 fps/显存/首帧延迟，结果进 status()["test"]。
        默认异步 job 返回 bool；wait=True 同步返回结果 dict（失败抛错信息在 dict）。
        prepare_fn(progress_cb=..., cancel=...) 可选：未预计算时在 job 内自动
        预计算（不阻塞 HTTP），返回 {ok, reason}。"""
        def fn(progress_cb, log_cb, cancel):
            engine = self._ensure_engine()
            if engine is None:
                raise NeuralError(self._fallback_reason()
                                  or "神经引擎不可用，无法试播")
            if prepare_fn is not None:
                progress_cb({"progress": 0.05,
                             "message": "检查形象预计算缓存"})
                info = prepare_fn(progress_cb=progress_cb, cancel=cancel)
                if not isinstance(info, dict) or not info.get("ok"):
                    reason = (info or {}).get("reason") if isinstance(info, dict) else None
                    raise NeuralError(reason or "形象预计算失败")
                engine = self._engine or engine
            if self._prepared_avatar is None:
                raise NeuralError("请先选择形象并完成预计算，再试播验证")
            progress_cb({"progress": 0.35, "message": "加载模型并推理试播句"})
            backend = self._backend
            bench = getattr(backend, "benchmark", None)
            if bench is None:
                raise NeuralError("当前后端不支持试播验证")
            result = bench(wav_path, engine.prep)
            result = {"wav": str(wav_path), **result,
                      "ok": bool(result.get("frames")),
                      "realtime": bool(result.get("fps")
                                       and result["fps"] >= 25)}
            self._test_result = result
            log_cb(f"试播完成: fps={result.get('fps')} "
                   f"vram_mb={result.get('vram_mb')} "
                   f"first_frame_ms={result.get('first_frame_ms')}")
            progress_cb({"progress": 1.0, "message": "试播完成"})
            return result

        if wait:
            try:
                return fn(lambda _i: None, lambda _m: None, threading.Event())
            except Exception as exc:
                self._test_result = {"wav": str(wav_path), "ok": False,
                                     "error": str(exc)}
                return self._test_result
        return self.jobs.start("test", fn)

    # -- 形象预计算 ------------------------------------------------------------
    def prepare_avatar(self, avatar_id: str, idle_frames: list,
                       sprite_files: Optional[list] = None) -> dict:
        """同步预计算（首次可能数分钟，app 应放后台线程；缓存命中秒回）。
        返回 {ok, cache_key, frame_count, cache_hit, reason}，不抛异常。"""
        s = self.settings()
        key = avatar_cache_key(avatar_id, sprite_files or [],
                               bbox_shift=s["bbox_shift"],
                               extra_margin=s["extra_margin"],
                               parsing_mode=s["parsing_mode"])
        engine = self._ensure_engine()
        if engine is None:
            info = {"ok": False, "cache_key": key, "frame_count": 0,
                    "cache_hit": False,
                    "reason": self._fallback_reason() or "神经引擎不可用"}
            self._prepared_info = info
            return info
        try:
            ok = engine.set_avatar(avatar_id, list(idle_frames or []),
                                   cache_key=key, sprite_files=sprite_files)
        except Exception as exc:
            self._last_error = str(exc)
            info = {"ok": False, "cache_key": key, "frame_count": 0,
                    "cache_hit": False, "reason": str(exc)}
            self._prepared_info = info
            return info
        prep = engine.prep
        info = {"ok": bool(ok), "cache_key": key,
                "frame_count": prep.frame_count if prep else 0,
                "shape": list(prep.shape) if prep and prep.shape else None,
                "cache_hit": bool(prep.cache_hit) if prep else False,
                "reason": None if ok else "预计算未就绪"}
        if ok:
            self._prepared_avatar = avatar_id
        self._prepared_info = info
        return info

    # -- 播报 ------------------------------------------------------------------
    def prerender_next(self, wav_path: str,
                       utterance_id: Optional[str] = None) -> bool:
        """提前推理下一句到独立缓冲；start_utterance 同 wav/id 时直接接管。
        当前句推理未结束时子进程忙会失败并记录，届时 start 时正常推理。"""
        engine = self._ensure_engine()
        if engine is None or self._prepared_avatar is None:
            return False
        self._cancel_prerender()
        s = self.settings()
        buffer = FrameRingBuffer(fps=s["fps"],
                                 start_buffer_frames=s["start_buffer_frames"])
        cancel = threading.Event()
        state = {"wav": str(wav_path), "utterance_id": utterance_id,
                 "buffer": buffer, "cancel": cancel, "done": False,
                 "error": None, "frames": 0}
        backend, prep = self._backend, engine.prep

        def run() -> None:
            try:
                state["frames"] = backend.infer_utterance(
                    prep, str(wav_path), buffer, cancel,
                    utterance_id=utterance_id)
            except Exception as exc:
                if not cancel.is_set():
                    state["error"] = str(exc)
            finally:
                state["done"] = True

        state["thread"] = threading.Thread(target=run, daemon=True,
                                           name="neural-prerender")
        self._prerender = state
        state["thread"].start()
        return True

    def _cancel_prerender(self) -> None:
        if self._prerender is not None:
            self._prerender["cancel"].set()
            self._prerender = None

    def start_utterance(self, wav_path: str,
                        utterance_id: Optional[str] = None) -> bool:
        engine = self._ensure_engine()
        if engine is None or self._prepared_avatar is None:
            return False
        pre = self._prerender
        if pre is not None and pre["wav"] == str(wav_path) and (
                utterance_id is None or pre["utterance_id"] in (None, utterance_id)):
            self._prerender = None
            self._current_utterance = utterance_id
            return engine.adopt_prerender(pre["buffer"], utterance_id)
        self._cancel_prerender()
        self._current_utterance = utterance_id
        return engine.start_utterance(str(wav_path), utterance_id=utterance_id)

    def stop_utterance(self) -> None:
        self._cancel_prerender()
        if self._engine is not None:
            self._engine.stop_utterance()
        self._current_utterance = None

    def finish_utterance(self, success: Optional[bool] = None) -> None:
        if self._engine is not None:
            self._engine.finish_utterance(success)
        self._current_utterance = None

    def frame_for_time(self, pts: float,
                       utterance_id: Optional[str] = None):
        """取 BGRA ndarray；任何不可用情形返回 None（精灵补位），不抛异常。"""
        if self.mode == "sprite" or self._engine is None:
            return None
        if utterance_id is not None and self._current_utterance is not None \
                and utterance_id != self._current_utterance:
            return None
        try:
            img = self._engine.frame_for_time(pts, utterance_id=utterance_id)
        except Exception as exc:
            self._last_error = str(exc)
            return None
        if img is None:
            return None
        # 只放行 BGRA ndarray（占位/异常帧一律回退精灵）
        shape = getattr(img, "shape", None)
        if shape is None or len(shape) != 3 or shape[2] != 4:
            return None
        return img

    def wait_buffer(self, timeout: float,
                    min_frames: Optional[int] = None) -> bool:
        """等预渲染缓冲达到起播水位（默认 settings.start_buffer_frames）。"""
        if self._engine is None:
            return False
        return self._engine.wait_buffer(timeout, min_frames)

    def shutdown(self) -> None:
        self.stop_utterance()
        self.jobs.cancel()
        if self._backend is not None:
            shutdown = getattr(self._backend, "shutdown", None)
            if shutdown is not None:
                try:
                    shutdown()
                except Exception:
                    pass
