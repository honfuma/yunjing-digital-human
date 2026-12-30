# -*- coding: utf-8 -*-
"""云镜数字人直播助手 — local virtual-camera studio for digital-human live streaming."""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core import assets, camera as camera_mod, drivers
from core import textdrive as textdrive_mod
from core.store import SCRIPT_CATEGORIES, UserStore
from core.camera import CAMERA_NAME, CameraOutput, camera_registration
from core.renderer import Renderer
try:
    from core.neural_manager import NeuralManager
except Exception as _neural_import_err:  # neural engine is optional; never block startup
    NeuralManager = None
    print("[neural] manager unavailable:", _neural_import_err)
from core.assets import AVATARS, RUNTIME, DEFAULT_SCRIPT, DEFAULT_TICKER

# pythonw has no console streams: send logs to a file
if sys.stdout is None or sys.stderr is None:
    os.makedirs(RUNTIME, exist_ok=True)
    _logf = open(os.path.join(RUNTIME, "app.log"), "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _logf
    if sys.stderr is None:
        sys.stderr = _logf

APP_NAME = "云镜数字人直播助手"
APP_VERSION = "2.1.3"
DEFAULT_PORT = 8765
MAX_UPLOAD = 200 * 1024 * 1024

DEFAULT_STATE = {
    "avatar_id": "zhixia",
    "bg_color": "#143D3B",
    "bg_image": None,
    "bg_transparent": False,
    "bg_key_color": "#00FF00",
    "danmaku_overlay": True,
    "avatar_x": 0.655,
    "overlay_enabled": True,
    "brand": "云镜数字人",
    "eyebrow": "源头工厂 · 直播专场",
    "title": "好物焕新季",
    "subtitle": "精选好物 · 工厂直供 · 贴心服务",
    "points": "免费出方案,现货速发,工程配套",
    "ticker": DEFAULT_TICKER,
    "resolution": "1280x720",
}
STR_LIMITS = {"brand": 18, "eyebrow": 24, "title": 24, "subtitle": 42, "points": 64, "ticker": 130}
RESOLUTIONS = {"1280x720": (1280, 720), "1920x1080": (1920, 1080)}


class Studio:
    def __init__(self):
        self.lock = threading.RLock()
        self.path = os.path.join(RUNTIME, "state.json")
        self.state = dict(DEFAULT_STATE)
        self._load()

    def _load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                for k in DEFAULT_STATE:
                    if k in saved:
                        self.state[k] = saved[k]
        except Exception:
            pass
        # validate
        try:
            if assets.get_avatar_meta(self.state.get("avatar_id")) is None:
                self.state["avatar_id"] = "zhixia"
        except Exception:
            self.state["avatar_id"] = "zhixia"
        if self.state.get("bg_image") not in (None, "custom"):
            self.state["bg_image"] = None
        self.state["bg_transparent"] = bool(self.state.get("bg_transparent", False))
        self.state["danmaku_overlay"] = bool(self.state.get("danmaku_overlay", True))
        if not assets.is_valid_hex(self.state.get("bg_key_color", "")):
            self.state["bg_key_color"] = "#00FF00"
        if not assets.is_valid_hex(self.state.get("bg_color", "")):
            self.state["bg_color"] = DEFAULT_STATE["bg_color"]
        if self.state.get("resolution") not in RESOLUTIONS:
            self.state["resolution"] = "1280x720"

    def save(self):
        try:
            os.makedirs(RUNTIME, exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.state, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)
        except Exception as e:
            print("[state] save failed:", e)

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.state)

    def resolution(self) -> tuple[int, int]:
        with self.lock:
            return RESOLUTIONS.get(self.state.get("resolution", "1280x720"), (1280, 720))

    def current_meta(self) -> dict:
        with self.lock:
            cid = self.state.get("avatar_id", "zhixia")
        meta = assets.get_avatar_meta(cid)
        if meta is None:
            meta = assets.get_avatar_meta("zhixia")
        return meta

    def update(self, patch: dict) -> dict:
        if not isinstance(patch, dict):
            raise ValueError("invalid payload")
        with self.lock:
            for k, v in patch.items():
                if k not in DEFAULT_STATE:
                    continue
                if k in ("overlay_enabled", "danmaku_overlay"):
                    self.state[k] = bool(v)
                elif k == "bg_key_color":
                    if assets.is_valid_hex(str(v)):
                        self.state[k] = str(v).upper()
                elif k == "avatar_id":
                    if assets.get_avatar_meta(str(v)) is not None:
                        self.state[k] = str(v)
                elif k == "bg_color":
                    if assets.is_valid_hex(str(v)):
                        self.state[k] = str(v).upper()
                        if not (isinstance(patch.get("bg_transparent"), bool) and patch.get("bg_transparent")):
                            self.state["bg_transparent"] = False
                elif k == "bg_image":
                    if v in (None, "custom"):
                        self.state[k] = v
                        if v == "custom":
                            self.state["bg_transparent"] = False
                elif k == "bg_transparent":
                    self.state[k] = bool(v)
                    if self.state[k]:
                        self.state["bg_image"] = None
                elif k == "avatar_x":
                    try:
                        f = float(v)
                        self.state[k] = round(max(0.28, min(0.76, f)), 3)
                    except Exception:
                        pass
                elif k == "resolution":
                    if v in RESOLUTIONS:
                        self.state[k] = v
                elif k in STR_LIMITS:
                    s = "" if v is None else str(v)
                    # keep single-line for overlay fields
                    s = s.replace("\r", " ").replace("\n", " ")
                    self.state[k] = s[:STR_LIMITS[k]]
            self.save()
            return dict(self.state)


class AppContext:
    def __init__(self):
        self.studio = Studio()
        self.drivers = drivers.DriverManager()
        self.camera = CameraOutput()
        self.renderer = Renderer(self.studio, self.drivers, self.camera)
        self.cameras_cache: list[str] | None = None
        self.cameras_lock = threading.Lock()
        self.started_at = time.time()
        self.server = None
        self.stage_proc = None
        self.last_cam_frames = 0
        self.last_cam_change = time.time()
        self.last_cam_recover = 0.0

        # ---- user store, speech queue, danmaku (v1.5.0: queue persisted)
        self.store = UserStore()
        drivers.set_lipsync_settings(self.store.get_lipsync()["settings"])
        self._q_lock = threading.RLock()
        _saved_q = self.store.load_queue()
        self._q_items: list[dict] = _saved_q["items"]
        self._q_held: list[dict] = _saved_q["held"]
        self._q_playlist: list[dict] = list(self._q_items) + list(self._q_held)
        self._q_current: dict | None = None
        self._q_loop = _saved_q["loop"]
        self._q_paused = _saved_q["paused"]
        self._q_busy = False          # synthesising the next item
        self._q_generation = 0        # bumped on stop so stale work is dropped
        self.danmaku_recent: list[dict] = []
        self._rule_cooldown: dict[str, float] = {}
        # ---- neural lip engine (v1.7.0, optional; sprite fallback always)
        self.neural = None
        self._neural_prepared_avatar = None
        self._neural_preparing = False
        self._neural_prep_lock = threading.Lock()
        self._neural_last_pts = {}
        self._neural_wav_by_utterance = {}
        self._q_prefetched = None
        if NeuralManager is not None:
            try:
                self.neural = NeuralManager(
                    ROOT_DIR,
                    get_settings=self.store.get_neural_settings,
                    set_settings=self.store.set_neural_settings)
            except TypeError:
                try:
                    self.neural = NeuralManager(ROOT_DIR, self.store.get_neural_settings())
                except Exception as e:
                    print("[neural] init failed, sprite fallback:", e)
            except Exception as e:
                print("[neural] init failed, sprite fallback:", e)
        self.renderer.neural_provider = self._neural_frame
        threading.Thread(target=self._queue_worker, name="speech-queue", daemon=True).start()

    # ------------------------------------------------------------ voice helpers
    def voice_params(self, body: dict) -> dict:
        """Resolve {voice_id|voice, rate, pitch, volume} into playback params.

        A saved voice profile supplies defaults; explicit fields in the
        request (the console sliders) win.
        """
        profile = None
        if body.get("voice_id"):
            profile = self.store.get_voice(str(body["voice_id"]))
        voice = body.get("voice") or (profile or {}).get("edge_voice") or "xiaoxiao"
        info = drivers.resolve_voice(str(voice))

        def _num(key, default, lo, hi):
            raw = body.get(key, (profile or {}).get(key, default))
            try:
                return max(lo, min(hi, int(round(float(raw)))))
            except Exception:
                return default
        rate = _num("rate", 8, -30, 40)
        pitch = _num("pitch", 0, -25, 25)
        volume = _num("volume", 100, 0, 150)
        label = (profile or {}).get("name") or info["label"].split("·")[0].strip()
        return {"voice": info["edge"], "label": label, "rate": rate, "pitch": pitch,
                "volume": volume, "gain": volume / 100.0}

    def speak_now(self, text: str, vp: dict, label: str, loop: bool = False):
        """Synthesise and play one sentence immediately (replacing current)."""
        self.drivers.loading = True
        self.drivers.stop()
        try:
            wav = drivers.synth_tts(text, vp["voice"], vp["rate"], vp["pitch"])
            self.start_playback_neural(wav, loop=loop, label=label, gain=vp["gain"])
        finally:
            self.drivers.loading = False


    # ------------------------------------------------------------ neural engine (v1.7.0)
    def _neural_settings(self) -> dict:
        return self.store.get_neural_settings()

    def neural_status(self) -> dict:
        settings = self._neural_settings()
        if self.neural is None:
            return {"settings": settings,
                    "probe": {"state": "unavailable", "reasons": ["神经引擎模块不可用"],
                              "gpu_name": None, "vram_gb": None, "driver": None,
                              "disk_free_gb": None, "ffmpeg": bool(drivers.find_ffmpeg()),
                              "python310": None, "venv_ready": False, "models_ready": False,
                              "missing_files": [], "corrupt_files": []},
                    "job": {"kind": None, "state": "idle", "progress": 0.0,
                            "message": "", "log_tail": [], "error": ""},
                    "engine": {"active_engine": "sprite",
                               "fallback_reason": "神经引擎模块不可用",
                               "buffered_frames": 0, "can_start_audio": False,
                               "session_disabled": False},
                    "test": self.store.get_neural_test(),
                    "download_bytes": 4390000000}
        try:
            st = self.neural.status()
        except Exception as e:
            st = {"probe": {"state": "failed", "reasons": [str(e)]},
                  "engine": {"active_engine": "sprite", "fallback_reason": str(e)}}
        st.setdefault("settings", settings)
        if not st.get("test"):
            st["test"] = self.store.get_neural_test()
        # flatten nested probe into the console contract shape
        raw_probe = st.get("probe") if isinstance(st.get("probe"), dict) else {}
        if "gpu" in raw_probe:
            gpu = raw_probe.get("gpu") or {}
            disk = raw_probe.get("disk") or {}
            models = raw_probe.get("models") or {}
            reasons = [x.get("reason") for x in
                       (gpu, disk, raw_probe.get("ffmpeg") or {},
                        raw_probe.get("python310") or {},
                        raw_probe.get("venv") or {}, models,
                        raw_probe.get("source") or {})
                       if isinstance(x, dict) and x.get("reason")]
            st["probe"] = {
                "state": ("ready" if raw_probe.get("ready_to_run") else
                          "degraded" if gpu.get("ok") else "unavailable"),
                "reasons": reasons,
                "gpu_name": gpu.get("name"), "vram_gb": gpu.get("vram_gb"),
                "driver": gpu.get("driver"),
                "disk_free_gb": disk.get("free_gb"),
                "ffmpeg": bool((raw_probe.get("ffmpeg") or {}).get("ok")),
                "python310": (raw_probe.get("python310") or {}).get("path") or False,
                "venv_ready": bool((raw_probe.get("venv") or {}).get("ok")),
                "models_ready": bool(models.get("ok")),
                "missing_files": models.get("missing_files", []),
                "corrupt_files": models.get("corrupt_files", []),
                "ready_to_install": bool(raw_probe.get("ready_to_install")),
                "ready_to_run": bool(raw_probe.get("ready_to_run")),
                "detail": raw_probe}
            st["download_bytes"] = models.get("total_bytes") or 4393060905
        # normalise manager status into the console contract shape
        raw_eng = st.get("engine") if isinstance(st.get("engine"), dict) else {}
        eng = {"active_engine": st.get("active_engine") or "sprite",
               "fallback_reason": st.get("fallback_reason") or "",
               "buffered_frames": st.get("buffered_frames", 0),
               "can_start_audio": bool(raw_eng.get("can_start_audio")),
               "session_disabled": bool(st.get("session_disabled")),
               "state": raw_eng.get("state"),
               "prepared_avatar": st.get("prepared_avatar"),
               "last_error": st.get("last_error")}
        if self.renderer.neural_active:
            eng["active_engine"] = "neural"
            eng["fallback_reason"] = ""
        st["engine"] = eng
        st.setdefault("download_bytes", 4393060905)
        return st

    def _idle_frames_for(self, meta: dict, count: int = 75):
        """~3s idle loop frames (blink cycle) from the layered sprite."""
        pack = self.renderer._get_pack(meta)
        frames = []
        for i in range(count):
            phase = (i % 75) / 25.0
            blink = 0.0
            if 1.20 <= phase <= 1.36:      # one natural blink per loop
                blink = 1.0 - abs(phase - 1.28) / 0.08
            frames.append(pack.compose(0.0, max(0.0, min(1.0, blink))))
        return frames

    def _neural_avatar_args(self):
        meta = self.studio.current_meta()
        aid = meta.get("id")
        d = os.path.join(assets.AVATARS, str(aid))
        sprite_files = [os.path.join(d, f) for f in
                        ("base.png", "half.png", "open.png", "blink.png")
                        if os.path.exists(os.path.join(d, f))]
        return meta, aid, sprite_files

    def _prepare_avatar_sync(self, progress_cb=None, cancel=None) -> dict:
        """同步预计算当前选中形象；互斥锁保证并发调用不会重复 precompute。"""
        if self.neural is None or self._neural_settings().get("mode") == "sprite":
            return {"ok": False, "cache_key": "", "frame_count": 0,
                    "cache_hit": False, "reason": "当前为精灵口型模式"}
        meta, aid, sprite_files = self._neural_avatar_args()
        if self._neural_prepared_avatar == aid:
            return {"ok": True, "cache_key": "", "frame_count": 0,
                    "cache_hit": True, "reason": None}
        with self._neural_prep_lock:
            if self._neural_prepared_avatar == aid:
                return {"ok": True, "cache_key": "", "frame_count": 0,
                        "cache_hit": True, "reason": None}
            if cancel is not None and cancel.is_set():
                return {"ok": False, "reason": "已取消"}
            try:
                if progress_cb:
                    progress_cb({"progress": 0.08, "message": "生成待机帧素材"})
                idle = self._idle_frames_for(meta)
                if cancel is not None and cancel.is_set():
                    return {"ok": False, "reason": "已取消"}
                if progress_cb:
                    progress_cb({"progress": 0.2,
                                 "message": "加载模型并预计算形象（首次约 20~40 秒）"})
                info = self.neural.prepare_avatar(aid, idle, sprite_files)
            except Exception as e:
                print("[neural] avatar prepare failed, sprite fallback:", e)
                info = {"ok": False, "reason": str(e)}
            if isinstance(info, dict) and info.get("ok"):
                self._neural_prepared_avatar = aid
            if progress_cb and isinstance(info, dict) and info.get("ok"):
                progress_cb({"progress": 1.0, "message": "形象预计算完成"})
            return info if isinstance(info, dict) else {
                "ok": False, "reason": "预计算返回异常"}

    def ensure_neural_avatar(self, wait: bool = False) -> bool:
        if self.neural is None or self._neural_settings().get("mode") == "sprite":
            return False
        _, aid, _ = self._neural_avatar_args()
        if self._neural_prepared_avatar == aid:
            return True
        if wait:
            info = self._prepare_avatar_sync()
            return bool(info.get("ok")) and self._neural_prepared_avatar == aid
        if self._neural_preparing:
            return False
        jobs = getattr(self.neural, "jobs", None)
        if jobs is not None and jobs.running:
            return False
        self._neural_preparing = True

        def _job(progress_cb, log_cb, cancel):
            try:
                info = self._prepare_avatar_sync(progress_cb=progress_cb,
                                                 cancel=cancel)
                if not info.get("ok"):
                    raise RuntimeError(info.get("reason") or "形象预计算失败")
                log_cb(f"形象预计算完成: {aid} frames={info.get('frame_count')} "
                       f"cache_hit={info.get('cache_hit')}")
                progress_cb({"progress": 1.0, "message": "形象预计算完成"})
                return info
            finally:
                self._neural_preparing = False

        if jobs is not None:
            try:
                started = bool(jobs.start("prepare", _job))
            except Exception as e:
                print("[neural] start prepare job failed:", e)
                started = False
            if not started:
                self._neural_preparing = False
            return False

        def _prep():
            try:
                _job(lambda _i: None, lambda _m: None, threading.Event())
            except Exception as e:
                print("[neural] avatar prepare failed, sprite fallback:", e)
        threading.Thread(target=_prep, name="neural-prepare", daemon=True).start()
        return False

    def start_playback_neural(self, wav, loop=False, label="", gain=1.0,
                              utterance_id=None, prerendered=False):
        """Start playback, pre-rendering neural mouth frames when available.

        Audio waits (briefly) for the ~12-frame start buffer so the neural
        mouth is ahead of the voice on 3060/4060-class GPUs; on timeout the
        sentence still plays with sprite fallback frames filling gaps.
        """
        uid = utterance_id or uuid.uuid4().hex[:12]
        self._neural_wav_by_utterance = {uid: wav}
        self._neural_last_pts = {}
        started = False
        if self.neural is not None and self._neural_settings().get("mode") != "sprite":
            try:
                if prerendered:
                    started = True
                elif self.ensure_neural_avatar(wait=True):
                    started = bool(self.neural.start_utterance(wav, uid))
                if started:
                    try:
                        self.neural.wait_buffer(timeout=1.2)
                    except Exception:
                        pass
            except Exception as e:
                print("[neural] start failed, sprite fallback:", e)
                started = False
        return self.drivers.start_playback(wav, loop=loop, label=label, speak=True,
                                           gain=gain, utterance_id=uid)

    def _neural_frame(self, pts, utterance_id, avatar_id):
        if self.neural is None or self._neural_settings().get("mode") == "sprite":
            return None
        if avatar_id and self._neural_prepared_avatar not in (None, avatar_id):
            self.ensure_neural_avatar()
            return None
        last = self._neural_last_pts.get(utterance_id)
        if last is not None and pts < last - 0.5:
            # loop wrap: re-render the same utterance for the next pass
            wav = self._neural_wav_by_utterance.get(utterance_id)
            if wav:
                try:
                    self.neural.start_utterance(wav, utterance_id)
                except Exception:
                    pass
        self._neural_last_pts[utterance_id] = pts
        try:
            return self.neural.frame_for_time(pts, utterance_id)
        except TypeError:
            try:
                return self.neural.frame_for_time(pts)
            except Exception:
                return None
        except Exception:
            return None

    def _prefetch_next(self):
        """Pre-synth + pre-render the next matched queue item while the
        current sentence plays (3060/4060 throughput headroom)."""
        with self._q_lock:
            cur_prod = self.store.current_product()
            nxt = next((i for i in self._q_items
                        if textdrive_mod.script_matches_product(
                            i, (cur_prod or {}).get("id"))), None)
            if nxt is None or (self._q_prefetched or {}).get("item_id") == nxt.get("id"):
                return
            item = dict(nxt)
        def _work():
            try:
                vp = item.get("voice_params") or self.voice_params({})
                wav = drivers.synth_tts(item["text"], vp["voice"], vp["rate"], vp["pitch"])
                uid = uuid.uuid4().hex[:12]
                prerendered = False
                if self.neural is not None and \
                        self._neural_settings().get("mode") != "sprite" and \
                        self.ensure_neural_avatar(wait=True):
                    try:
                        prerendered = bool(self.neural.prerender_next(wav, uid))
                    except TypeError:
                        prerendered = bool(self.neural.prerender_next(wav))
                    except Exception:
                        prerendered = False
                with self._q_lock:
                    self._q_prefetched = {"item_id": item.get("id"), "wav": wav,
                                          "utterance_id": uid,
                                          "prerendered": prerendered}
            except Exception as e:
                print("[queue] prefetch failed:", e)
        threading.Thread(target=_work, name="queue-prefetch", daemon=True).start()

    # ------------------------------------------------------------ speech queue (v1.5.0)
    def _q_save(self):
        try:
            self.store.save_queue(self._q_items, self._q_held, self._q_loop, self._q_paused)
        except Exception as e:
            print("[queue] save failed:", e)

    def _q_annotate(self, item: dict) -> dict:
        out = dict(item)
        cur = self.store.current_product()
        out["matched"] = textdrive_mod.script_matches_product(out, (cur or {}).get("id"))
        if not out["matched"] and not out.get("held_reason"):
            out["held_reason"] = textdrive_mod.mismatch_reason(
                out, cur, self.store.product_names())
        names = self.store.product_names()
        out["product_name"] = names.get(str(out.get("product_id")), "") if out.get("product_id") else "通用话术"
        return out

    def queue_status(self) -> dict:
        with self._q_lock:
            pending = [self._q_annotate(i) for i in self._q_items]
            held = [self._q_annotate(i) for i in self._q_held]
            current = self._q_annotate(self._q_current) if self._q_current else None
            nxt = next((i for i in pending if i["matched"]), None)
            cur_prod = self.store.current_product()
            return {"pending": pending, "held": held, "current": current, "next": nxt,
                    "loop": self._q_loop, "paused": self._q_paused, "busy": self._q_busy,
                    "current_product": cur_prod,
                    "match_ok": bool(current is None or current["matched"]),
                    "match_warning": ("" if current is None or current["matched"] else
                                      "当前话术与在播产品不匹配：" + current.get("held_reason", ""))}

    def _q_refilter_locked(self):
        """Re-partition pending+held against the current on-air product."""
        cur = self.store.current_product()
        playable, held = textdrive_mod.partition_queue(
            self._q_items + self._q_held, cur, self.store.product_names())
        self._q_items, self._q_held = playable, held
        self._q_save()

    def queue_refilter(self):
        with self._q_lock:
            self._q_refilter_locked()

    def queue_play(self, items: list[dict], loop: bool = False, replace: bool = True):
        clean = [dict(i) for i in items if str(i.get("text", "")).strip()]
        if not clean:
            raise ValueError("队列里没有可播报的话术")
        for i in clean:
            i.setdefault("id", uuid.uuid4().hex[:12])
        with self._q_lock:
            if replace:
                self._q_generation += 1
                self._q_items = list(clean)
                self._q_held = []
                self._q_playlist = list(clean)
                self._q_current = None
                self._q_paused = False
            else:
                self._q_items.extend(clean)
                self._q_playlist.extend(clean)
            self._q_loop = bool(loop)
            self._q_refilter_locked()
        if replace:
            self.drivers.stop()

    def queue_add(self, items: list[dict], front: bool = False):
        clean = [dict(i) for i in items if str(i.get("text", "")).strip()]
        for i in clean:
            i.setdefault("id", uuid.uuid4().hex[:12])
        with self._q_lock:
            if front:
                self._q_items = clean + self._q_items
            else:
                self._q_items.extend(clean)
            self._q_playlist.extend(clean)
            self._q_refilter_locked()
        return clean

    def queue_stop(self):
        with self._q_lock:
            self._q_generation += 1
            self._q_items = []
            self._q_held = []
            self._q_playlist = []
            self._q_current = None
            self._q_loop = False
            self._q_paused = False
            self._q_save()

    def queue_clear(self):
        """Clear pending+held but let the current sentence finish."""
        with self._q_lock:
            self._q_items = []
            self._q_held = []
            self._q_playlist = [self._q_current] if self._q_current else []
            self._q_loop = False
            self._q_save()

    def queue_pause(self, paused: bool):
        with self._q_lock:
            self._q_paused = bool(paused)
            self._q_save()

    def queue_remove(self, item_id: str) -> bool:
        with self._q_lock:
            before = len(self._q_items) + len(self._q_held)
            self._q_items = [i for i in self._q_items if i.get("id") != item_id]
            self._q_held = [i for i in self._q_held if i.get("id") != item_id]
            self._q_playlist = [i for i in self._q_playlist if i.get("id") != item_id]
            self._q_save()
            return len(self._q_items) + len(self._q_held) < before

    def queue_reorder(self, item_id: str, to_index: int | None = None,
                      direction: int = 0) -> bool:
        with self._q_lock:
            idx = next((n for n, i in enumerate(self._q_items)
                        if i.get("id") == item_id), None)
            if idx is None:
                return False
            target = idx + direction if direction else (to_index if to_index is not None else idx)
            self._q_items = textdrive_mod.move_item(self._q_items, idx, target)
            self._q_save()
            return True

    def queue_skip(self):
        if self.drivers.mode == "audio" and self.drivers.source == "playback":
            self.drivers.stop()

    def _queue_worker(self):
        while True:
            time.sleep(0.2)
            try:
                self._queue_tick()
            except Exception as e:
                print("[queue]", e)

    def _queue_tick(self):
        with self._q_lock:
            if self._q_busy or self._q_paused:
                return
            playing = (self.drivers.mode == "audio" and self.drivers.source == "playback")
            if playing or self.drivers.loading:
                return
            if self.drivers.mode != "idle":
                return
            if self._q_current is not None:
                self._q_current = None
            # only scripts matching the on-air product (or generic) may play;
            # mismatched ones are held with a reason, never spoken
            self._q_refilter_locked()
            if not self._q_items:
                if self._q_loop and self._q_playlist:
                    cur = self.store.current_product()
                    playable, _held = textdrive_mod.partition_queue(
                        self._q_playlist, cur, self.store.product_names())
                    if not playable:
                        return  # everything held: wait for product switch
                    self._q_items = [dict(i, id=uuid.uuid4().hex[:12]) for i in playable]
                    self._q_save()
                else:
                    return
            item = self._q_items.pop(0)
            self._q_current = item
            self._q_busy = True
            generation = self._q_generation
            self._q_save()
        try:
            vp = item.get("voice_params") or self.voice_params({})
            prefetched = self._q_prefetched if (self._q_prefetched or {}).get(
                "item_id") == item.get("id") else None
            wav = (prefetched or {}).get("wav") or drivers.synth_tts(
                item["text"], vp["voice"], vp["rate"], vp["pitch"])
            with self._q_lock:
                if generation != self._q_generation:
                    return
                # product may have switched during synthesis
                cur = self.store.current_product()
                if not textdrive_mod.script_matches_product(item, (cur or {}).get("id")):
                    item = dict(item)
                    item["held_reason"] = textdrive_mod.mismatch_reason(
                        item, cur, self.store.product_names())
                    self._q_held.append(item)
                    self._q_current = None
                    self._q_save()
                    return
            label = item.get("label") or item.get("title") or "话术播报"
            self.start_playback_neural(
                wav, loop=False, label=label, gain=vp["gain"],
                utterance_id=(prefetched or {}).get("utterance_id"),
                prerendered=bool((prefetched or {}).get("prerendered")))
            self._q_prefetched = None
            self._prefetch_next()
        except Exception as e:
            self.drivers.last_error = str(e)
            print("[queue] synth/play failed:", e)
            with self._q_lock:
                if generation == self._q_generation:
                    self._q_current = None
        finally:
            with self._q_lock:
                self._q_busy = False

    # ------------------------------------------------------------ products (v1.5.0)
    def set_on_air_product(self, pid, policy: str | None = None) -> dict:
        """Switch on-air product: sync overlay, re-filter queue, handle a
        currently-speaking mismatched script per policy."""
        product = self.store.set_current_product(pid)
        if policy in ("finish_current", "interrupt"):
            self.store.set_product_settings({"switch_policy": policy})
        policy = self.store.list_products()["settings"].get("switch_policy", "finish_current")
        if product:
            patch = {"title": product["name"]}
            sub = " · ".join(x for x in (product.get("price", ""), product.get("subtitle", "")) if x)
            if sub:
                patch["subtitle"] = sub[:42]
            if product.get("points"):
                patch["points"] = product["points"][:64]
            self.studio.update(patch)
        self.queue_refilter()
        interrupted = False
        with self._q_lock:
            cur = self._q_current
            if cur and not textdrive_mod.script_matches_product(
                    cur, (product or {}).get("id")) and policy == "interrupt":
                held = dict(cur)
                held["held_reason"] = textdrive_mod.mismatch_reason(
                    held, product, self.store.product_names())
                self._q_held.append(held)
                self._q_current = None
                self._q_save()
                interrupted = True
        if interrupted:
            self.drivers.stop()
        return {"product": product, "policy": policy, "interrupted": interrupted,
                "queue": self.queue_status(), "state": self.studio.snapshot()}

    # ------------------------------------------------------------ danmaku
    def receive_danmaku(self, user: str, text: str, source: str = "manual",
                        voice_body: dict | None = None) -> dict:
        user = (user or "观众").strip()[:16] or "观众"
        text = (text or "").strip()[:120]
        if not text:
            raise ValueError("弹幕内容不能为空")
        entry = {"user": user, "text": text, "source": source, "time": time.time()}
        self.danmaku_recent = (self.danmaku_recent + [entry])[-60:]
        self.renderer.push_danmaku(user, text)
        result = {"entry": entry, "matched": None, "action": None}
        if source == "self":
            return result
        rule = self.store.match_rule(text)
        if rule is None:
            return result
        settings = self.store.list_rules()["settings"]
        cooldown = float(settings.get("cooldown_sec", 8) or 0)
        last = self._rule_cooldown.get(rule["id"], 0.0)
        if cooldown > 0 and time.time() - last < cooldown:
            result["matched"] = rule
            result["action"] = "cooldown"
            return result
        self._rule_cooldown[rule["id"]] = time.time()
        vp = self.voice_params(voice_body or {})
        item = {"text": rule["reply"], "title": f"弹幕答疑 · {rule['keyword']}",
                "label": f"弹幕答疑 · {rule['keyword']}", "voice_params": vp,
                "product_id": rule.get("product_id"), "source": "danmaku"}
        policy = settings.get("reply_policy", "queue")
        if policy == "interrupt":
            self.queue_add([item], front=True)
            self.queue_skip()               # stop current sentence, reply next
            result["action"] = "interrupt"
        else:
            self.queue_add([item])
            result["action"] = "queued"
        result["matched"] = rule
        return result

    # ------------------------------------------------------------ live helpers
    @staticmethod
    def _tb_conn():
        cfg_path = os.path.join(os.environ.get("APPDATA", ""), "tblive", "cli-connection.json")
        if not os.path.exists(cfg_path):
            return None
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        return (f"http://{cfg.get('host', 'localhost')}:{cfg.get('port', 18991)}",
                cfg.get("token", ""))

    @staticmethod
    def _tb_call(base: str, token: str, tool: str, params: dict | None = None, timeout: float = 2.0):
        data = json.dumps({"tool": tool, "params": params or {}}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(base + "/api/invoke", data=data,
                                     headers={"Authorization": "Bearer " + token,
                                              "Content-Type": "application/json;charset=utf-8"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "ignore"))

    def bind_taobao_window(self) -> dict:
        """Bind the existing Taobao workbench window-capture source to our stage window (if possible)."""
        try:
            conn = self._tb_conn()
            if conn is None:
                return {"available": False, "bound": False, "reason": "未找到淘宝工作台连接配置"}
            base, token = conn
            srcs = (self._tb_call(base, token, "list_sources").get("data") or {}).get("sources") or []
            win_src = next((s for s in srcs if s.get("type") == "window"), None)
            if win_src is None:
                return {"available": True, "bound": False, "reason": "淘宝工作台场景里没有窗口采集源（请添加素材→窗口采集）"}
            name = win_src.get("name")
            props = (self._tb_call(base, token, "get_source_property", {"name": name}).get("data") or {}).get("properties") or []
            wprop = next((p for p in props if p.get("name") == "window"), None)
            if wprop is None:
                return {"available": True, "bound": False, "reason": "窗口采集源缺少 window 属性"}
            combo = wprop.get("combo_list") or []
            match = next((c for c in combo if "云镜数字人直播画面" in str(c.get("name", ""))), None)
            if match is None:
                return {"available": True, "bound": False, "reason": "淘宝窗口列表暂未出现「云镜数字人直播画面」"}
            val = match.get("value", "")
            if wprop.get("value") != val:
                self._tb_call(base, token, "set_source_settings", {"name": name, "window": val})
                time.sleep(0.3)
                props = (self._tb_call(base, token, "get_source_property", {"name": name}).get("data") or {}).get("properties") or []
                wprop = next((p for p in props if p.get("name") == "window"), {})
            bound = "云镜数字人直播画面" in str(wprop.get("value", ""))
            return {"available": True, "bound": bound, "source": name, "window": wprop.get("value", "")}
        except Exception as e:
            return {"available": False, "bound": False, "reason": str(e)[:80]}

    def _taobao_window_source(self) -> dict:
        """Read-only check whether Taobao workbench has a window source bound to our stage window."""
        try:
            cfg_path = os.path.join(os.environ.get("APPDATA", ""), "tblive", "cli-connection.json")
            if not os.path.exists(cfg_path):
                return {"available": False, "bound": False, "reason": "未找到淘宝工作台连接配置"}
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            base = f"http://{cfg.get('host', 'localhost')}:{cfg.get('port', 18991)}"
            token = cfg.get("token", "")

            def call(tool, params=None):
                data = json.dumps({"tool": tool, "params": params or {}}, ensure_ascii=False).encode("utf-8")
                req = urllib.request.Request(base + "/api/invoke", data=data,
                                             headers={"Authorization": "Bearer " + token,
                                                      "Content-Type": "application/json;charset=utf-8"})
                with urllib.request.urlopen(req, timeout=2.0) as r:
                    return json.loads(r.read().decode("utf-8", "ignore"))

            srcs = (call("list_sources").get("data") or {}).get("sources") or []
            for s in srcs:
                if s.get("type") == "window":
                    props = (call("get_source_property", {"name": s.get("name")}) or {}).get("data", {}).get("properties") or []
                    for p in props:
                        if p.get("name") == "window":
                            val = str(p.get("value") or "")
                            return {"available": True, "bound": "云镜数字人直播画面" in val,
                                    "source": s.get("name"), "window": val}
            return {"available": True, "bound": False, "reason": "淘宝工作台场景里没有窗口采集源"}
        except Exception as e:
            return {"available": False, "bound": False, "reason": str(e)[:80]}

    def live_checks(self) -> dict:
        W, H = self.studio.resolution()
        cam = self.camera
        drv = self.drivers.driver
        drv_st = {}
        if drv is not None:
            try:
                drv_st = drv.status()
            except Exception:
                drv_st = {}
        stage_alive = self.stage_window_pid() is not None
        tb = self._taobao_window_source()
        fps = round(float(self.renderer.fps_measured), 1)
        cam_ok = bool(cam.active and not cam.error)
        audio_ok = bool(drv is not None and drv_st.get("mode", self.drivers.mode) == "audio" or self.drivers.mode == "audio")
        playback = bool(drv is not None and getattr(drv, "kind", "") == "playback" and self.drivers.mode == "audio")
        checks = {
            "camera_active": cam_ok,
            "camera_device": CAMERA_NAME,
            "camera_resolution": [cam.width or W, cam.height or H],
            "camera_frames_sent": int(cam.frames_sent),
            "render_fps": fps,
            "stage_window_open": bool(stage_alive),
            "playback_active": playback,
            "voice": drv_st.get("label", ""),
            "word_sync": bool(drv_st.get("word_sync", False)),
            "viseme": bool(drv_st.get("viseme", False)),
            "audio_device_ok": bool(drv_st.get("audio_ok", False)),
            "taobao_window_capture": tb,
        }
        checks["ready"] = bool(cam_ok and fps >= 8.0 and (playback or stage_alive))
        checks["taobao_online_ready"] = bool(cam_ok and fps >= 8.0 and stage_alive and playback and tb.get("bound"))
        return checks

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        if pid <= 0:
            return False
        if os.name != "nt":
            try:
                os.kill(pid, 0)
                return True
            except Exception:
                return False
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x1000, False, int(pid))
            if not h:
                return False
            code = ctypes.c_ulong(0)
            k32.GetExitCodeProcess(h, ctypes.byref(code))
            k32.CloseHandle(h)
            return code.value == 259  # STILL_ACTIVE
        except Exception:
            return False

    def stage_window_pid(self) -> int | None:
        proc = self.stage_proc
        if proc is not None and proc.poll() is None:
            return proc.pid
        pid_file = os.path.join(assets.ROOT, "runtime", "stage_window.pid")
        try:
            if os.path.exists(pid_file):
                old_pid = int(open(pid_file, "r", encoding="utf-8").read().strip())
                if self._pid_alive(old_pid):
                    return old_pid
        except Exception:
            pass
        return None

    def ensure_stage_window(self) -> int | None:
        script = os.path.join(assets.ROOT, "stage_window.py")
        if not os.path.exists(script):
            return None
        existing = self.stage_window_pid()
        if existing is not None:
            return existing
        self.stage_proc = subprocess.Popen(
            [sys.executable, script], cwd=assets.ROOT,
            creationflags=(0x08000000 if os.name == "nt" else 0))
        return self.stage_proc.pid

    def start_watchdog(self):
        def loop():
            while True:
                time.sleep(3.0)
                try:
                    if self.camera.active:
                        frames = int(self.camera.frames_sent)
                        now = time.time()
                        if frames != self.last_cam_frames:
                            self.last_cam_frames = frames
                            self.last_cam_change = now
                        elif now - self.last_cam_change > 6.0 and now - self.last_cam_recover > 15.0:
                            # virtual camera stalled: try a clean restart
                            self.last_cam_recover = now
                            W, H = self.studio.resolution()
                            print("[watchdog] virtual camera stalled, restarting...")
                            try:
                                self.camera.stop()
                                time.sleep(0.4)
                                ok, msg = self.camera.start(W, H, 30.0)
                                print("[watchdog] restart:", ok, msg)
                                self.last_cam_change = time.time()
                            except Exception as e:
                                print("[watchdog] restart failed:", e)
                except Exception as e:
                    print("[watchdog]", e)
        threading.Thread(target=loop, name="live-watchdog", daemon=True).start()

    def cameras(self) -> list[str]:
        with self.cameras_lock:
            if self.cameras_cache is None:
                self.cameras_cache = drivers.list_cameras()
            return list(self.cameras_cache)

    def status(self) -> dict:
        W, H = self.studio.resolution()
        cam = camera_mod.camera_registration()
        try:
            drv_status = self.drivers.status()
        except Exception as e:
            drv_status = {"mode": "idle", "label": "待机", "error": str(e)}
        return {
            "app": APP_NAME,
            "version": APP_VERSION,
            "camera": {
                "active": self.camera.active,
                "device": CAMERA_NAME,
                "width": self.camera.width or W,
                "height": self.camera.height or H,
                "frames_sent": self.camera.frames_sent,
                "error": self.camera.error,
                "installed": cam["installed"] and cam["dll_exists"],
            },
            "render": {
                "fps": round(self.renderer.fps_measured, 1),
                "frame_count": self.renderer.frame_count,
                "render_ms": round(self.renderer.render_ms, 1),
                "resolution": [W, H],
                "error": self.renderer.last_error,
            },
            "driver": drv_status,
            "queue": self.queue_status(),
            "products": self.store.list_products(),
            "danmaku_recent": self.danmaku_recent[-20:],
            "lipsync": drivers.get_lipsync_settings(),
            "neural": self.neural_status(),
            "state": self.studio.snapshot(),
            "time": time.time(),
        }

    def config(self) -> dict:
        return {
            "app": {"name": APP_NAME, "version": APP_VERSION},
            "state": self.studio.snapshot(),
            "avatars": assets.list_avatars(),
            "bg_presets": assets.BG_PRESETS,
            "default_script": DEFAULT_SCRIPT,
            "default_ticker": DEFAULT_TICKER,
            "resolutions": list(RESOLUTIONS.keys()),
            "camera": {"name": CAMERA_NAME, "registration": camera_registration()},
            "audio_inputs": drivers.list_input_devices(),
            "scripts": self.store.list_scripts(),
            "products": self.store.list_products(),
            "queue": self.queue_status(),
            "script_categories": SCRIPT_CATEGORIES,
            "danmaku": self.store.list_rules(),
            "voices": self.store.list_voices(),
            "lipsync": self.store.get_lipsync(),
            "neural": self.neural_status(),
            "cameras": self.cameras(),
            "env": {"ffmpeg": bool(drivers.find_ffmpeg()), "sounddevice": drivers.sd is not None},
        }

    def shutdown(self):
        try:
            self.camera.stop()
        except Exception:
            pass
        try:
            self.drivers.stop()
        except Exception:
            pass
        try:
            self.renderer.stop()
        except Exception:
            pass
        try:
            if self.neural is not None:
                self.neural.shutdown()
        except Exception:
            pass


CTX: AppContext | None = None
WEB_DIR = os.path.join(ROOT_DIR, "web")
ASSET_DIR = os.path.join(ROOT_DIR, "assets")
MIME = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "application/javascript; charset=utf-8",
        ".json": "application/json; charset=utf-8", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".svg": "image/svg+xml", ".ico": "image/x-icon", ".webp": "image/webp"}


def _safe_join(base: str, rel: str) -> str | None:
    rel = urllib.parse.unquote(rel).lstrip("/\\")
    full = os.path.abspath(os.path.join(base, rel))
    if full == base or not full.startswith(base + os.sep):
        return None
    return full


class Handler(BaseHTTPRequestHandler):
    server_version = "YunjingStudio/1.0"
    # HTTP/1.1 长连接 + 关闭 Nagle：状态轮询复用本地连接，避免每 500ms 重新握手（实测 12–15ms → 1–2ms）。
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, fmt, *args):  # silence per-request logs
        return

    # ------------------------------------------------------------ responses
    def _send(self, code: int, ctype: str, body: bytes, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _json(self, obj, code: int = 200):
        self._send(code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _err(self, msg: str, code: int = 400):
        self._json({"ok": False, "error": msg}, code)

    def _file(self, path: str | None):
        if not path or not os.path.isfile(path):
            self._err("not found", 404)
            return
        ext = os.path.splitext(path)[1].lower()
        with open(path, "rb") as f:
            data = f.read()
        self._send(200, MIME.get(ext, "application/octet-stream"), data)

    def _body(self) -> bytes:
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = 0
        if n < 0 or n > MAX_UPLOAD:
            raise ValueError("文件过大（上限 200MB）")
        data = b""
        remaining = n
        while remaining > 0:
            chunk = self.rfile.read(min(remaining, 1024 * 1024))
            if not chunk:
                break
            data += chunk
            remaining -= len(chunk)
        return data

    def _json_body(self) -> dict:
        raw = self._body()
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def _stream(self, getter):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        last_seq = -1
        try:
            while True:
                data, seq = getter(last_seq)
                if seq != last_seq and data:
                    last_seq = seq
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                     str(len(data)).encode() + b"\r\n\r\n")
                    self.wfile.write(data)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError, ValueError):
            return

    # ------------------------------------------------------------ GET
    def do_GET(self):
        global CTX
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                self._file(os.path.join(WEB_DIR, "index.html"))
                return
            if path in ("/stage", "/stage.html"):
                self._file(os.path.join(WEB_DIR, "stage.html"))
                return
            if path.startswith("/static/"):
                self._file(_safe_join(WEB_DIR, path[len("/static/"):]))
                return
            if path.startswith("/assets/"):
                self._file(_safe_join(ASSET_DIR, path[len("/assets/"):]))
                return
            if path == "/favicon.ico":
                self._file(os.path.join(WEB_DIR, "favicon.svg"))
                return
            if path == "/api/ping":
                self._json({"ok": True, "app": APP_NAME, "version": APP_VERSION, "pid": os.getpid()})
                return
            if path == "/api/config":
                self._json({"ok": True, **CTX.config()})
                return
            if path == "/api/status":
                self._json({"ok": True, **CTX.status()})
                return
            if path == "/api/scripts":
                self._json({"ok": True, "scripts": CTX.store.list_scripts(),
                            "categories": SCRIPT_CATEGORIES})
                return
            if path == "/api/rules":
                self._json({"ok": True, **CTX.store.list_rules()})
                return
            if path == "/api/voices":
                self._json({"ok": True, **CTX.store.list_voices()})
                return
            if path == "/api/neural/status":
                self._json({"ok": True, "neural": CTX.neural_status()})
                return
            if path == "/api/lipsync":
                self._json({"ok": True, **CTX.store.get_lipsync()})
                return
            if path == "/api/products":
                self._json({"ok": True, **CTX.store.list_products(),
                            "queue": CTX.queue_status()})
                return
            if path == "/api/queue":
                self._json({"ok": True, "queue": CTX.queue_status()})
                return
            if path == "/api/audio/devices":
                self._json({"ok": True, "inputs": drivers.list_input_devices()})
                return
            if path == "/api/video/cameras":
                CTX.cameras_cache = drivers.list_cameras()
                self._json({"ok": True, "cameras": CTX.cameras_cache})
                return
            if path == "/api/frame.jpg":
                data = CTX.renderer.preview_jpeg
                if not data:
                    self._err("画面尚未就绪", 503)
                    return
                self._send(200, "image/jpeg", data)
                return
            if path == "/api/frame.png":
                # Current frame as PNG. In transparent-background mode this is a true RGBA PNG
                # (alpha=0 outside the character) for compositing in tools that support alpha.
                with CTX.renderer.frame_lock:
                    af = None if CTX.renderer.alpha_frame is None else CTX.renderer.alpha_frame.copy()
                    fr = None if CTX.renderer.frame is None else CTX.renderer.frame.copy()
                src = af if af is not None else fr
                if src is None:
                    self._err("画面尚未就绪", 503)
                    return
                ok, buf = cv2.imencode(".png", src)
                if not ok:
                    self._err("PNG 编码失败", 500)
                    return
                self._send(200, "image/png", buf.tobytes())
                return
            if path == "/api/stream.mjpg":
                r = CTX.renderer
                qs = urllib.parse.parse_qs(parsed.query)
                mode = (qs.get("mode", ["live"])[0] or "live").lower()
                live = mode != "preview"
                self._stream(lambda last: r.wait_preview(last, 1.0, live=live))
                return
            if path == "/api/driver/stream.mjpg":
                v = CTX.drivers.video
                if v is None:
                    self._err("视频驱动未开启", 404)
                    return
                self._stream(lambda last: v.wait_preview(last, 1.0))
                return
            self._err("not found", 404)
        except Exception as e:
            import traceback
            traceback.print_exc()
            try:
                self._err(f"服务器错误：{e}", 500)
            except Exception:
                pass

    # ------------------------------------------------------------ POST
    def do_POST(self):
        global CTX
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            name = os.path.basename((qs.get("name", ["upload"])[0] or "upload"))[:80]

            if path == "/api/state":
                before_res = CTX.studio.resolution()
                st = CTX.studio.update(self._json_body())
                after_res = RESOLUTIONS[st["resolution"]]
                cam_err = ""
                if after_res != before_res and CTX.camera.active:
                    ok, msg = CTX.camera.start(after_res[0], after_res[1], 30.0)
                    if not ok:
                        cam_err = msg
                bound = CTX.store.voice_for_avatar(st.get("avatar_id", ""))
                CTX.ensure_neural_avatar()
                self._json({"ok": True, "state": st, "camera_error": cam_err, "bound_voice": bound})
                return

            if path == "/api/stage/window":
                # 打开「云镜数字人直播画面」纯净窗口，供淘宝直播工作台「窗口采集」选择
                proc = CTX.stage_proc
                if proc is None or proc.poll() is not None:
                    script = os.path.join(assets.ROOT, "stage_window.py")
                    if not os.path.exists(script):
                        self._err("缺少 stage_window.py", 500)
                        return
                    CTX.stage_proc = subprocess.Popen(
                        [sys.executable, script], cwd=assets.ROOT,
                        creationflags=(0x08000000 if os.name == "nt" else 0))
                    proc = CTX.stage_proc
                self._json({"ok": True, "pid": proc.pid, "title": "云镜数字人直播画面",
                            "stage_url": "http://127.0.0.1:8765/stage.html"})
                return

            if path == "/api/camera/start":
                W, H = CTX.studio.resolution()
                ok, msg = CTX.camera.start(W, H, 30.0)
                if not ok:
                    self._err(msg, 400)
                else:
                    self._json({"ok": True, "status": CTX.status()})
                return
            if path == "/api/camera/stop":
                CTX.camera.stop()
                self._json({"ok": True, "status": CTX.status()})
                return

            if path == "/api/audio/tts":
                body = self._json_body()
                text = str(body.get("text", "")).strip()
                vp = CTX.voice_params(body)
                loop = bool(body.get("loop", False))
                # manual broadcast goes through the same queue (replace = 插播)
                CTX.queue_play([{"text": text, "title": "脚本试播",
                                 "label": f"脚本试播 · {vp['label']}",
                                 "product_id": body.get("product_id") or None,
                                 "voice_params": vp}], loop=loop, replace=True)
                self._json({"ok": True, "status": CTX.status(), "queue": CTX.queue_status(),
                            "drive_mode": "text"})
                return

            if path == "/api/live/start":
                body = self._json_body()
                text = str(body.get("text", "")).strip()
                if len(text) < 2:
                    self._err("请先在「试播文案」里填写要循环口播的内容", 400)
                    return
                vp = CTX.voice_params(body)
                CTX.queue_play([{"text": text, "title": "直播循环口播",
                                 "label": f"直播循环口播 · {vp['label']}",
                                 "product_id": body.get("product_id") or None,
                                 "voice_params": vp}], loop=True, replace=True)
                cam_msg = ""
                if not CTX.camera.active:
                    W, H = CTX.studio.resolution()
                    ok, msg = CTX.camera.start(W, H, 30.0)
                    if not ok:
                        cam_msg = msg
                CTX.ensure_stage_window()
                time.sleep(1.0)
                bind = CTX.bind_taobao_window()
                self._json({"ok": True, "status": CTX.status(), "camera_error": cam_msg,
                            "taobao_bind": bind, "checks": CTX.live_checks()})
                return

            if path == "/api/live/check":
                self._json({"ok": True, "checks": CTX.live_checks(), "status": CTX.status()})
                return

            if path == "/api/audio/mic/start":
                body = self._json_body()
                dev = body.get("device")
                try:
                    dev = int(dev) if dev is not None and dev != "" else None
                except Exception:
                    dev = None
                if dev is None:
                    inputs = drivers.list_input_devices()
                    if inputs:
                        dev = inputs[0]["index"]
                sens = float(body.get("sensitivity", 1.0) or 1.0)
                CTX.drivers.stop()
                CTX.drivers.start_mic(dev, sens)
                time.sleep(0.15)
                if CTX.drivers.driver is not None and CTX.drivers.driver.error:
                    err = CTX.drivers.driver.error
                    CTX.drivers.stop()
                    self._err(err, 400)
                    return
                self._json({"ok": True, "status": CTX.status()})
                return

            if path == "/api/audio/file":
                data = self._body()
                if not data:
                    raise ValueError("未收到音频文件")
                ext = os.path.splitext(name)[1].lower() or ".bin"
                if ext not in (".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac", ".wma"):
                    raise ValueError("仅支持常见音频格式（WAV / MP3 / M4A 等）")
                stamp = time.strftime("%H%M%S")
                src = os.path.join(drivers.UPLOAD_DIR, f"audio_{stamp}{ext}")
                dst = os.path.join(drivers.TTS_DIR, f"upload_{stamp}.wav")
                with open(src, "wb") as f:
                    f.write(data)
                CTX.drivers.stop()
                try:
                    wav = drivers.convert_to_wav(src, dst)
                    CTX.start_playback_neural(wav, loop=False, label=f"音频讲解 · {name[:18]}")
                except Exception as e:
                    CTX.drivers.last_error = str(e)
                    self._err(str(e), 400)
                    return
                self._json({"ok": True, "status": CTX.status()})
                return

            if path in ("/api/audio/stop", "/api/video/stop", "/api/idle"):
                CTX.queue_stop()
                CTX.drivers.stop()
                self._json({"ok": True, "status": CTX.status()})
                return

            if path == "/api/video/upload":
                data = self._body()
                if not data:
                    raise ValueError("未收到视频文件")
                ext = os.path.splitext(name)[1].lower() or ".mp4"
                if ext not in (".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v"):
                    raise ValueError("支持 MP4 / MOV / WebM / AVI 视频")
                stamp = time.strftime("%H%M%S")
                dst = os.path.join(drivers.UPLOAD_DIR, f"video_{stamp}{ext}")
                with open(dst, "wb") as f:
                    f.write(data)
                import cv2
                cap = cv2.VideoCapture(dst)
                ok_read, _ = cap.read()
                cap.release()
                if not ok_read:
                    self._err("视频无法解码，请更换为 H.264 编码的 MP4 或 MOV 文件", 400)
                    return
                CTX.drivers.stop()
                CTX.drivers.start_video_file(dst, name[:28], loop=True)
                self._json({"ok": True, "status": CTX.status()})
                return

            if path == "/api/video/start":
                body = self._json_body()
                source = body.get("source", "camera")
                if source != "camera":
                    self._err("请先上传视频文件", 400)
                    return
                cam_name = str(body.get("name", "")).strip()
                if not cam_name:
                    self._err("请选择一个摄像头", 400)
                    return
                CTX.drivers.stop()
                CTX.drivers.start_video_camera(cam_name)
                self._json({"ok": True, "status": CTX.status()})
                return

            if path == "/api/avatar/upload":
                data = self._body()
                if not data:
                    raise ValueError("未收到图片")
                meta = assets.prepare_custom_avatar(data, name)
                st = CTX.studio.update({"avatar_id": "custom"})
                self._json({"ok": True, "avatar": meta, "avatars": assets.list_avatars(), "state": st})
                return

            if path == "/api/background/upload":
                data = self._body()
                if not data:
                    raise ValueError("未收到图片")
                assets.save_custom_background(data)
                st = CTX.studio.update({"bg_image": "custom"})
                self._json({"ok": True, "state": st})
                return

            if path == "/api/background/reset":
                st = CTX.studio.update({"bg_image": None, "bg_transparent": False})
                self._json({"ok": True, "state": st})
                return

            # ------------------------------------------------ v1.4.0 script library & queue
            if path == "/api/scripts/upsert":
                item = CTX.store.upsert_script(self._json_body())
                self._json({"ok": True, "script": item, "scripts": CTX.store.list_scripts()})
                return
            if path == "/api/scripts/delete":
                body = self._json_body()
                ok = CTX.store.delete_script(str(body.get("id", "")))
                self._json({"ok": ok, "scripts": CTX.store.list_scripts()})
                return
            if path in ("/api/queue/play", "/api/queue/add"):
                body = self._json_body()
                vp = CTX.voice_params(body)
                raw_items = body.get("items") or ([body["item"]] if body.get("item") else [])
                items = []
                for it in raw_items:
                    if isinstance(it, str):
                        it = {"text": it}
                    text = str(it.get("text", "")).strip()
                    if not text:
                        continue
                    items.append({"text": text[:1000],
                                  "title": str(it.get("title", ""))[:40],
                                  "label": str(it.get("label") or it.get("title") or "话术播报")[:40],
                                  "script_id": it.get("script_id") or it.get("id"),
                                  "product_id": it.get("product_id") or None,
                                  "voice_params": vp})
                if path == "/api/queue/play":
                    CTX.queue_play(items, loop=bool(body.get("loop", False)), replace=True)
                else:
                    if not items and "loop" not in body:
                        raise ValueError("没有可加入队列的话术")
                    if items:
                        CTX.queue_add(items, front=bool(body.get("front", False)))
                    if "loop" in body:
                        with CTX._q_lock:
                            CTX._q_loop = bool(body.get("loop"))
                            if CTX._q_loop and not CTX._q_playlist:
                                CTX._q_playlist = list(items)
                self._json({"ok": True, "queue": CTX.queue_status(), "status": CTX.status()})
                return
            if path == "/api/queue/stop":
                CTX.queue_stop()
                CTX.drivers.stop()
                self._json({"ok": True, "queue": CTX.queue_status(), "status": CTX.status()})
                return
            if path == "/api/queue/skip":
                CTX.queue_skip()
                self._json({"ok": True, "queue": CTX.queue_status(), "status": CTX.status()})
                return
            if path == "/api/queue/pause":
                body = self._json_body()
                CTX.queue_pause(bool(body.get("paused", True)))
                self._json({"ok": True, "queue": CTX.queue_status(), "status": CTX.status()})
                return
            if path == "/api/queue/clear":
                CTX.queue_clear()
                self._json({"ok": True, "queue": CTX.queue_status(), "status": CTX.status()})
                return
            if path == "/api/queue/remove":
                body = self._json_body()
                ok = CTX.queue_remove(str(body.get("id", "")))
                self._json({"ok": ok, "queue": CTX.queue_status(), "status": CTX.status()})
                return
            if path == "/api/queue/reorder":
                body = self._json_body()
                ok = CTX.queue_reorder(str(body.get("id", "")),
                                       body.get("to_index"),
                                       int(body.get("direction", 0) or 0))
                self._json({"ok": ok, "queue": CTX.queue_status(), "status": CTX.status()})
                return
            # ------------------------------------------------ v1.5.0 products
            if path == "/api/products/upsert":
                item = CTX.store.upsert_product(self._json_body())
                CTX.queue_refilter()
                self._json({"ok": True, "product": item, **CTX.store.list_products(),
                            "queue": CTX.queue_status()})
                return
            if path == "/api/products/delete":
                body = self._json_body()
                ok = CTX.store.delete_product(str(body.get("id", "")))
                CTX.queue_refilter()
                self._json({"ok": ok, **CTX.store.list_products(),
                            "queue": CTX.queue_status()})
                return
            if path == "/api/products/onair":
                body = self._json_body()
                result = CTX.set_on_air_product(body.get("id") or None,
                                                body.get("policy"))
                self._json({"ok": True, **result, **CTX.store.list_products(),
                            "status": CTX.status()})
                return
            if path == "/api/products/settings":
                settings = CTX.store.set_product_settings(self._json_body())
                self._json({"ok": True, "settings": settings,
                            **CTX.store.list_products()})
                return

            # ------------------------------------------------ v1.4.0 danmaku
            if path == "/api/danmaku":
                body = self._json_body()
                result = CTX.receive_danmaku(str(body.get("user", "观众")),
                                             str(body.get("text", "")),
                                             str(body.get("source", "manual")),
                                             voice_body=body)
                self._json({"ok": True, **result, "queue": CTX.queue_status()})
                return
            if path == "/api/rules/upsert":
                item = CTX.store.upsert_rule(self._json_body())
                self._json({"ok": True, "rule": item, **CTX.store.list_rules()})
                return
            if path == "/api/rules/delete":
                body = self._json_body()
                ok = CTX.store.delete_rule(str(body.get("id", "")))
                self._json({"ok": ok, **CTX.store.list_rules()})
                return
            if path == "/api/rules/settings":
                settings = CTX.store.set_rule_settings(self._json_body())
                self._json({"ok": True, "settings": settings, **CTX.store.list_rules()})
                return

            # ------------------------------------------------ v1.4.0 voice management
            if path == "/api/voices/upsert":
                item = CTX.store.upsert_voice(self._json_body())
                self._json({"ok": True, "voice": item, **CTX.store.list_voices()})
                return
            if path == "/api/voices/delete":
                body = self._json_body()
                ok = CTX.store.delete_voice(str(body.get("id", "")))
                self._json({"ok": ok, **CTX.store.list_voices()})
                return
            if path == "/api/voices/default":
                body = self._json_body()
                item = CTX.store.set_default_voice(str(body.get("id", "")))
                self._json({"ok": True, "voice": item, **CTX.store.list_voices()})
                return
            if path == "/api/voices/preview":
                body = self._json_body()
                vp = CTX.voice_params(body)
                text = str(body.get("text", "")).strip() or \
                    "你好，我是你的数字人主播，欢迎来到直播间，今天给大家带来工厂直供的好物。"
                CTX.queue_stop()
                try:
                    CTX.speak_now(text, vp, f"音色试听 · {vp['label']}")
                except Exception as e:
                    CTX.drivers.last_error = str(e)
                    self._err(str(e), 400)
                    return
                self._json({"ok": True, "status": CTX.status()})
                return

            # ------------------------------------------------ v1.4.0 lip-sync management
            if path == "/api/lipsync":
                body = self._json_body()
                settings = CTX.store.set_lipsync(body.get("settings", body))
                drivers.set_lipsync_settings(settings)
                self._json({"ok": True, "settings": settings,
                            "calibration": CTX.store.get_lipsync()["calibration"]})
                return
            if path == "/api/lipsync/test":
                body = self._json_body()
                vp = CTX.voice_params(body)
                CTX.queue_stop()
                try:
                    CTX.speak_now(drivers.BILABIAL_TEST_TEXT, vp, "双唇音口型测试")
                except Exception as e:
                    CTX.drivers.last_error = str(e)
                    self._err(str(e), 400)
                    return
                self._json({"ok": True, "status": CTX.status(),
                            "settings": drivers.get_lipsync_settings()})
                return
            if path == "/api/lipsync/calibrate":
                body = self._json_body()
                vp = CTX.voice_params(body)
                CTX.queue_stop()
                CTX.drivers.stop()
                try:
                    result = drivers.calibrate_lipsync(vp["voice"], vp["rate"], vp["pitch"])
                except Exception as e:
                    self._err(f"自动校准失败：{e}", 400)
                    return
                applied = None
                if result.get("ok") and result.get("recommended_offset_ms") is not None \
                        and body.get("apply", True):
                    applied = CTX.store.set_lipsync(
                        {"offset_ms": result["recommended_offset_ms"]})
                    drivers.set_lipsync_settings(applied)
                    record = {k: result.get(k) for k in
                              ("lag_ms", "confidence", "device_latency_ms",
                               "recommended_offset_ms", "explanation")}
                    record["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    CTX.store.set_calibration(record)
                if result.get("ok") and body.get("play", True):
                    try:
                        CTX.speak_now(drivers.CALIBRATION_TEXT, vp, "校准复听 · 双唇音测试")
                    except Exception as e:
                        print("[calibrate] replay failed:", e)
                result.pop("wav", None)
                self._json({"ok": True, "calibration": result, "settings": applied or
                            drivers.get_lipsync_settings(), "status": CTX.status()})
                return

            # ------------------------------------------------ v1.7.0 neural lip engine
            if path == "/api/neural/settings":
                body = self._json_body()
                settings = CTX.store.set_neural_settings(body.get("settings", body))
                if CTX.neural is not None:
                    try:
                        CTX.neural.update_settings(settings)
                    except Exception:
                        pass
                if settings.get("mode") != "sprite":
                    CTX.ensure_neural_avatar()
                self._json({"ok": True, "neural": CTX.neural_status()})
                return
            if path in ("/api/neural/install", "/api/neural/download",
                        "/api/neural/cancel", "/api/neural/test",
                        "/api/neural/prepare"):
                body = self._json_body()
                if CTX.neural is None:
                    self._err("神经引擎模块不可用，继续使用精灵口型", 400)
                    return
                try:
                    if path == "/api/neural/install":
                        CTX.neural.start_install()
                    elif path == "/api/neural/download":
                        mirror = body.get("mirror") or CTX.store.get_neural_settings()["mirror"]
                        CTX.store.set_neural_settings({"mirror": mirror})
                        CTX.neural.start_download(mirror)
                    elif path == "/api/neural/cancel":
                        CTX.neural.cancel()
                    elif path == "/api/neural/prepare":
                        CTX.ensure_neural_avatar()
                    elif path == "/api/neural/test":
                        vp = CTX.voice_params(body)
                        wav = drivers.synth_tts(drivers.BILABIAL_TEST_TEXT,
                                                vp["voice"], vp["rate"], vp["pitch"])
                        prep_cb = lambda progress_cb=None, cancel=None: CTX._prepare_avatar_sync(
                            progress_cb=progress_cb, cancel=cancel)
                        result = CTX.neural.run_test(wav, prepare_fn=prep_cb)
                        if result is False:
                            st = CTX.neural.jobs.status()
                            kind = st.get("kind") or "任务"
                            self._err(f"已有任务在运行（{kind}），请等待完成后再试播验证", 409)
                            return
                        if isinstance(result, dict):
                            CTX.store.set_neural_test(result)
                except Exception as e:
                    self._err(f"神经引擎操作失败：{e}", 400)
                    return
                self._json({"ok": True, "neural": CTX.neural_status()})
                return

            if path == "/api/shutdown":
                self._json({"ok": True})
                threading.Thread(target=self._do_shutdown, daemon=True).start()
                return

            if path == "/api/restart":
                self._json({"ok": True})
                threading.Thread(target=self._do_restart, daemon=True).start()
                return

            self._err("not found", 404)
        except ValueError as e:
            self._err(str(e), 400)
        except Exception as e:
            import traceback
            traceback.print_exc()
            try:
                self._err(f"服务器错误：{e}", 500)
            except Exception:
                pass

    def _do_restart(self):
        """静默重启：先拉起独立看护进程，等端口释放后用原参数重新启动 app.py。"""
        port = DEFAULT_PORT
        try:
            port = int(CTX.server.server_address[1])
        except Exception:
            pass
        py = sys.executable
        script = os.path.abspath(__file__)
        helper = f"""
import socket, subprocess, sys, time
port = {port}
for _ in range(100):
    s = socket.socket(); s.settimeout(0.2)
    r = s.connect_ex(('127.0.0.1', port)); s.close()
    if r != 0:
        break
    time.sleep(0.15)
subprocess.Popen(
    [{py!r}, {script!r}, '--port', str(port), '--no-browser'],
    cwd={ROOT_DIR!r}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    creationflags=(0x08000000 if sys.platform == 'win32' else 0))
"""
        try:
            subprocess.Popen(
                [sys.executable, "-c", helper],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=(0x08000000 if os.name == "nt" else 0),
                close_fds=True)
        except Exception as e:
            print("[restart] helper launch failed:", e)
        self._do_shutdown()

    def _do_shutdown(self):
        time.sleep(0.35)
        try:
            CTX.shutdown()
        except Exception:
            pass
        try:
            if CTX.server is not None:
                CTX.server.shutdown()
        except Exception:
            pass


# --------------------------------------------------------------------------- launcher helpers
def port_open(port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.25)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
    except Exception:
        return False
    finally:
        s.close()


def find_edge() -> str | None:
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"):
        if os.path.exists(p):
            return p
    return None


def open_app_window(port: int):
    url = f"http://127.0.0.1:{port}/"
    edge = find_edge()
    if edge:
        try:
            profile = os.path.join(RUNTIME, "edge_profile")
            os.makedirs(profile, exist_ok=True)
            subprocess.Popen([edge, f"--app={url}", "--window-size=1500,960", f"--user-data-dir={profile}",
                              "--no-first-run", "--no-default-browser-check", "--disable-features=Translate"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=(0x08000000 if os.name == "nt" else 0))
            return
        except Exception as e:
            print("[launch] edge app mode failed:", e)
    webbrowser.open(url)


def minimize_console():
    if os.name != "nt":
        return
    try:
        import ctypes
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE
    except Exception:
        pass


def main():
    global CTX
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--reset-state", action="store_true")
    args = ap.parse_args()

    if args.reset_state:
        try:
            os.remove(os.path.join(RUNTIME, "state.json"))
        except Exception:
            pass

    # Single instance: if a studio is already listening, just focus/open the window.
    port = args.port
    for p in range(port, port + 20):
        if port_open(p):
            try:
                import urllib.request
                with urllib.request.urlopen(f"http://127.0.0.1:{p}/api/ping", timeout=1.0) as r:
                    info = json.loads(r.read().decode("utf-8"))
                if info.get("app") == APP_NAME:
                    print(f"[launch] already running on {p}, opening window")
                    if not args.no_browser:
                        open_app_window(p)
                    return
            except Exception:
                pass
            continue
        port = p
        break

    CTX = AppContext()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.allow_reuse_address = True
    CTX.server = server
    CTX.renderer.start()
    CTX.start_watchdog()
    # pre-warm the camera cache in the background
    threading.Thread(target=CTX.cameras, daemon=True).start()

    print(f"[{APP_NAME}] v{APP_VERSION} listening on http://127.0.0.1:{port}/")
    cam = camera_registration()
    print(f"[camera] registered={cam['installed']} dll={cam['dll_path']}")
    if not args.no_browser:
        threading.Timer(0.6, lambda: open_app_window(port)).start()
        threading.Timer(1.6, minimize_console).start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        print("[app] shutting down")
        CTX.shutdown()
        try:
            server.server_close()
        except Exception:
            pass


if __name__ == "__main__":
    main()