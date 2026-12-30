# -*- coding: utf-8 -*-
"""Virtual camera device: per-user DirectShow registration + pyvirtualcam output."""
from __future__ import annotations

import os
import threading
import winreg

CAMERA_NAME = "云镜数字人摄像头"
CAMERA_CLSID = "{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"
CATEGORY_CLSID = "{860BB310-5D01-11d0-BD3B-00A0C911CE86}"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENDOR_DLL = os.path.join(ROOT, "vendor", "obs-virtualcam", "obs-virtualcam-module64.dll")
VENDOR_DLL32 = os.path.join(ROOT, "vendor", "obs-virtualcam", "obs-virtualcam-module32.dll")

# Serialized REGFILTER2 blob describing a single NV12 video output pin.
# Matches the OBS virtual camera filter that is shipped in vendor/obs-virtualcam.
FILTER_DATA_HEX = (
    "02 00 00 00 00 00 20 00 01 00 00 00 00 00 00 00 "
    "30 70 69 33 08 00 00 00 00 00 00 00 01 00 00 00 "
    "00 00 00 00 00 00 00 00 30 74 79 33 00 00 00 00 "
    "38 00 00 00 48 00 00 00 76 69 64 73 00 00 10 00 "
    "80 00 00 AA 00 38 9B 71 4E 56 31 32 00 00 10 00 "
    "80 00 00 AA 00 38 9B 71"
)
FILTER_DATA = bytes(int(x, 16) for x in FILTER_DATA_HEX.split())


def _reg_query(path: str, name: str):
    try:
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, path) as k:
            val, _ = winreg.QueryValueEx(k, name)
            return val
    except OSError:
        return None


_REG_CACHE = {"t": 0.0, "val": None}
_REG_LOCK = threading.Lock()


def camera_registration(force: bool = False) -> dict:
    """Return registration info for the virtual camera filter.

    /api/status 每 500ms 调一次；注册表读取改为 3 秒 TTL 缓存，
    安装/卸载驱动可传 force=True 或等待 TTL 自然过期。
    """
    import time
    now = time.monotonic()
    with _REG_LOCK:
        if not force and _REG_CACHE["val"] is not None and now - _REG_CACHE["t"] < 3.0:
            return dict(_REG_CACHE["val"])
        inproc = _reg_query(f"CLSID\\{CAMERA_CLSID}\\InprocServer32", "") or ""
        friendly = _reg_query(f"CLSID\\{CATEGORY_CLSID}\\Instance\\{CAMERA_CLSID}", "FriendlyName")
        val = {
            "installed": bool(inproc) and bool(friendly),
            "friendly_name": friendly or CAMERA_NAME,
            "dll_path": inproc,
            "dll_exists": bool(inproc) and os.path.exists(inproc),
            "vendor_dll_exists": os.path.exists(VENDOR_DLL),
        }
        _REG_CACHE.update(t=now, val=val)
        return dict(val)


class CameraOutput:
    def __init__(self):
        self._lock = threading.RLock()
        self._cam = None
        self.width = 0
        self.height = 0
        self.fps = 30.0
        self.error = ""
        self.frames_sent = 0
        self._dropped = 0

    @property
    def active(self) -> bool:
        with self._lock:
            return self._cam is not None

    def start(self, width: int, height: int, fps: float = 30.0) -> tuple[bool, str]:
        with self._lock:
            self.stop()
            self.error = ""
            try:
                import pyvirtualcam
            except Exception as e:
                self.error = f"缺少 pyvirtualcam 运行库：{e}"
                return False, self.error
            reg = camera_registration()
            if not reg["installed"] or not reg["dll_exists"]:
                self.error = "尚未安装虚拟摄像头驱动，请先运行「安装虚拟摄像头.bat」"
                return False, self.error
            try:
                cam = pyvirtualcam.Camera(width=width, height=height, fps=fps,
                                          fmt=pyvirtualcam.PixelFormat.BGR,
                                          backend="obs", print_fps=False)
            except Exception as e:
                self.error = f"虚拟摄像头启动失败：{e}"
                return False, self.error
            self._cam = cam
            self.width, self.height, self.fps = width, height, fps
            self.frames_sent = 0
            return True, "ok"

    def send(self, frame):
        with self._lock:
            cam = self._cam
            cw, ch = self.width, self.height
        if cam is None or frame is None:
            return
        try:
            # A frame rendered just before a resolution switch may still have the old size;
            # adapt it instead of letting pyvirtualcam reject the frame and close the camera.
            if frame.shape[1] != cw or frame.shape[0] != ch:
                import cv2
                frame = cv2.resize(frame, (cw, ch), interpolation=cv2.INTER_LINEAR)
            cam.send(frame)
            self.frames_sent += 1
        except Exception as e:
            self.error = f"虚拟摄像头推流中断：{e}"
            with self._lock:
                try:
                    if self._cam is not None:
                        self._cam.close()
                except Exception:
                    pass
                self._cam = None

    def stop(self):
        with self._lock:
            cam, self._cam = self._cam, None
        if cam is not None:
            try:
                cam.close()
            except Exception:
                pass