# -*- coding: utf-8 -*-
"""纯净直播画面窗口：供淘宝直播工作台的「窗口采集」选择。

读取云镜本地 MJPEG 画面（http://127.0.0.1:8765/api/stream.mjpg）并显示在一个
1200x675 的无控件窗口里，窗口标题固定为「云镜数字人直播画面」。
按 Esc 关闭；双击画面切换全屏/窗口。
"""
from __future__ import annotations

import io
import os
import sys
import time
import tkinter as tk
import urllib.request

from PIL import Image, ImageTk

STREAM_URL = os.environ.get("YUNJING_STREAM", "http://127.0.0.1:8765/api/stream.mjpg")
WIN_TITLE = "云镜数字人直播画面"
WIN_W, WIN_H = 1200, 675
PID_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime", "stage_window.pid")


class StageWindow:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title(WIN_TITLE)
        self.root.geometry(f"{WIN_W}x{WIN_H}+40+40")
        self.root.configure(bg="#000000")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Escape>", lambda e: self.close())
        self.root.bind("<Double-Button-1>", self.toggle_fullscreen)
        self.label = tk.Label(self.root, bg="#000000", bd=0, highlightthickness=0)
        self.label.pack(fill="both", expand=True)
        self.photo = None
        self._closing = False
        self._fullscreen = False
        self._last_seq = -1
        self._resp = None
        try:
            os.makedirs(os.path.dirname(PID_FILE), exist_ok=True)
            with open(PID_FILE, "w", encoding="utf-8") as f:
                f.write(str(os.getpid()))
        except Exception:
            pass
        self._connect()

    # ---------------------------------------------------------------- stream
    def _connect(self):
        try:
            if self._resp is not None:
                try:
                    self._resp.close()
                except Exception:
                    pass
            self._resp = urllib.request.urlopen(STREAM_URL, timeout=8)
        except Exception as e:
            self._resp = None
            print("[stage] connect failed:", e)

    def _read_frame(self) -> bytes | None:
        """Read one JPEG frame from a multipart/x-mixed-replace stream."""
        if self._resp is None:
            return None
        try:
            f = self._resp
            # headers of a part
            line = f.readline()
            if not line:
                return None
            # skip blank lines / preamble until boundary
            tries = 0
            while line and not line.startswith(b"--"):
                line = f.readline()
                tries += 1
                if tries > 6:
                    return None
            length = -1
            while True:
                h = f.readline()
                if not h or h in (b"\r\n", b"\n"):
                    break
                low = h.lower()
                if low.startswith(b"content-length:"):
                    try:
                        length = int(low.split(b":", 1)[1].strip())
                    except Exception:
                        length = -1
            if length > 0:
                data = f.read(length)
                # consume trailing CRLF
                f.readline()
                if data and len(data) == length and data[:2] == b"\xff\xd8":
                    return data
                return None
            # fallback: read a full JPEG by markers
            buf = bytearray()
            while True:
                chunk = f.read(4096)
                if not chunk:
                    break
                buf.extend(chunk)
                s = buf.find(b"\xff\xd8")
                e = buf.find(b"\xff\xd9", s + 2)
                if s >= 0 and e > s:
                    return bytes(buf[s:e + 2])
            return None
        except Exception:
            return None

    # ---------------------------------------------------------------- loop
    def tick(self):
        if self._closing:
            return
        started = time.perf_counter()
        data = self._read_frame()
        if data is None:
            self._connect()
            self.root.after(500, self.tick)
            return
        try:
            img = Image.open(io.BytesIO(data)).convert("RGB")
            # fit window while keeping aspect ratio
            w = max(320, self.label.winfo_width() or WIN_W)
            h = max(180, self.label.winfo_height() or WIN_H)
            s = min(w / img.width, h / img.height)
            nw, nh = max(1, int(img.width * s)), max(1, int(img.height * s))
            if (nw, nh) != img.size:
                img = img.resize((nw, nh), Image.BILINEAR)
            self.photo = ImageTk.PhotoImage(img)
            self.label.configure(image=self.photo)
        except Exception as e:
            print("[stage] frame decode failed:", e)
        # cap ~24 fps redraw to keep CPU light
        spent = (time.perf_counter() - started) * 1000.0
        self.root.after(max(8, int(38 - spent)), self.tick)

    def toggle_fullscreen(self, _evt=None):
        self._fullscreen = not self._fullscreen
        self.root.attributes("-fullscreen", self._fullscreen)

    def close(self):
        self._closing = True
        try:
            if self._resp is not None:
                self._resp.close()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass
        try:
            if os.path.exists(PID_FILE) and open(PID_FILE, "r", encoding="utf-8").read().strip() == str(os.getpid()):
                os.remove(PID_FILE)
        except Exception:
            pass

    def run(self):
        self.root.after(30, self.tick)
        self.root.mainloop()


if __name__ == "__main__":
    try:
        StageWindow().run()
    except Exception as e:
        print("[stage] fatal:", e)
        sys.exit(1)