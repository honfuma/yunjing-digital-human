# -*- coding: utf-8 -*-
"""Offline QA render: produce key frames straight from the renderer (no server needed)."""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cv2
from core import assets
from core.renderer import Renderer

QA = os.path.join(assets.RUNTIME, "qa")
os.makedirs(QA, exist_ok=True)


class DummyStudio:
    def __init__(self, st):
        self.state = st

    def snapshot(self):
        return dict(self.state)

    def resolution(self):
        w, h = self.state["resolution"].split("x")
        return int(w), int(h)

    def current_meta(self):
        return assets.get_avatar_meta(self.state["avatar_id"])


class DummyDrivers:
    def __init__(self, anim=None):
        self.anim = anim or {}

    def get_anim(self, now):
        base = {"mouth": 0.0, "blink": 0.0, "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "energy": 0.0}
        base.update(self.anim)
        return base


class DummyCam:
    active = False

    def send(self, f):
        pass


BASE = {
    "avatar_id": "zhixia", "bg_color": "#143D3B", "bg_image": None, "avatar_x": 0.655,
    "overlay_enabled": True, "brand": "云镜数字人", "eyebrow": "源头工厂 · 直播专场",
    "title": "好物焕新季", "subtitle": "精选好物 · 工厂直供 · 贴心服务",
    "points": "免费出方案,现货速发,工程配套",
    "ticker": assets.DEFAULT_TICKER, "resolution": "1280x720",
}


def shot(name, st=None, anim=None, now=None):
    s = dict(BASE)
    if st:
        s.update(st)
    r = Renderer(DummyStudio(s), DummyDrivers(anim), DummyCam())
    frame = r.render_frame(now if now is not None else time.time())
    path = os.path.join(QA, name)
    cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("saved", path)
    return frame


if __name__ == "__main__":
    shot("v2_zhixia_idle.jpg", now=100.0)
    shot("v2_zhixia_talk.jpg", anim={"mouth": 0.95, "energy": 0.8, "yaw": 0.3, "pitch": 0.2}, now=100.3)
    shot("v2_qiming_blue.jpg", {"avatar_id": "qiming", "bg_color": "#152F52", "title": "政企办公方案", "eyebrow": "工程配套 · 源头直供"}, now=100.0)
    shot("v2_xiaodi_warm.jpg", {"avatar_id": "xiaodi", "bg_color": "#4A3227", "title": "工厂直供专场", "eyebrow": "限时福利 · 直播专享"}, now=100.0)
    shot("v2_1080p.jpg", {"resolution": "1920x1080"}, now=100.0)