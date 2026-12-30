# -*- coding: utf-8 -*-
"""Asset loading, colour helpers and custom avatar preparation."""
from __future__ import annotations

import json
import os
import shutil
import time
import uuid

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")
AVATARS = os.path.join(ASSETS, "avatars")
RUNTIME = os.path.join(ROOT, "runtime")
RAW = os.path.join(ASSETS, "raw")
MODELS = os.path.join(ASSETS, "models")

os.makedirs(RUNTIME, exist_ok=True)

FONT_CANDIDATES = {
    "regular": [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\Deng.ttf", r"C:\Windows\Fonts\simhei.ttf"],
    "bold": [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\Dengb.ttf", r"C:\Windows\Fonts\simhei.ttf"],
    "light": [r"C:\Windows\Fonts\msyhl.ttc", r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\Deng.ttf"],
    "num": [r"C:\Windows\Fonts\bahnschrift.ttf", r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\msyhbd.ttc"],
}


def font_path(kind: str = "regular") -> str:
    for p in FONT_CANDIDATES.get(kind, FONT_CANDIDATES["regular"]):
        if os.path.exists(p):
            return p
    return r"C:\Windows\Fonts\simhei.ttf"


# ------------------------------------------------------------------ colours
def hex_to_rgb(color: str) -> tuple[int, int, int]:
    c = (color or "#143D3B").strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    try:
        return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    except Exception:
        return 20, 61, 59


def rgb_to_hex(rgb) -> str:
    return "#{:02X}{:02X}{:02X}".format(*(int(max(0, min(255, round(v)))) for v in rgb))


def mix(c1, c2, t: float):
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2))


def lighten(rgb, t: float):
    return mix(rgb, (255, 255, 255), t)


def darken(rgb, t: float):
    return mix(rgb, (0, 0, 0), t)


def is_valid_hex(s: str) -> bool:
    if not isinstance(s, str):
        return False
    s = s.strip()
    return len(s) == 7 and s[0] == "#" and all(ch in "0123456789abcdefABCDEF" for ch in s[1:])


# ------------------------------------------------------------------ avatars
_AVATAR_META_CACHE: dict[str, tuple[float, dict | None]] = {}
_AVATAR_META_TTL = 1.0
_AVATAR_IDS = ("zhixia", "qiming", "xiaodi", "custom")


def invalidate_avatar_cache():
    """头像上传 / 删除 / 替换后立即失效，避免读到旧 meta。"""
    _AVATAR_META_CACHE.clear()


def list_avatars() -> list[dict]:
    out = []
    if not os.path.isdir(AVATARS):
        return out
    for cid in _AVATAR_IDS:
        m = get_avatar_meta(cid)
        if m is not None:
            out.append(dict(m))
    return out


def get_avatar_meta(cid: str) -> dict | None:
    """头像元数据高频读取（渲染/状态轮询每次都会用到）。

    原实现每次重新遍历 4 个头像目录并解析所有 meta.json（实测约 5.5ms/次）；
    这里按头像做 1 秒 TTL 内存缓存，上传等写操作调用 invalidate_avatar_cache()
    立即失效，命中时仅 ~0.002ms，高频路径提速约三个数量级。
    """
    if cid not in _AVATAR_IDS:
        return None
    now = time.monotonic()
    ent = _AVATAR_META_CACHE.get(cid)
    if ent is not None and now - ent[0] < _AVATAR_META_TTL:
        m = ent[1]
        return dict(m) if m is not None else None
    d = os.path.join(AVATARS, cid)
    mp = os.path.join(d, "meta.json")
    bp = os.path.join(d, "base.png")
    m = None
    if os.path.exists(mp) and os.path.exists(bp):
        try:
            with open(mp, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                loaded["thumb"] = f"/assets/avatars/{cid}/thumb.png"
                tp = os.path.join(d, "thumb.png")
                if not os.path.exists(tp):
                    make_thumb(bp, tp)
                m = loaded
        except Exception as e:
            print("[assets] skip avatar", cid, e)
    _AVATAR_META_CACHE[cid] = (now, m)
    return dict(m) if m is not None else None


def make_thumb(base_png: str, thumb_png: str, height: int = 420):
    rgba = cv2.imread(base_png, cv2.IMREAD_UNCHANGED)
    if rgba is None:
        return
    h, w = rgba.shape[:2]
    nw = max(1, int(round(w * height / h)))
    sm = cv2.resize(rgba, (nw, height), interpolation=cv2.INTER_AREA)
    cv2.imwrite(thumb_png, sm, [cv2.IMWRITE_PNG_COMPRESSION, 6])


def _chroma_key_bgr(bgr: np.ndarray) -> np.ndarray:
    """Lightweight green-screen removal for custom uploads."""
    b, g, r = [bgr[:, :, i].astype(np.float32) for i in range(3)]
    excess = g - np.maximum(r, b)
    alpha = np.clip((70.0 - excess) / 45.0, 0, 1)
    g2 = g - np.maximum(excess, 0) * 0.9
    return np.dstack([b, np.clip(g2, 0, 255), r, alpha * 255]).astype(np.uint8)


def _remove_bg_grabcut(bgr: np.ndarray) -> np.ndarray:
    """Best-effort background removal for non-transparent custom portraits."""
    h, w = bgr.shape[:2]
    scale = min(1.0, 520.0 / max(h, w))
    small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    mask = np.zeros(small.shape[:2], np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    rect = (int(small.shape[1] * 0.02), int(small.shape[0] * 0.02),
            int(small.shape[1] * 0.96), int(small.shape[0] * 0.96))
    try:
        cv2.grabCut(small, mask, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
        # If grabcut removed almost everything, bail out and keep the whole frame.
        if fg.mean() < 0.08:
            fg = np.ones(small.shape[:2], np.float32)
    except Exception:
        fg = np.ones(small.shape[:2], np.float32)
    # Keep the largest component and fill holes.
    m = (fg > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == keep).astype(np.uint8)
        hh, ww = m.shape
        ff = m.copy()
        ffmask = np.zeros((hh + 2, ww + 2), np.uint8)
        cv2.floodFill(ff, ffmask, (0, 0), 2)
        m = np.where(ff == 0, 1, m).astype(np.uint8)
    alpha_small = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.8)
    alpha = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.dstack([bgr, np.clip(alpha * 255, 0, 255)]).astype(np.uint8)


def prepare_custom_avatar(data: bytes, filename: str = "") -> dict:
    """Decode an uploaded image, remove its backdrop and store it as avatar 'custom'."""
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("无法解析图片，请上传 PNG / JPG / WebP")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    elif img.shape[2] == 4:
        pass
    else:
        raise ValueError("不支持的图片格式")

    h, w = img.shape[:2]
    if max(h, w) > 2000:
        s = 2000.0 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]

    alpha = img[:, :, 3]
    has_alpha = (alpha < 245).mean() > 0.02
    if has_alpha:
        # Trim fully transparent margins only.
        ys, xs = np.where(alpha > 10)
        if len(xs) == 0:
            raise ValueError("图片内容为空")
        rgba = img
    else:
        bgr = img[:, :, :3]
        # Detect green screen by sampling corners.
        corners = np.concatenate([bgr[:24, :24].reshape(-1, 3), bgr[:24, -24:].reshape(-1, 3)])
        cb = corners.astype(np.float32).mean(axis=0)
        is_green = (cb[1] > cb[0] * 1.22 and cb[1] > cb[2] * 1.22)
        rgba = _chroma_key_bgr(bgr) if is_green else _remove_bg_grabcut(bgr)
        ys, xs = np.where(rgba[:, :, 3] > 16)
        if len(xs) == 0:
            raise ValueError("无法识别主体，请使用透明底 PNG 或纯色底照片")

    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    pad = 10
    x0 = max(0, x0 - pad); y0 = max(0, y0 - pad); x1 = min(rgba.shape[1], x1 + pad); y1 = min(rgba.shape[0], y1 + pad)
    crop = rgba[y0:y1, x0:x1]
    # cap height and resize to 1200 sprite height
    ch, cw = crop.shape[:2]
    target_h = 1200
    target_w = int(round(cw * target_h / ch))
    if target_w > 2400:  # extremely wide image, fit by width instead
        target_w = 2400
        target_h = int(round(ch * target_w / cw))
    sprite = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)

    d = os.path.join(AVATARS, "custom")
    os.makedirs(d, exist_ok=True)
    # Clear stale layers from any older custom pack.
    for fn in os.listdir(d):
        try:
            os.remove(os.path.join(d, fn))
        except Exception:
            pass
    cv2.imwrite(os.path.join(d, "base.png"), sprite)
    make_thumb(os.path.join(d, "base.png"), os.path.join(d, "thumb.png"))
    meta = {
        "id": "custom",
        "name": "自定义形象",
        "role": "我的专属数字人",
        "tag": "自定义 · 律动模式",
        "desc": "已移除背景的专属形象，支持音频律动、呼吸与视频联动。",
        "accent": "#B794F6",
        "scale": 1.0,
        "x": 0.655,
        "sprite": [int(sprite.shape[1]), int(sprite.shape[0])],
        "face": [0.34, 0.28],
        "mouth_center": [0.5, 0.34],
        "eye_center": [0.5, 0.23],
        "custom": True,
        "original_name": os.path.basename(filename or "upload")[:60],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    invalidate_avatar_cache()
    return meta


def save_custom_background(data: bytes) -> str:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法解析背景图片")
    out = os.path.join(RUNTIME, "custom_bg.jpg")
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out


# ------------------------------------------------------------------ presets
BG_PRESETS = [
    {"name": "墨绿影棚", "hex": "#143D3B"},
    {"name": "商务深蓝", "hex": "#152F52"},
    {"name": "暖调摩卡", "hex": "#4A3227"},
    {"name": "绛紫夜色", "hex": "#35264D"},
    {"name": "雾霾蓝灰", "hex": "#34495E"},
    {"name": "复古酒红", "hex": "#57222A"},
    {"name": "松石青", "hex": "#124B54"},
    {"name": "中性石墨", "hex": "#2B3038"},
    {"name": "奶油米白", "hex": "#D9CBB8"},
    {"name": "绯霞粉", "hex": "#7C3B55"},
    {"name": "苔原绿", "hex": "#2F4A36"},
    {"name": "琥珀棕", "hex": "#6A4423"},
]

DEFAULT_SCRIPT = (
    "大家好，欢迎来到云镜数字人直播间！今天给大家带来的是精选好物和实用方案，"
    "品质看得见，服务有保障。现在评论区留言，马上为您安排专属解答。"
)

DEFAULT_TICKER = "云镜数字人 · 直播专场 · 精选好物 · 工厂直供 · 评论区留言获取专属解答"