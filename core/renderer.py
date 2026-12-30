# -*- coding: utf-8 -*-
"""Frame compositor: studio background + layered digital human + live overlay."""
from __future__ import annotations

import math
import os
import random
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import assets
from .assets import (AVATARS, RUNTIME, darken, font_path, hex_to_rgb, lighten, mix)

GOLD = (246, 193, 91)
WHITE = (255, 255, 255)


# --------------------------------------------------------------------------- PIL helpers
def _font(kind: str, size: int):
    return ImageFont.truetype(font_path(kind), max(8, int(round(size))))


def _text_metrics(text: str, font):
    tmp = Image.new("RGBA", (8, 8))
    d = ImageDraw.Draw(tmp)
    b = d.textbbox((0, 0), text, font=font)
    return b[2] - b[0], b[3] - b[1], b[0], b[1]


def add_text(base: Image.Image, x: float, y: float, text: str, font, fill, shadow=None, anchor_center=False):
    """Draw text onto RGBA canvas with proper alpha compositing. Returns (width, height)."""
    w, h, l, t = _text_metrics(text, font)
    if anchor_center:
        x = x - w / 2.0
        y = y - h / 2.0
    if shadow:
        col, dx, dy, blur = shadow
        pad = int(blur * 3 + max(abs(dx), abs(dy)) + 4)
        sh = Image.new("RGBA", (int(w + pad * 2), int(h + pad * 2)), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        sd.text((pad - l + dx, pad - t + dy), text, font=font, fill=col)
        if blur > 0:
            sh = sh.filter(ImageFilter.GaussianBlur(blur))
        base.alpha_composite(sh, (int(round(x - pad + l)), int(round(y - pad + t))))
    tmp = Image.new("RGBA", base.size, (0, 0, 0, 0))
    ImageDraw.Draw(tmp).text((x - l, y - t), text, font=font, fill=fill)
    base.alpha_composite(tmp)
    return w, h


def pil_to_layer(img: Image.Image):
    """Convert RGBA PIL image to a float layer (BGR 0-255, alpha 0-1)."""
    arr = np.asarray(img, dtype=np.float32)
    rgb = arr[:, :, :3][:, :, ::-1].copy()  # RGB -> BGR
    a = arr[:, :, 3:4] / 255.0
    return {"bgr": rgb, "a": a, "w": img.width, "h": img.height}


def blit(frame: np.ndarray, layer: dict, x: int, y: int):
    H, W = frame.shape[:2]
    lw, lh = layer["w"], layer["h"]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + lw), min(H, y + lh)
    if x1 <= x0 or y1 <= y0:
        return
    sx0, sy0 = x0 - x, y0 - y
    sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
    a = layer["a"][sy0:sy1, sx0:sx1]
    rgb = layer["bgr"][sy0:sy1, sx0:sx1]
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = np.clip(roi * (1.0 - a) + rgb * a, 0, 255).astype(np.uint8)


def clip_pil(img: Image.Image):
    bbox = img.getbbox()
    if not bbox:
        return None, 0, 0
    return pil_to_layer(img.crop(bbox)), bbox[0], bbox[1]


def _rgba(size, color=(0, 0, 0, 0)):
    return Image.new("RGBA", size, color)


# --------------------------------------------------------------------------- avatar pack
def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class AvatarPack:
    """Layered sprite avatar with multi-dimensional viseme mouth warp (v1.6.0).

    The sprites only provide three mouth poses (closed / half / open "a").
    Blending them by a single openness value made round-lip vowels (o/u/ü)
    look like a half-open wide "a" mouth with teeth/tongue showing and a
    visible patch edge around the lower face.  Now:

    * the sprite blend is confined to a feathered ellipse around the mouth
      (the old mask covered the whole chin/jaw, hence the seam), with the
      sprite skin colour matched to the base in the ellipse ring;
    * the oral cavity gets decisive weight (no half-transparent teeth ghost);
    * a local displacement warp shapes the lips: round pulls the mouth
      corners inward and parts the lips vertically (small round O), wide
      pulls corners outward and flattens, open drops the lower lip/jaw,
      close presses the lips.  Displacement bumps peak at the corners/lips
      and decay to zero on the cheeks/chin, so the rest of the face is
      untouched;
    * when rounding, the cavity is darkened after the warp so teeth are
      occluded the way puckered lips occlude them.
    """

    def __init__(self, meta: dict):
        self.meta = meta
        d = os.path.join(AVATARS, meta["id"])
        base = cv2.imread(os.path.join(d, "base.png"), cv2.IMREAD_UNCHANGED)
        if base is None:
            raise FileNotFoundError(os.path.join(d, "base.png"))
        if base.shape[2] == 3:
            base = cv2.cvtColor(base, cv2.COLOR_BGR2BGRA)
        self.base = np.ascontiguousarray(base)
        self.h, self.w = self.base.shape[:2]
        self.custom = bool(meta.get("custom"))
        self.layers = {}
        # mouth geometry from meta (mouth_center / face width fractions)
        mc = meta.get("mouth_center") or [0.5, 0.34]
        self.mx, self.my = float(mc[0]) * self.w, float(mc[1]) * self.h
        face_w = float((meta.get("face") or [0.33])[0]) * self.w
        self.mw = max(28.0, face_w * 0.26)      # mouth half-width (px, sprite space)
        self.mh = self.mw * 0.55                # mouth half-height unit
        # warp / blend ROI around the mouth
        self.roi = (max(0, int(self.mx - self.mw * 2.7)), max(0, int(self.my - self.mh * 2.1)),
                    min(self.w, int(self.mx + self.mw * 2.7)), min(self.h, int(self.my + self.mh * 3.6)))
        x0, y0, x1, y1 = self.roi
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        self._dx = (xx - self.mx) / self.mw
        self._dy = (yy - self.my) / self.mh
        # feathered ellipse blend mask (mouth only, not chin/jaw)
        ell = (self._dx / 1.45) ** 2 + ((self._dy - 0.35) / 1.75) ** 2
        self._ellipse = _smoothstep((1.15 - ell) / 0.55).astype(np.float32)
        # cavity ellipse for round-lip teeth occlusion (unit round shape)
        if not self.custom:
            for kind in ("half", "open", "blink"):
                vp = os.path.join(d, f"{kind}.png")
                mp = os.path.join(d, f"mask_{kind}.png")
                if not (os.path.exists(vp) and os.path.exists(mp)):
                    continue
                v = cv2.imread(vp, cv2.IMREAD_UNCHANGED)
                m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
                if v is None or m is None:
                    continue
                mf = m.astype(np.float32) / 255.0
                ys, xs = np.where(mf > 0.004)
                if len(xs) == 0:
                    continue
                bx0, bx1 = int(xs.min()), int(xs.max()) + 1
                by0, by1 = int(ys.min()), int(ys.max()) + 1
                layer = {
                    "rgb": np.ascontiguousarray(v[by0:by1, bx0:bx1, :3]),
                    "mask": np.ascontiguousarray(mf[by0:by1, bx0:bx1]),
                    "bbox": (bx0, by0, bx1, by1),
                }
                if kind in ("half", "open"):
                    # colour-match sprite skin to base skin in the ellipse ring
                    # (Poisson-style seam hiding approximation) and keep a
                    # mouth-ROI crop for the ellipse blend.
                    crop = v[y0:y1, x0:x1, :3].astype(np.float32)
                    base_crop = self.base[y0:y1, x0:x1, :3].astype(np.float32)
                    ring = (ell > 0.85) & (ell < 1.55)
                    if ring.sum() > 200:
                        for c in range(3):
                            src = np.median(crop[:, :, c][ring])
                            dst = np.median(base_crop[:, :, c][ring])
                            gain = float(np.clip(dst / max(1.0, src), 0.92, 1.08))
                            off = float(np.clip(dst - src * gain, -8.0, 8.0))
                            crop[:, :, c] = crop[:, :, c] * gain + off
                    layer["roi_rgb"] = np.clip(crop, 0, 255).astype(np.uint8)
                self.layers[kind] = layer

    def mouth_width_px(self, viseme: dict) -> float:
        """Effective mouth width in sprite px for a viseme (QA / tests)."""
        rd = float(viseme.get("round", 0.0))
        wd = float(viseme.get("wide", 0.0))
        width = float(viseme.get("width", 1.0))
        shift = self.mw * (0.30 * rd - 0.16 * wd)
        return 2.0 * (self.mw - shift) * width

    def compose(self, mouth, blink: float) -> np.ndarray:
        """mouth: viseme dict {open,round,wide,close,teeth,width} or legacy float."""
        rgba = self.base.copy()
        if not self.layers:
            return rgba
        if isinstance(mouth, dict):
            vis = mouth
        else:
            vis = {"open": float(mouth or 0.0), "round": 0.0, "wide": 0.15,
                   "close": 0.0, "teeth": 0.0, "width": 1.0}
        o = max(0.0, min(0.92, float(vis.get("open", 0.0))))
        rd = max(0.0, min(1.0, float(vis.get("round", 0.0))))
        wd = max(0.0, min(1.0, float(vis.get("wide", 0.0))))
        cl = max(0.0, min(1.0, float(vis.get("close", 0.0))))
        te = max(0.0, min(1.0, float(vis.get("teeth", 0.0))))
        width = max(0.7, min(1.3, float(vis.get("width", 1.0))))

        x0, y0, x1, y1 = self.roi
        if o > 0.02 or te > 0.05:
            # sprite strength: half pose fully in by open~0.30, the exaggerated
            # open pose only for genuinely wide-open vowels (open > 0.60)
            hs = float(_smoothstep(np.array([o / 0.30]))[0])
            os_ = float(_smoothstep(np.array([(o - 0.60) / 0.28]))[0]) if o > 0.60 else 0.0
            roi = rgba[y0:y1, x0:x1, :3].astype(np.float32)
            for kind, strength in (("half", hs), ("open", os_)):
                if strength <= 0.004 or kind not in self.layers:
                    continue
                # decisive cavity weight: alpha saturates inside the ellipse
                # instead of a uniform translucent overlay (teeth ghosting)
                a = np.clip(self._ellipse * 1.7, 0.0, 1.0) * strength
                src = self.layers[kind]["roi_rgb"].astype(np.float32)
                roi = roi * (1.0 - a[..., None]) + src * a[..., None]
            rgba[y0:y1, x0:x1, :3] = np.clip(roi, 0, 255).astype(np.uint8)

        # ---- local lip warp (displacement bumps, zero on cheeks/chin) ----
        if o > 0.01 or rd > 0.02 or wd > 0.02 or cl > 0.02 or width != 1.0:
            dx, dy = self._dx, self._dy
            # corners: round/close pull inward, wide pulls outward
            shift = self.mw * (0.30 * rd - 0.16 * wd + 0.04 * cl) + self.mw * (1.0 - width)
            bump = np.exp(-((np.abs(dx) - 1.0) / 0.45) ** 2) * np.exp(-(dy / 0.68) ** 2)
            src_x = (x0 + np.arange(x1 - x0, dtype=np.float32)[None, :]
                     + np.sign(dx) * shift * bump)
            # vertical: round parts lips (taller O), wide/teeth flatten,
            # small target opening raises the lower lip toward the half pose
            vshift = self.mh * (0.16 * rd - 0.22 * wd - 0.10 * te)
            vbump = np.exp(-(dx / 0.95) ** 2)
            upper = np.exp(-((dy + 0.45) / 0.45) ** 2)
            lower = np.exp(-((dy - 0.55) / 0.50) ** 2)
            jaw = o * self.mh * 0.28 - rd * self.mh * 0.10
            jaw_g = (_smoothstep((dy - 0.2) / 1.0) * np.exp(-(dx / 1.3) ** 2)
                     * _smoothstep((3.0 - dy) / 1.3))
            squash = max(0.0, 0.46 - o) * self.mh * (1.35 - 0.35 * rd) * (1.0 - 0.8 * te)
            src_y = (y0 + np.arange(y1 - y0, dtype=np.float32)[:, None]
                     - vshift * vbump * (lower - upper) - jaw * jaw_g
                     + squash * vbump * lower - squash * 0.35 * vbump * upper)
            roi = rgba[y0:y1, x0:x1]
            warped = cv2.remap(roi, (src_x - x0).astype(np.float32),
                               (src_y - y0).astype(np.float32), cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            rgba[y0:y1, x0:x1] = warped
            # round-lip cavity occlusion AFTER warp (dst space): puckered lips
            # hide most teeth; darken toward deep oral shadow
            if rd > 0.05 and o > 0.03:
                d2 = (dx / (0.80 - 0.30 * rd)) ** 2 + ((dy - 0.22) / 0.52) ** 2
                cav = _smoothstep((1.0 - d2) / 0.5) * min(1.0, rd * 1.2) * 0.62
                dark = np.array([38, 32, 72], np.float32)  # BGR
                roi = rgba[y0:y1, x0:x1, :3].astype(np.float32)
                rgba[y0:y1, x0:x1, :3] = np.clip(
                    roi * (1.0 - cav[..., None]) + dark * cav[..., None], 0, 255).astype(np.uint8)

        b = max(0.0, min(1.0, blink))
        if b > 0.02 and "blink" in self.layers:
            L = self.layers["blink"]
            bx0, by0, bx1, by1 = L["bbox"]
            mask = cv2.GaussianBlur(L["mask"], (0, 0), 2.0)
            a = np.clip(mask * 1.35, 0.0, 1.0)[:, :, None] * b
            cur = rgba[by0:by1, bx0:bx1, :3].astype(np.float32)
            rgba[by0:by1, bx0:bx1, :3] = np.clip(
                cur * (1.0 - a) + L["rgb"].astype(np.float32) * a, 0, 255).astype(np.uint8)
        return rgba


# --------------------------------------------------------------------------- background
def _cover_resize(img: np.ndarray, W: int, H: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(W / w, H / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = (nw - W) // 2
    y0 = (nh - H) // 2
    return img[y0:y0 + H, x0:x0 + W]


def build_background(W: int, H: int, color: str, bg_image: str | None, anchor_x: float) -> np.ndarray:
    k = H / 720.0
    c = hex_to_rgb(color)
    if bg_image and os.path.exists(bg_image):
        img = cv2.imread(bg_image, cv2.IMREAD_COLOR)
        if img is not None:
            img = _cover_resize(img, W, H)
            yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
            # Slightly darken top & bottom so overlay text stays readable.
            shade = 1.0 - 0.30 * np.clip(yy - 0.55, 0, 1) ** 1.2 - 0.10 * np.clip(0.25 - yy, 0, 1)
            img = np.clip(img.astype(np.float32) * shade[..., None], 0, 255).astype(np.uint8)
            out = Image.fromarray(img[:, :, ::-1], "RGB").convert("RGBA")
        else:
            out = None
    else:
        out = None

    if out is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        nx = xx / max(1, W - 1)
        ny = yy / max(1, H - 1)
        c_arr = np.array(c, np.float32)
        # Vivid same-hue highlight so the backdrop stays saturated instead of turning grey.
        glow = np.array([min(255.0, float(v) * 1.62 + 8.0) for v in c], np.float32)
        top = c_arr
        bot = np.array(darken(c, 0.58), np.float32)
        g = np.power(ny, 1.05)
        img = top[None, None, :] * (1 - g[..., None]) + bot[None, None, :] * g[..., None]

        # key glow behind the host (soft vertical oval)
        spot = np.exp(-(((nx - 0.65) / 0.36) ** 2 + ((ny - 0.43) / 0.52) ** 2))[..., None]
        img = img * (1 - 0.82 * spot) + glow[None, None, :] * (0.82 * spot)

        # subtle fill light from the upper-left corner
        sp2 = (np.exp(-(((nx - 0.0) / 0.42) ** 2 + ((ny - 0.02) / 0.48) ** 2)) * 0.34)[..., None]
        img = img * (1 - sp2) + glow[None, None, :] * sp2

        # diagonal light beam
        beam = np.exp(-(((nx * 0.62 + ny * 0.78) - 0.58) / 0.14) ** 2) * (1 - ny * 0.45) * 0.055
        img = img + (np.array(lighten(c, 0.55), np.float32)[None, None, :] - img) * beam[..., None]

        # vignette
        r = np.sqrt(((nx - 0.5) / 0.64) ** 2 + ((ny - 0.48) / 0.72) ** 2)
        vig = 1.0 - 0.44 * np.clip(r - 0.46, 0, 1.25) ** 1.65
        img = img * np.clip(vig, 0.42, 1.0)[..., None]

        # stage floor
        floor = 1.0 - 0.30 * np.clip((ny - 0.70) / 0.30, 0, 1) ** 1.25
        img = img * floor[..., None]
        out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB").convert("RGBA")

    # decorative rings & bokeh (kept subtle)
    deco = _rgba((W, H))
    dd = ImageDraw.Draw(deco)
    cx, cy = anchor_x * W, 0.44 * H
    ring_col = lighten(c, 0.65)
    dd.ellipse([cx - 0.40 * H, cy - 0.40 * H, cx + 0.40 * H, cy + 0.40 * H],
               outline=ring_col + (30,), width=max(2, int(round(2 * k))))
    dd.ellipse([cx - 0.50 * H, cy - 0.50 * H, cx + 0.50 * H, cy + 0.50 * H],
               outline=GOLD + (24,), width=max(1, int(round(1.5 * k))))
    # subtle dot grid on the left for a "studio" texture
    for gy in range(int(120 * k), int(300 * k), int(28 * k)):
        for gx in range(int(44 * k), int(260 * k), int(28 * k)):
            dd.ellipse([gx, gy, gx + 2.2 * k, gy + 2.2 * k], fill=(255, 255, 255, 24))
    out = Image.alpha_composite(out, deco)

    # bokeh
    bok = _rgba((W, H))
    bd = ImageDraw.Draw(bok)
    for (bx, by, br, ba) in [(0.07, 0.20, 0.110, 15), (0.16, 0.74, 0.075, 13), (0.93, 0.16, 0.085, 11),
                             (0.88, 0.66, 0.050, 10), (0.02, 0.52, 0.060, 12)]:
        bd.ellipse([(bx - br) * W, (by - br * 0.55) * H, (bx + br) * W, (by + br * 0.55) * H],
                   fill=lighten(c, 0.6) + (ba,))
    bok = bok.filter(ImageFilter.GaussianBlur(9 * k))
    out = Image.alpha_composite(out, bok)

    # anchor shadow on the floor
    sh = _rgba((W, H))
    sd = ImageDraw.Draw(sh)
    sx, sy = anchor_x * W, H * 0.985
    sd.ellipse([sx - 0.245 * W, sy - 0.052 * H, sx + 0.245 * W, sy + 0.070 * H], fill=(0, 0, 0, 120))
    sh = sh.filter(ImageFilter.GaussianBlur(22 * k))
    out = Image.alpha_composite(out, sh)

    arr = np.asarray(out.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------- overlays
class OverlayRenderer:
    def __init__(self):
        self.cache: dict = {}

    def _cached(self, key, builder):
        if key in self.cache:
            return self.cache[key]
        if len(self.cache) > 80:
            self.cache.clear()
        val = builder()
        self.cache[key] = val
        return val

    # ---- top badges
    def _build_live_pill(self, k):
        h = 38 * k
        f = _font("bold", 17 * k)
        fs = _font("bold", 15 * k)
        w1, _, _, _ = _text_metrics("LIVE", f)
        w2, _, _, _ = _text_metrics("直播中", fs)
        W = int(58 * k + w1 + 16 * k + w2 + 16 * k)
        img = _rgba((W, int(h)))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, W - 1, h - 1], radius=h / 2, fill=(8, 10, 16, 168),
                            outline=(255, 255, 255, 34), width=max(1, int(k)))
        cy = h / 2
        # pulsing dot drawn statically (a soft ring around it)
        d.ellipse([15 * k, cy - 8 * k, 31 * k, cy + 8 * k], fill=(255, 77, 79, 55))
        d.ellipse([19.5 * k, cy - 3.5 * k, 26.5 * k, cy + 3.5 * k], fill=(255, 86, 88, 255))
        # manually center vertically
        _, th, _, _ = _text_metrics("LIVE", f)
        add_text(img, 38 * k, cy - th / 2, "LIVE", f, (255, 255, 255, 255))
        d = ImageDraw.Draw(img)
        d.line([(46 * k + w1, cy - 7 * k), (46 * k + w1, cy + 7 * k)], fill=(255, 255, 255, 55), width=max(1, int(k)))
        _, th2, _, _ = _text_metrics("直播中", fs)
        add_text(img, 55 * k + w1, cy - th2 / 2, "直播中", fs, (255, 255, 255, 215))
        return pil_to_layer(img)

    def _build_brand_pill(self, k, brand):
        brand = (brand or "").strip()
        if not brand:
            return None
        f = _font("bold", 19 * k)
        tw, th, _, _ = _text_metrics(brand, f)
        h = 40 * k
        W = int(46 * k + tw + 24 * k)
        img = _rgba((W, int(h)))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, W - 1, h - 1], radius=h / 2, fill=(8, 10, 16, 135),
                            outline=(255, 255, 255, 40), width=max(1, int(k)))
        cy = h / 2
        # small gold mark
        s = 9 * k
        d.polygon([(16 * k, cy), (16 * k + s, cy - s), (16 * k + 2 * s, cy), (16 * k + s, cy + s)], fill=GOLD + (255,))
        add_text(img, 16 * k + 2 * s + 12 * k, cy - th / 2, brand, f, (255, 255, 255, 242))
        return pil_to_layer(img)

    # ---- left/right headline block
    def _split_title(self, title: str) -> list[str]:
        title = (title or "").strip()
        if not title:
            return ["直播专场"]
        if "\n" in title:
            return [s.strip() for s in title.split("\n") if s.strip()][:2]
        if len(title) <= 6:
            return [title]
        # balance two lines, preferring a slightly longer first line
        n = len(title)
        cut = (n + 1) // 2 if n <= 10 else 5
        return [title[:cut], title[cut:]]

    def _build_headline(self, W, H, st, anchor_x):
        k = H / 720.0
        compact = 0.43 <= anchor_x <= 0.58
        title = (st.get("title") or "").strip()
        eyebrow = (st.get("eyebrow") or "").strip()
        subtitle = (st.get("subtitle") or "").strip()
        points = [p.strip() for p in (st.get("points") or "").replace("，", ",").split(",") if p.strip()][:4]
        lines = self._split_title(title)

        side_left = anchor_x >= 0.5
        block_w = int(0.44 * W) if not compact else int(0.34 * W)
        block_w = min(block_w, int(620 * k))
        if compact:
            x0 = int(50 * k)
            y0 = int(0.135 * H)
            y = float(y0)
            title_size = 48 * k
            sub_size = 19 * k
            eb_size = 16 * k
        else:
            x0 = int(54 * k) if side_left else int(W - 54 * k - block_w)
            y0 = int(0.24 * H)
            y = float(y0)
            title_size = 68 * k
            sub_size = 21 * k
            eb_size = 17 * k

        # auto-fit title font to block width
        max_title_w = block_w - 8 * k
        while title_size > 30 * k:
            f = _font("bold", title_size)
            if max(_text_metrics(ln, f)[0] for ln in lines) <= max_title_w:
                break
            title_size *= 0.94
        f_title = _font("bold", title_size)
        f_sub = _font("regular", sub_size)
        f_eb = _font("bold", eb_size)
        f_pt = _font("regular", 16 * k if not compact else 15 * k)

        canvas_h = int(0.62 * H)
        canvas_w = int(block_w + 28 * k)
        img = _rgba((canvas_w, canvas_h))
        d = ImageDraw.Draw(img)
        ox = 8 * k

        # eyebrow
        if eyebrow:
            d.rounded_rectangle([ox, y + 4 * k, ox + 4 * k, y + eb_size + 3 * k], radius=2 * k, fill=GOLD + (255,))
            add_text(img, ox + 13 * k, y, eyebrow, f_eb, GOLD + (255,))
            y += eb_size + 18 * k
        else:
            y += 4 * k

        # title lines
        line_gap = 12 * k if not compact else 8 * k
        for i, ln in enumerate(lines):
            col = (255, 255, 255, 255) if i == 0 else GOLD + (255,)
            _, th = add_text(img, ox, y, ln, f_title, col,
                             shadow=((0, 0, 0, 130), 0, int(4 * k), int(5 * k)))
            y += th + line_gap
        y += 4 * k
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([ox, y, ox + 56 * k, y + 5 * k], radius=2.5 * k, fill=GOLD + (255,))
        y += 22 * k

        # subtitle (wrap by characters if too long)
        if subtitle:
            max_w = block_w - 6 * k
            chunks, cur = [], ""
            for ch in subtitle:
                if _text_metrics(cur + ch, f_sub)[0] > max_w and cur:
                    chunks.append(cur)
                    cur = ch
                else:
                    cur += ch
            if cur:
                chunks.append(cur)
            for chunk in chunks[:3]:
                _, th = add_text(img, ox, y, chunk, f_sub, (255, 255, 255, 238),
                                 shadow=((0, 0, 0, 100), 0, int(2 * k), int(3 * k)))
                y += th + 7 * k
            y += 12 * k

        # selling-point chips
        d = ImageDraw.Draw(img)
        cxp, cyp = ox, y
        for pt in points:
            tw, th, _, _ = _text_metrics(pt, f_pt)
            cw, ch = tw + 38 * k, th + 18 * k
            if cxp + cw > ox + block_w - 4 * k and cxp > ox:
                cxp = ox
                cyp += ch + 10 * k
            if cyp + ch > canvas_h - 4:
                break
            d = ImageDraw.Draw(img)
            d.rounded_rectangle([cxp, cyp, cxp + cw, cyp + ch], radius=ch / 2,
                                fill=(8, 11, 18, 128), outline=GOLD + (120,), width=max(1, int(round(1.2 * k))))
            d.ellipse([cxp + 12 * k, cyp + ch / 2 - 3.2 * k, cxp + 12 * k + 6.4 * k, cyp + ch / 2 + 3.2 * k],
                      fill=GOLD + (255,))
            add_text(img, cxp + 25 * k, cyp + (ch - th) / 2, pt, f_pt, (255, 255, 255, 236))
            cxp += cw + 10 * k

        layer, bx, by = clip_pil(img)
        if layer is None:
            return None
        return layer, x0 + bx, y0 + by

    # ---- ticker
    def _build_ticker_bar(self, W, H, k):
        bh = int(46 * k)
        img = _rgba((W, bh))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W, bh], fill=(7, 9, 14, 205))
        d.rectangle([0, 0, W, max(1, int(round(1.6 * k)))], fill=GOLD + (215,))
        # tag pill
        tag = "直播专享"
        f = _font("bold", 15 * k)
        tw, th, _, _ = _text_metrics(tag, f)
        pw, ph = tw + 26 * k, 27 * k
        px, py = 26 * k, (bh - ph) / 2
        d.rounded_rectangle([px, py, px + pw, py + ph], radius=ph / 2, fill=GOLD + (255,))
        add_text(img, px + 13 * k, py + (ph - th) / 2, tag, f, (24, 20, 12, 255))
        # thin divider
        d = ImageDraw.Draw(img)
        dx = px + pw + 14 * k
        d.line([(dx, 12 * k), (dx, bh - 12 * k)], fill=(255, 255, 255, 46), width=max(1, int(k)))
        return pil_to_layer(img), int(dx + 14 * k)

    def _build_ticker_strip(self, H, k, text):
        blue = text or assets.DEFAULT_TICKER
        f = _font("regular", 19 * k)
        sh = int(36 * k)
        # measure loop text incl. separator
        sep = "◆"
        tw, _, _, _ = _text_metrics(blue, f)
        sw, _, _, _ = _text_metrics(sep, f)
        gap = 26 * k
        loop_len = int(math.ceil(tw + gap * 2 + sw + gap * 2))
        img = _rgba((loop_len * 2, sh))
        _, th, _, _ = _text_metrics(blue, f)
        y = (sh - th) / 2
        for i in range(2):
            base_x = i * loop_len
            add_text(img, base_x, y, blue, f, (255, 255, 255, 240))
            add_text(img, base_x + tw + gap, y, sep, f, GOLD + (220,))
        arr = np.asarray(img, dtype=np.float32)
        rgb = arr[:, :, :3][:, :, ::-1].copy()
        a = arr[:, :, 3:4] / 255.0
        return {"bgr": rgb, "a": a, "w": img.width, "h": sh, "loop": loop_len}

    def _build_ticker_fade(self, W, H, k, x_from, x_to):
        bh = int(46 * k)
        w = max(8, int(x_to - x_from))
        img = _rgba((w, bh))
        arr = np.zeros((bh, w, 4), np.float32)
        t = np.linspace(0, 1, w, dtype=np.float32)[None, :]
        arr[:, :, 0:3] = (7, 9, 14)
        arr[:, :, 3] = 205 * np.clip((t - 0.25) / 0.75, 0, 1) ** 1.4
        return pil_to_layer(Image.fromarray(arr.astype(np.uint8), "RGBA"))

    def layers_for(self, W, H, st, anchor_x):
        k = H / 720.0
        static = []
        live = self._cached(("live", W), lambda: self._build_live_pill(k))
        static.append((int(30 * k), int(24 * k), live))
        brand = (st.get("brand") or "").strip()
        if brand:
            bp = self._cached(("brand", W, brand), lambda: self._build_brand_pill(k, brand))
            if bp is not None:
                static.append((int(W - 30 * k - bp["w"]), int(22 * k), bp))
        hl = self._cached(("head", W, H, st.get("title"), st.get("eyebrow"), st.get("subtitle"),
                           st.get("points"), round(anchor_x, 3)),
                          lambda: self._build_headline(W, H, st, anchor_x))
        if hl is not None:
            layer, hx, hy = hl
            static.append((hx, hy, layer))
        bar, text_x = self._cached(("bar", W, H), lambda: self._build_ticker_bar(W, H, k))
        static.append((0, int(H - bar["h"]), bar))
        strip = self._cached(("strip", H, st.get("ticker")), lambda: self._build_ticker_strip(H, k, st.get("ticker")))
        fade_w = int(52 * k)
        fade = self._cached(("fade", W, H), lambda: self._build_ticker_fade(W, H, k, W - fade_w, W))
        return static, strip, text_x, int(H - bar["h"]), fade


# --------------------------------------------------------------------------- renderer thread
class Renderer(threading.Thread):
    def __init__(self, studio, drivers, camera):
        super().__init__(name="renderer", daemon=True)
        self.studio = studio
        self.drivers = drivers
        self.camera = camera
        self._stop = threading.Event()
        self.packs: dict[str, AvatarPack] = {}
        self.overlay = OverlayRenderer()
        self.bg_cache: dict = {}
        self.frame = None
        self.alpha_frame = None
        self.preview_jpeg = b""
        self.live_jpeg = b""
        self._render_preview = None
        self._render_alpha = None
        self.preview_seq = 0
        self.cond = threading.Condition()
        self.fps_measured = 0.0
        self.frame_count = 0
        self.render_ms = 0.0
        self.last_error = ""
        self._next_blink = time.time() + random.uniform(1.5, 3.2)
        self._blink_start = 0.0
        self._fps_window: list[float] = []
        self._next_reset = False
        self.frame_lock = threading.Lock()
        # Danmaku overlay items pushed by the app: [{user, text, t0, lane}]
        self.danmaku_items: list[dict] = []
        self.danmaku_lock = threading.Lock()
        # v1.7.0 neural lip provider: callable(pts, utterance_id, avatar_id)
        # -> BGRA sprite ndarray | None (None = sprite text-drive fallback)
        self.neural_provider = None
        self.neural_active = False

    def push_danmaku(self, user: str, text: str):
        now = time.time()
        with self.danmaku_lock:
            self.danmaku_items = [d for d in self.danmaku_items if now - d["t0"] < 14.0][-24:]
            lane = len(self.danmaku_items) % 4
            self.danmaku_items.append({"user": str(user)[:16], "text": str(text)[:60],
                                       "t0": now, "lane": lane})

    def _draw_danmaku(self, frame, W, H, now):
        """Scrolling danmaku overlay (studio mode only; never in alpha output)."""
        with self.danmaku_lock:
            items = [dict(d) for d in self.danmaku_items if now - d["t0"] < 14.0]
        if not items:
            return frame
        k = H / 720.0
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
        font = _font("bold", 21 * k)
        speed = 150.0 * k          # px per second
        for d in items:
            label = f"{d['user']}：{d['text']}" if d.get("user") else d["text"]
            tw, th, _, _ = _text_metrics(label, font)
            x = W - (now - d["t0"]) * speed
            if x + tw < 0 or x > W:
                continue
            y = (64 + d["lane"] * 40) * k
            add_text(img, x, y, label, font, (255, 255, 255, 242),
                     shadow=((0, 0, 0, 170), int(2 * k), int(2 * k), int(3 * k)))
        return cv2.cvtColor(np.asarray(img.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2BGR)

    def stop(self):
        self._stop.set()

    def _get_pack(self, meta: dict) -> AvatarPack:
        key = meta["id"]
        sig = (meta.get("sprite"), meta.get("custom"), os.path.getmtime(os.path.join(AVATARS, key, "base.png")))
        pk = self.packs.get(key)
        if pk is None or pk.meta.get("_sig") != sig:
            pk = AvatarPack(meta)
            pk.meta["_sig"] = sig
            self.packs[key] = pk
        return pk

    def _checker_bg(self, W, H):
        key = ("checker", W, H)
        bg = self.bg_cache.get(key)
        if bg is None:
            tile = max(12, int(round(24 * H / 720.0)))
            yy, xx = np.mgrid[0:H, 0:W]
            odd = ((xx // tile + yy // tile) & 1).astype(bool)
            bg = np.empty((H, W, 3), dtype=np.uint8)
            bg[~odd] = (46, 39, 35)    # BGR of #23272E
            bg[odd] = (59, 50, 45)     # BGR of #2D323B
            if len(self.bg_cache) > 16:
                self.bg_cache.clear()
            self.bg_cache[key] = bg
        return bg

    def _get_bg(self, W, H, color, bg_image, anchor_x):
        key = (W, H, color, bg_image, round(anchor_x, 3))
        bg = self.bg_cache.get(key)
        if bg is None:
            if len(self.bg_cache) > 12:
                self.bg_cache.clear()
            bg = build_background(W, H, color, bg_image, anchor_x)
            self.bg_cache[key] = bg
        return bg

    def _auto_blink(self, now: float) -> float:
        if now >= self._next_blink:
            self._blink_start = now
            self._next_blink = now + random.uniform(2.6, 5.4)
        dt = now - self._blink_start
        if 0 <= dt <= 0.16:
            # quick close, slightly slower open
            if dt < 0.06:
                return dt / 0.06
            return max(0.0, 1.0 - (dt - 0.06) / 0.10)
        return 0.0

    def render_frame(self, now: float):
        st = self.studio.snapshot()
        transparent = bool(st.get("bg_transparent"))
        W_out, H_out = self.studio.resolution()
        # Render at 720p internally and upscale for 1080p output: keeps 1080P smooth (~30 fps)
        # on CPU-only machines while the virtual camera still receives 1920x1080 frames.
        if H_out > 720:
            W, H = 1280, 720
        else:
            W, H = W_out, H_out
        k = H / 720.0
        self._render_preview = None
        self._render_alpha = None
        anim = self.drivers.get_anim(now)
        meta = self.studio.current_meta()
        pack = self._get_pack(meta)
        custom = pack.custom

        energy = float(max(0.0, min(1.0, anim.get("energy", 0.0))))
        mouth = 0.0 if custom else anim.get("viseme") or float(max(0.0, min(1.0, anim.get("mouth", 0.0))))
        yaw = float(max(-1.2, min(1.2, anim.get("yaw", 0.0))))
        pitch = float(max(-1.2, min(1.2, anim.get("pitch", 0.0))))
        roll = float(max(-0.6, min(0.6, anim.get("roll", 0.0))))
        auto_blink = self._auto_blink(now)
        blink = max(auto_blink, float(max(0.0, min(1.0, anim.get("blink", 0.0)))))

        # placement
        anchor_x = float(st.get("avatar_x", meta.get("x", 0.655)))
        if transparent:
            frame = None
            frame4 = np.zeros((H, W, 4), dtype=np.uint8)  # BGRA, straight alpha
        else:
            frame4 = None
            bg_image = os.path.join(RUNTIME, "custom_bg.jpg") if st.get("bg_image") == "custom" else None
            if bg_image and not os.path.exists(bg_image):
                bg_image = None
            frame = self._get_bg(W, H, st.get("bg_color", "#143D3B"), bg_image, anchor_x).copy()

        # motion (subtle: slow breathing drift + small speech-linked sway, avoid robotic bobbing)
        idle = 1.5 * math.sin(now * 1.7)
        sway = (1.6 * math.sin(now * 0.57 + 0.7) + yaw * 17.0 + (4.0 * energy if custom else 0.0)) * k
        bob = (-1.8 * energy + 6.5 * pitch + 1.2 * idle) * k
        if custom:
            bob += -4.0 * energy * k
        rot = (yaw * 0.022 + roll * 0.85 + 0.0035 * math.sin(now * 0.9)) + (energy * 0.008 * math.sin(now * 5.0) if custom else 0.0)
        scale = 1.0 + 0.0032 * math.sin(now * 1.7) + 0.0035 * energy

        disp_h = H * 1.0 * float(meta.get("scale", 1.0)) * scale
        s = disp_h / pack.h
        cx = anchor_x * W + sway
        bottom = H + 0.062 * H + bob
        cos_a, sin_a = math.cos(rot), math.sin(rot)
        sw, sh = pack.w, pack.h
        # affine: sprite (sw/2, sh) bottom-center pivot -> (cx, bottom)
        M = np.array([
            [cos_a * s, -sin_a * s, 0.0],
            [sin_a * s, cos_a * s, 0.0],
        ], dtype=np.float32)
        px, py = sw / 2.0, float(sh)
        M[0, 2] = cx - (M[0, 0] * px + M[0, 1] * py)
        M[1, 2] = bottom - (M[1, 0] * px + M[1, 1] * py)

        sprite = None
        self.neural_active = False
        if self.neural_provider is not None and anim.get("speaking") \
                and anim.get("pts") is not None:
            try:
                nf = self.neural_provider(float(anim["pts"]),
                                          str(anim.get("utterance_id") or ""),
                                          str(meta.get("id") or ""))
            except Exception:
                nf = None
            if nf is not None and getattr(nf, "shape", None) == pack.base.shape:
                sprite = np.array(nf, copy=True)
                # alpha always from the original sprite: transparent /
                # green-screen output must not be altered by the model
                sprite[:, :, 3] = pack.base[:, :, 3]
                self.neural_active = True
        if sprite is None:
            sprite = pack.compose(mouth, blink)
        # ROI for compositing
        corners = np.array([[0, 0, 1], [sw, 0, 1], [sw, sh, 1], [0, sh, 1]], dtype=np.float32) @ M.T
        x0 = int(max(0, math.floor(corners[:, 0].min()) - 2))
        y0 = int(max(0, math.floor(corners[:, 1].min()) - 2))
        x1 = int(min(W, math.ceil(corners[:, 0].max()) + 2))
        y1 = int(min(H, math.ceil(corners[:, 1].max()) + 2))
        if x1 > x0 and y1 > y0:
            M2 = M.copy()
            M2[0, 2] -= x0
            M2[1, 2] -= y0
            warped = cv2.warpAffine(sprite, M2, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            if transparent:
                frame4[y0:y1, x0:x1] = warped
            else:
                a = warped[:, :, 3:4].astype(np.float32) / 255.0
                roi = frame[y0:y1, x0:x1].astype(np.float32)
                frame[y0:y1, x0:x1] = np.clip(roi * (1.0 - a) + warped[:, :, :3].astype(np.float32) * a, 0, 255).astype(np.uint8)

        if transparent:
            # Transparent background: character only (no studio backdrop / floor shadow / overlays).
            # Composite only inside the avatar ROI so 1080p stays fast enough for live output.
            # Virtual cameras / window capture cannot carry alpha, so the live
            # output composites the character over a pure chroma-key colour
            # (green by default, blue/custom selectable) for the live software
            # to key out.  The preview shows a checkerboard and /api/frame.png
            # returns the true RGBA frame.
            key_rgb = hex_to_rgb(st.get("bg_key_color") or "#00FF00")
            key_bgr = (key_rgb[2], key_rgb[1], key_rgb[0])
            live = np.empty((H, W, 3), dtype=np.uint8)
            live[:] = key_bgr
            preview = self._checker_bg(W, H).copy()
            if x1 > x0 and y1 > y0:
                roi4 = frame4[y0:y1, x0:x1]
                a = roi4[:, :, 3:4].astype(np.float32) / 255.0
                rgb = roi4[:, :, :3].astype(np.float32)
                key = np.array(key_bgr, np.float32)
                live[y0:y1, x0:x1] = np.clip(rgb * a + key * (1.0 - a), 0, 255).astype(np.uint8)
                chk = preview[y0:y1, x0:x1].astype(np.float32)
                preview[y0:y1, x0:x1] = np.clip(rgb * a + chk * (1.0 - a), 0, 255).astype(np.uint8)
            self._render_preview = preview
            self._render_alpha = frame4
            if (W, H) != (W_out, H_out):
                # Upscale to 1080p (same render-at-720p strategy as studio mode).
                live = cv2.resize(live, (W_out, H_out), interpolation=cv2.INTER_LINEAR)
                self._render_preview = cv2.resize(preview, (W_out, H_out), interpolation=cv2.INTER_LINEAR)
                out4 = cv2.resize(frame4, (W_out, H_out), interpolation=cv2.INTER_LINEAR)
                self._render_alpha = out4
            return live

        # overlays (studio mode only)
        if st.get("overlay_enabled", True):
            static, strip, tx, ty, fade = self.overlay.layers_for(W, H, st, anchor_x)
            for lx, ly, layer in static:
                blit(frame, layer, lx, ly)
            # scrolling ticker strip (centred vertically inside the bottom bar)
            x0s = tx
            view_w = W - x0s - int(26 * k)
            bar_h = fade["h"]
            strip_y = ty + (bar_h - strip["h"]) // 2
            if view_w > 10:
                loop = strip["loop"]
                shift = int(now * 56 * k) % loop
                idx = (np.arange(view_w) + shift) % loop
                rgb = strip["bgr"][:, idx]       # (sh, view_w, 3)
                aa = strip["a"][:, idx]          # (sh, view_w, 1)
                sh = strip["h"]
                yy0 = max(0, strip_y)
                yy1 = min(H, strip_y + sh)
                xx1 = min(W, x0s + view_w)
                vh, vw = yy1 - yy0, xx1 - x0s
                if vh > 0 and vw > 0:
                    sr0 = yy0 - strip_y
                    rr = rgb[sr0:sr0 + vh, :vw]
                    ra = aa[sr0:sr0 + vh, :vw]
                    roi = frame[yy0:yy1, x0s:x0s + vw].astype(np.float32)
                    frame[yy0:yy1, x0s:x0s + vw] = np.clip(roi * (1 - ra) + rr * ra, 0, 255).astype(np.uint8)
            blit(frame, fade, W - fade["w"], ty)
        if st.get("danmaku_overlay", True):
            frame = self._draw_danmaku(frame, W, H, now)
        if (W, H) != (W_out, H_out):
            frame = cv2.resize(frame, (W_out, H_out), interpolation=cv2.INTER_LANCZOS4)
        return frame

    def run(self):
        target_fps = 30.0
        period = 1.0 / target_fps
        next_t = time.perf_counter()
        last_jpeg_t = 0.0
        while not self._stop.is_set():
            t0 = time.perf_counter()
            now = time.time()
            try:
                frame = self.render_frame(now)
            except Exception as e:  # keep the preview alive on transient errors
                self.last_error = repr(e)
                import traceback
                traceback.print_exc()
                time.sleep(0.2)
                continue
            self.frame_count += 1
            preview_frame = self._render_preview if self._render_preview is not None else frame
            alpha_frame = self._render_alpha
            with self.frame_lock:
                self.frame = frame
                self.alpha_frame = alpha_frame  # freshly allocated each frame, never mutated afterwards
            # camera send
            self.camera.send(frame)
            # preview jpeg (+ separate live jpeg, differs only in transparent/绿幕 mode)
            if t0 - last_jpeg_t >= 0.035 or self.camera.active:
                ok, buf = cv2.imencode(".jpg", preview_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    data = buf.tobytes()
                    if preview_frame is frame:
                        live_data = data
                    else:
                        ok2, buf2 = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        live_data = buf2.tobytes() if ok2 else data
                    with self.cond:
                        self.preview_jpeg = data
                        self.live_jpeg = live_data
                        self.preview_seq += 1
                        self.cond.notify_all()
                    last_jpeg_t = t0
            # measured fps
            self._fps_window.append(t0)
            cutoff = t0 - 1.0
            while self._fps_window and self._fps_window[0] < cutoff:
                self._fps_window.pop(0)
            self.fps_measured = float(len(self._fps_window))
            self.render_ms = (time.perf_counter() - t0) * 1000.0
            next_t += period
            sleep = next_t - time.perf_counter()
            if sleep < -period * 2:
                next_t = time.perf_counter()
                sleep = 0
            if sleep > 0:
                time.sleep(sleep)
        self._stop.set()

    def wait_preview(self, last_seq: int, timeout: float = 2.0, live: bool = False):
        with self.cond:
            if self.preview_seq == last_seq:
                self.cond.wait(timeout)
            data = self.live_jpeg if live else self.preview_jpeg
            if not data:
                data = self.preview_jpeg
            return data, self.preview_seq