# -*- coding: utf-8 -*-
"""Build avatar sprite layers from raw chroma-keyed generated frames.

Input : assets/raw/{id}_{base,half,open,blink}.png (bright green background)
Output: assets/avatars/{id}/{base,half,open,blink}.png (RGBA), mask_*.png (L), meta.json
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "assets", "raw")
OUT = os.path.join(ROOT, "assets", "avatars")
MODEL = os.path.join(ROOT, "assets", "models", "face_detection_yunet_2023mar.onnx")

SPRITE_H = 1200

CHARS = [
    {
        "id": "zhixia",
        "name": "林知夏",
        "role": "知性女主播",
        "tag": "商务讲解 · 品牌口播",
        "desc": "米白西装，亲和稳重，适合企业介绍、产品讲解与品牌直播间。",
        "accent": "#E0A36C",
        "scale": 1.0,
        "x": 0.655,
    },
    {
        "id": "qiming",
        "name": "陈启明",
        "role": "商务男主播",
        "tag": "政企方案 · 专业测评",
        "desc": "深蓝西装，沉稳专业，适合政企方案、家具测评与干货分享。",
        "accent": "#4F8EF7",
        "scale": 1.0,
        "x": 0.655,
    },
    {
        "id": "xiaodi",
        "name": "小迪",
        "role": "活力带货主播",
        "tag": "电商带货 · 活动专场",
        "desc": "浅蓝西装高马尾，元气灵动，适合促销专场与带货直播。",
        "accent": "#6EC7F2",
        "scale": 0.98,
        "x": 0.665,
    },
]


def chroma_key(bgr: np.ndarray) -> np.ndarray:
    """Return RGBA uint8 with the bright green backdrop removed & despilled."""
    rgb = bgr[:, :, ::-1].astype(np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    # Estimate key colour from corners.
    corners = np.concatenate([bgr[:40, :40].reshape(-1, 3), bgr[:40, -40:].reshape(-1, 3),
                              bgr[-40:, :40].reshape(-1, 3), bgr[-40:, -40:].reshape(-1, 3)])
    key = np.median(corners[:, ::-1], axis=0).astype(np.float32)
    kr, kg, kb = key
    # Green dominance is the strongest cue; also require proximity to key hue.
    excess = g - np.maximum(r, b)
    key_excess = kg - max(kr, kb)
    low = 18.0
    high = max(45.0, key_excess * 0.62)
    alpha = np.clip((high - excess) / (high - low), 0.0, 1.0)
    # Distance from key colour protects light greens inside the subject (rare).
    dist = np.linalg.norm(rgb - key, axis=2)
    alpha *= np.clip((dist - 25.0) / 45.0, 0.0, 1.0)
    # Clean up: keep largest connected component, fill small holes.
    m = (alpha > 0.35).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        body = (lab == keep).astype(np.uint8)
        # Fill holes: flood fill outside, inverse.
        h, w = body.shape
        ff = body.copy()
        mask = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(ff, mask, (0, 0), 2)
        filled = np.where(ff == 0, 1, body).astype(np.uint8)
        filled = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        alpha *= cv2.GaussianBlur(filled.astype(np.float32), (0, 0), 0.8)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6)
    # Despill green on kept pixels, strongest near the edge.
    spill = np.maximum(excess, 0.0)
    g2 = g - spill * (0.92 - 0.35 * alpha)
    # Also tame the yellow-green halo on semi-transparent edges.
    rbmax = np.maximum(r, b)
    g2 = np.minimum(g2, rbmax + 10.0 * (1.0 - alpha))
    # NOTE: returned as BGRA to match OpenCV image conventions in the rest of the pipeline.
    out = np.dstack([np.clip(b, 0, 255), np.clip(g2, 0, 255), np.clip(r, 0, 255), alpha * 255.0])
    return out.astype(np.uint8)


def to_gray(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def detect_face(det, bgr):
    h, w = bgr.shape[:2]
    s = 640.0 / w
    small = cv2.resize(bgr, (640, int(round(h * s))), interpolation=cv2.INTER_AREA)
    det.setInputSize((small.shape[1], small.shape[0]))
    _, faces = det.detect(small)
    if faces is None or len(faces) == 0:
        return None
    fc = max(faces, key=lambda f: float(f[-1]))
    bbox = (fc[:4] / s).astype(np.float32)
    lm = (fc[4:14].reshape(5, 2) / s).astype(np.float32)
    return bbox, lm, float(fc[-1])


def align_variant(base_bgr, var_bgr, bbox, kind="half"):
    """Find affine warp W so that variant(W * base_xy) ~= base.

    Mouth variants are aligned on the rigid upper face (eyes, brows, nose).
    Blink variants are aligned on the nose/mouth band, because the eye region
    itself changes and would otherwise bias the registration.
    """
    h, w = base_bgr.shape[:2]
    x, y, bw, bh = bbox
    if kind == "blink":
        x0 = int(max(0, x + 0.10 * bw)); x1 = int(min(w, x + 0.90 * bw))
        y0 = int(max(0, y + 0.54 * bh)); y1 = int(min(h, y + 0.72 * bh))
        scale = 1.0
        motion = cv2.MOTION_TRANSLATION
    else:
        x0 = int(max(0, x - 0.06 * bw)); x1 = int(min(w, x + 1.06 * bw))
        y0 = int(max(0, y - 0.02 * bh)); y1 = int(min(h, y + 0.64 * bh))
        scale = 0.5
        motion = cv2.MOTION_AFFINE
    t = cv2.resize(to_gray(base_bgr)[y0:y1, x0:x1], None, fx=scale, fy=scale)
    i = cv2.resize(to_gray(var_bgr)[y0:y1, x0:x1], None, fx=scale, fy=scale)
    t = cv2.GaussianBlur(t, (0, 0), 1.2)
    i = cv2.GaussianBlur(i, (0, 0), 1.2)
    W = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-5)
    try:
        cv2.findTransformECC(t, i, W, motion, crit, None, 5)
    except cv2.error as e:
        print("  ECC failed, fallback to identity:", str(e)[:80])
        W = np.eye(2, 3, dtype=np.float32)
    T = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]], np.float32)
    S = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], np.float32)
    W3 = np.vstack([W, [0, 0, 1]]).astype(np.float32)
    M = np.linalg.inv(S) @ np.linalg.inv(T) @ W3 @ T @ S
    return M[:2].astype(np.float32)


def soft_rect_mask(shape, rect, sigma):
    h, w = shape
    x0, y0, x1, y1 = rect
    m = np.zeros((h, w), np.float32)
    m[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = 1.0
    m = cv2.GaussianBlur(m, (0, 0), sigma)
    return m


def diff_bbox(base_bgr, var_bgr, region, thresh=22.0):
    rx0, ry0, rx1, ry1 = [int(v) for v in region]
    a = base_bgr[ry0:ry1, rx0:rx1].astype(np.float32)
    b = var_bgr[ry0:ry1, rx0:rx1].astype(np.float32)
    d = np.abs(a - b).max(axis=2)
    d = cv2.GaussianBlur(d, (0, 0), 1.2)
    m = (d > thresh).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.where(m > 0)
    if len(xs) < 20:
        raise RuntimeError("variant differs too little from base")
    # Robust percentile bbox to ignore stray edge pixels.
    bx0, bx1 = np.percentile(xs, [0.5, 99.5])
    by0, by1 = np.percentile(ys, [0.5, 99.5])
    return int(rx0 + bx0), int(ry0 + by0), int(rx0 + bx1), int(ry0 + by1)


def build_one(det, spec):
    cid = spec["id"]
    print("==", cid)
    base_bgr = cv2.imread(os.path.join(RAW, f"{cid}_base.png"))
    if base_bgr is None:
        raise FileNotFoundError(cid)
    h, w = base_bgr.shape[:2]
    face = detect_face(det, base_bgr)
    if face is None:
        raise RuntimeError(f"no face in {cid}")
    bbox, lm, score = face
    bx, by, bw, bh = bbox
    print("  face", np.round(bbox, 1).tolist(), "score", round(score, 3))

    base_rgba = chroma_key(base_bgr)

    # ---- build variant layers in base frame ----
    layers = {}
    mouth_region = (int(bx + 0.22 * bw), int(by + 0.62 * bh), int(bx + 0.78 * bw), int(by + 1.10 * bh))
    eye_region = (int(bx + 0.10 * bw), int(by + 0.22 * bh), int(bx + 0.90 * bw), int(by + 0.54 * bh))

    for kind in ("half", "open", "blink"):
        v_bgr = cv2.imread(os.path.join(RAW, f"{cid}_{kind}.png"))
        v_rgba = chroma_key(v_bgr)
        M = align_variant(base_bgr, v_bgr, bbox, kind)
        print(f"  {kind} align:", np.round(M, 3).tolist())
        v_aligned = cv2.warpAffine(v_rgba, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        v_rgb = v_aligned[:, :, :3].astype(np.float32)
        b_rgb = base_bgr.astype(np.float32)
        if kind == "blink":
            x0, y0, x1, y1 = diff_bbox(base_bgr, v_aligned[:, :, :3], eye_region, thresh=24.0)
            pad_x, pad_y, sigma = 24, 16, 7.5
        else:
            x0, y0, x1, y1 = diff_bbox(base_bgr, v_aligned[:, :, :3], mouth_region, thresh=26.0)
            pad_x, pad_y, sigma = 24, 32 if kind == "open" else 24, 10.0
        rect = (x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y)
        # Mean colour shift computed inside the core diff bbox.
        core = (slice(max(0, y0), y1), slice(max(0, x0), x1))
        shift = (b_rgb[core] - v_rgb[core]).reshape(-1, 3).mean(axis=0)
        v_rgb = np.clip(v_rgb + np.clip(shift, -18, 18), 0, 255)
        mask = soft_rect_mask((h, w), rect, sigma)
        layers[kind] = {"rgba": np.dstack([v_rgb, v_aligned[:, :, 3]]).astype(np.uint8), "mask": mask,
                        "rect": rect}

    # ---- crop base content and rescale all layers consistently ----
    alpha = base_rgba[:, :, 3]
    ys, xs = np.where(alpha > 12)
    cx0, cx1, cy0, cy1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    # pad left/right/top slightly for safety, keep bottom at character edge
    pad = 6
    cx0 = max(0, cx0 - pad); cx1 = min(w, cx1 + pad); cy0 = max(0, cy0 - pad); cy1 = min(h, cy1 + pad)
    cw, ch = cx1 - cx0, cy1 - cy0
    s = SPRITE_H / float(ch)
    sw, sh = int(round(cw * s)), SPRITE_H

    def crop_resize(img, interp=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC):
        c = img[cy0:cy1, cx0:cx1]
        return cv2.resize(c, (sw, sh), interpolation=interp)

    out_dir = os.path.join(OUT, cid)
    os.makedirs(out_dir, exist_ok=True)
    base_s = crop_resize(base_rgba)
    cv2.imwrite(os.path.join(out_dir, "base.png"), base_s)
    for kind, layer in layers.items():
        v_s = crop_resize(layer["rgba"])
        m_s = cv2.resize(layer["mask"], (sw, sh), interpolation=cv2.INTER_AREA)
        m_s = np.clip(m_s * 255.0, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, f"{kind}.png"), v_s)
        cv2.imwrite(os.path.join(out_dir, f"mask_{kind}.png"), m_s)
        print(f"  {kind} rect={layer['rect']} -> sprite mask coverage {float((m_s > 16).mean()):.3f}")

    # Normalised metadata (relative to sprite box)
    def norm(x, y):
        return [round(float((x - cx0) * s / sw), 4), round(float((y - cy0) * s / sh), 4)]

    meta = {
        "id": cid,
        "name": spec["name"],
        "role": spec["role"],
        "tag": spec["tag"],
        "desc": spec["desc"],
        "accent": spec["accent"],
        "scale": spec["scale"],
        "x": spec["x"],
        "sprite": [sw, sh],
        "face": [round(float(bw * s / sw), 4), round(float(bh * s / sh), 4)],
        "mouth_center": norm(bx + 0.5 * bw, by + 0.80 * bh),
        "eye_center": norm(bx + 0.5 * bw, by + 0.40 * bh),
        "custom": False,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("  sprite", sw, "x", sh, "crop", (cx0, cy0, cx1, cy1))

    # contact sheet for visual QA (base / half / open / blink)
    tiles = [base_s]
    for kind in ("half", "open", "blink"):
        comp = base_s.copy()
        m = np.clip(cv2.resize(layers[kind]["mask"], (sw, sh))[..., None], 0, 1)
        v_s = crop_resize(layers[kind]["rgba"])
        comp[:, :, :3] = (comp[:, :, :3] * (1 - m) + v_s[:, :, :3] * m).astype(np.uint8)
        tiles.append(comp)
    sheet = np.hstack(tiles)
    # composite on neutral warm gray for QA
    bg = np.full_like(sheet[:, :, :3], (58, 62, 70))
    a = sheet[:, :, 3:4].astype(np.float32) / 255.0
    qa = (bg * (1 - a) + sheet[:, :, :3] * a).astype(np.uint8)
    os.makedirs(os.path.join(ROOT, "runtime", "qa"), exist_ok=True)
    cv2.imwrite(os.path.join(ROOT, "runtime", "qa", f"{cid}_layers.jpg"), cv2.resize(qa, None, fx=0.42, fy=0.42))


def main():
    os.makedirs(OUT, exist_ok=True)
    det = cv2.FaceDetectorYN.create(MODEL, "", (320, 320), 0.6, 0.3, 5000)
    only = sys.argv[1:] or None
    for spec in CHARS:
        if only and spec["id"] not in only:
            continue
        build_one(det, spec)
    print("done")


if __name__ == "__main__":
    main()