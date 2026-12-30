# -*- coding: utf-8 -*-
"""Create a short demo 'presenter' clip from avatar layers, used to test video-driven mode."""
import math
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cv2
import numpy as np

from core import assets
from core.renderer import AvatarPack

SAMPLES = os.path.join(ROOT, "samples")
os.makedirs(SAMPLES, exist_ok=True)
TMP = os.path.join(assets.RUNTIME, "demo_frames")
os.makedirs(TMP, exist_ok=True)

W, H, FPS, DUR = 960, 540, 15, 12
N = FPS * DUR


def make_backdrop():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx, ny = xx / W, yy / H
    top = np.array([196, 208, 214], np.float32)  # BGR warm grey-blue
    bot = np.array([120, 132, 140], np.float32)
    g = ny[..., None]
    img = top * (1 - g) + bot * g
    r = ((nx - 0.5) ** 2 + (ny - 0.45) ** 2) ** 0.5
    img *= (1 - 0.22 * r)[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    pack = AvatarPack(assets.get_avatar_meta("zhixia"))
    bg = make_backdrop()
    for i in range(N):
        t = i / FPS
        # speech-like bursts
        seg = t % 1.35
        talking = 0.12 < seg < 1.18
        env = 0.0
        if talking:
            env = 0.55 + 0.45 * abs(math.sin(t * 8.3) * math.sin(t * 3.1 + 0.4))
            env = min(1.0, env)
        mouth = env
        blink = 1.0 if (t % 3.7) < 0.14 else 0.0
        sprite = pack.compose(mouth, blink)
        frame = bg.copy()
        # place the avatar on the right side, with a gentle pan + bob
        scale = 0.50  # sprite 1200 -> 600 px tall
        disp_h = pack.h * scale
        disp_w = pack.w * scale
        cx = W * 0.62 + 26 * math.sin(t * 0.75)
        bottom = H + 26 + 8 * math.sin(t * 1.3)
        M = np.array([[scale, 0, cx - disp_w / 2], [0, scale, bottom - disp_h]], np.float32)
        warped = cv2.warpAffine(sprite, M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        a = warped[:, :, 3:4].astype(np.float32) / 255.0
        frame = (frame * (1 - a) + warped[:, :, :3] * a).astype(np.uint8)
        cv2.imwrite(os.path.join(TMP, f"f{i:04d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])

    out = os.path.join(SAMPLES, "demo_driver.mp4")
    ff = "ffmpeg"
    cmd = [ff, "-hide_banner", "-loglevel", "error", "-y", "-framerate", str(FPS),
           "-i", os.path.join(TMP, "f%04d.jpg"), "-c:v", "libx264", "-preset", "medium", "-crf", "21",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
    r = subprocess.run(cmd, capture_output=True, timeout=180)
    print("ffmpeg rc", r.returncode, (r.stderr or b"").decode("utf-8", "ignore")[:200])
    print("video:", out, os.path.getsize(out) if os.path.exists(out) else 0)


if __name__ == "__main__":
    main()