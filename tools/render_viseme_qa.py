# -*- coding: utf-8 -*-
"""Offline viseme QA sheet (v1.6.0): render mouth shapes from the sprite
renderer without a server, so round/wide/close shapes can be eyeballed.

Usage: python tools/render_viseme_qa.py [output.png]
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core import assets
from core.renderer import AvatarPack
from core.textdrive import viseme_for

CASES = [
    ("闭唇 b/p/m", viseme_for("b", "a") | {"open": 0.0}),
    ("a 大张口", viseme_for("", "a")),
    ("o 圆唇 round=0.5", {"open": 0.30, "round": 0.5, "wide": 0.0, "close": 0.0, "teeth": 0.0}),
    ("u 小圆口", viseme_for("", "u")),
    ("i 扁唇", viseme_for("", "i")),
    ("f 唇齿", viseme_for("f", "a") | {"open": 0.22}),
]


def main(out_path=None):
    meta = assets.get_avatar_meta("zhixia")
    pack = AvatarPack(meta)
    tiles = []
    for label, vis in CASES:
        vis = dict(vis)
        vis.setdefault("width", 1.0)
        frame = pack.compose(vis, 0.0)
        cx, cy = int(pack.mx), int(pack.my)
        crop = frame[max(0, cy - 150):cy + 190, max(0, cx - 210):cx + 210, :3]
        img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        bar = Image.new("RGB", (img.width, 40), (13, 92, 84))
        d = ImageDraw.Draw(bar)
        font = None
        for cand in (assets.font_path("bold"),
                     "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
                     r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf"):
            try:
                font = ImageFont.truetype(cand, 22)
                break
            except Exception:
                continue
        if font is None:
            font = ImageFont.load_default()
        d.text((14, 7), label, font=font, fill=(255, 255, 255))
        tile = Image.new("RGB", (img.width, img.height + 40))
        tile.paste(img, (0, 0))
        tile.paste(bar, (0, img.height))
        tiles.append(tile)
        print(label, "mouth_width_px=", round(pack.mouth_width_px(vis), 1))
    w, h = tiles[0].size
    sheet = Image.new("RGB", (w * 3, h * 2), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % 3) * w, (i // 3) * h))
    out_path = out_path or os.path.join(assets.RUNTIME, "qa", "viseme_qa_v1.6.0.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sheet.save(out_path)
    print("saved", out_path)
    return out_path


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
