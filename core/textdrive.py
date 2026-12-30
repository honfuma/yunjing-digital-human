# -*- coding: utf-8 -*-
"""Text-driven lip sync + product/script matching core (v1.6.0 multi-dim viseme).

Pure logic (numpy only), unit-testable without sound card/OpenCV/pypinyin.

The mouth is driven by the text being spoken, not the audio envelope:
edge-tts WordBoundary marks give a span per word, split into per-character
units; each character maps via pinyin initial/final to a mouth target
(openness + bilabial closure); punctuation/gaps are silence units.
Mouth curve, subtitle highlight and current character all read the same
timeline at the same master-clock position (audible position + offset),
so the character the mouth forms is the character highlighted.
Audio only provides voice + playback-position clock.
Without word marks (offline SAPI) an estimated timeline is spread over
the audio duration (estimated=True), still text-driven.
"""
from __future__ import annotations

import numpy as np

try:
    from pypinyin import lazy_pinyin, Style as _PinStyle
except Exception:
    lazy_pinyin = None
    _PinStyle = None

CURVE_RATE_HZ = 100.0
PUNCT = set("，。！？；：、,.!?;:…—·「」『』《》〈〉()（）[]{}<>\"'“”‘’~～")
_BILABIAL = {"b", "p", "m"}
_LABIODENTAL = {"f"}
_WIDE = {"a", "ia", "ua", "ao", "iao", "ang", "iang", "uang", "an", "ian", "uan", "van", "ai", "uai"}
_ROUND = {"o", "uo", "ou", "ong", "iong"}
_MID = {"e", "er", "ei", "en", "eng", "ue", "ui", "uei"}
_THIN = {"i", "in", "ing", "iu", "ie"}
_PUCKER = {"u", "un", "v", "vn", "ve"}

_FALLBACK = {}
for _chars, _ini, _fin in [
    ("爸爸吧把八巴", "b", "a"), ("包宝抱保饱报", "b", "ao"), ("买卖麦", "m", "ai"),
    ("妈妈马骂", "m", "a"), ("们门", "m", "en"), ("慢满", "m", "an"), ("面", "m", "ian"),
    ("朋友碰", "p", "eng"), ("品", "p", "in"), ("拍排", "p", "ai"), ("品牌", "p", "in"),
    ("安排", "p", "ai"), ("保障", "b", "ao"), ("发法", "f", "a"), ("放房", "f", "ang"),
    ("非费", "f", "ei"), ("分份", "f", "en"), ("大家", "", "a"), ("好", "", "ao"),
]:
    for _c in _chars:
        _FALLBACK.setdefault(_c, (_ini, _fin))


def _is_cjk(ch):
    return "\u4e00" <= ch <= "\u9fff"


def char_pinyin(ch):
    if not _is_cjk(ch):
        return "", ""
    if lazy_pinyin is not None and _PinStyle is not None:
        try:
            ini = lazy_pinyin(ch, style=_PinStyle.INITIALS, strict=False)[0]
            fin = lazy_pinyin(ch, style=_PinStyle.FINALS, strict=False)[0]
            return ini or "", fin or ""
        except Exception:
            pass
    return _FALLBACK.get(ch, ("", ""))


def vowel_openness(final):
    f = (final or "").lower()
    if f in _WIDE:
        return 0.95
    if f in _ROUND:
        return 0.80
    if f in _MID:
        return 0.60
    if f in _THIN:
        return 0.38
    if f in _PUCKER:
        return 0.45
    if not f:
        return 0.55
    return {"a": 0.95, "o": 0.80, "e": 0.60, "i": 0.38, "u": 0.45, "v": 0.45}.get(f[0], 0.55)


# Multi-dimensional viseme targets (v1.6.0).  A single openness value made
# round-lip vowels (o/u/ü) render as a half-open "a" mouth, because the
# sprite blend could only change how open the mouth was, never its width.
# Each final now maps to open/round/wide (+teeth for f); the renderer warps
# the mouth corners inward for round, outward/flat for wide.
# Open values are deliberately converged: normal speech rarely reaches the
# sprite's full "open" pose, so a/ang peak around 0.62-0.72, not 0.95.
_VISEME_TABLE = [
    ({"a", "ia", "ua"},            (0.72, 0.00, 0.25)),
    ({"ang", "iang", "uang"},      (0.62, 0.05, 0.20)),
    ({"an", "ian", "uan", "van"},  (0.58, 0.05, 0.25)),
    ({"ao", "iao"},                (0.52, 0.50, 0.05)),
    ({"ai", "uai"},                (0.54, 0.00, 0.45)),
    ({"o", "uo"},                  (0.40, 0.85, 0.00)),
    ({"ou"},                       (0.36, 0.90, 0.00)),
    ({"ong", "iong"},              (0.36, 0.80, 0.00)),
    ({"e"},                        (0.42, 0.00, 0.35)),
    ({"er", "ei", "en", "eng"},    (0.36, 0.00, 0.40)),
    ({"i", "in", "ing", "ie"},     (0.24, 0.00, 0.85)),
    ({"iu"},                       (0.28, 0.45, 0.35)),
    ({"u", "un"},                  (0.30, 1.00, 0.00)),
    ({"v", "vn", "ve"},            (0.26, 0.95, 0.00)),
    ({"ui", "uei", "ue"},          (0.30, 0.60, 0.20)),
]


def viseme_for(initial, final):
    """(open, round, wide, close, teeth) target for one syllable."""
    ini = (initial or "").lower()
    fin = (final or "").lower()
    close = 1.0 if ini in _BILABIAL else 0.0
    teeth = 1.0 if ini in _LABIODENTAL else 0.0
    for finals, (op, rd, wd) in _VISEME_TABLE:
        if fin in finals:
            return {"open": op, "round": rd, "wide": wd, "close": close, "teeth": teeth}
    op = min(0.55, vowel_openness(fin) * 0.75)
    return {"open": round(op, 3), "round": 0.0, "wide": 0.15, "close": close, "teeth": teeth}


def _unit_for(ch, start, end, index):
    if ch in PUNCT or ch.isspace():
        return {"ch": ch, "start": round(start, 4), "end": round(end, 4),
                "index": index, "openness": 0.0, "closure": 0.0, "kind": "pause",
                "viseme": {"open": 0.0, "round": 0.0, "wide": 0.0, "close": 0.0, "teeth": 0.0}}
    ini, fin = char_pinyin(ch)
    vis = viseme_for(ini, fin)
    closure = 1.0 if ini in _BILABIAL else (0.7 if ini in _LABIODENTAL else 0.0)
    return {"ch": ch, "start": round(start, 4), "end": round(end, 4),
            "index": index, "openness": round(vis["open"], 3),
            "closure": closure, "initial": ini, "final": fin, "kind": "char",
            "viseme": vis}


def _split_word(word):
    parts, buf = [], ""
    for ch in word:
        if _is_cjk(ch) or ch in PUNCT:
            if buf:
                parts.append(buf)
                buf = ""
            parts.append(ch)
        elif ch.isalnum():
            buf += ch
        else:
            if buf:
                parts.append(buf)
                buf = ""
            if not ch.isspace():
                parts.append(ch)
    if buf:
        parts.append(buf)
    return parts


def build_text_timeline(text, marks, duration):
    """Per-character timeline aligned to text. Returns dict with units:
    {ch,start,end,index,openness,closure,kind:char|pause}, estimated flag."""
    text = text or ""
    duration = max(0.0, float(duration or 0.0))
    marks = [m for m in (marks or []) if str(m.get("w", "")).strip()]
    if not text:
        return {"text": text, "units": [], "estimated": not marks, "duration": duration}
    if not marks:
        return _estimated_timeline(text, duration)
    units = []
    cursor = 0
    prev_end = 0.0
    for m in marks:
        word = str(m.get("w", "")).strip()
        t0 = max(0.0, float(m.get("t", 0.0) or 0.0))
        d = max(0.05, float(m.get("d", 0.0) or 0.0))
        t1 = t0 + d
        pos = text.find(word, cursor)
        if pos < 0:
            core = "".join(c for c in word if _is_cjk(c) or c.isalnum())
            pos = text.find(core, cursor) if core else -1
            if pos >= 0:
                word = core
        if pos < 0:
            continue
        if pos > cursor:
            gap = text[cursor:pos]
            g0, g1 = prev_end, max(prev_end, t0)
            step = (g1 - g0) / len(gap)
            for i, ch in enumerate(gap):
                units.append(_unit_for(ch, g0 + i * step, g0 + (i + 1) * step, cursor + i))
        parts = _split_word(word)
        weights = [1.0 if (len(p) == 1 and _is_cjk(p)) else
                   (0.45 if p in PUNCT else max(0.9, len(p) * 0.30)) for p in parts]
        tot = max(0.001, sum(weights))
        cur, offset = t0, pos
        for p, wt in zip(parts, weights):
            seg = d * wt / tot
            if len(p) == 1:
                units.append(_unit_for(p, cur, cur + seg, offset))
            else:
                u = _unit_for(p[0], cur, cur + seg, offset)
                u["ch"] = p
                u["openness"] = 0.42
                units.append(u)
            cur += seg
            offset += len(p)
        cursor = pos + len(word)
        prev_end = t1
    if cursor < len(text):
        tail = text[cursor:]
        end = max(prev_end, duration)
        step = (end - prev_end) / len(tail)
        for i, ch in enumerate(tail):
            units.append(_unit_for(ch, prev_end + i * step,
                                   prev_end + (i + 1) * step, cursor + i))
    units.sort(key=lambda u: (u["start"], u["index"]))
    return {"text": text, "units": units, "estimated": False, "duration": duration}


def _estimated_timeline(text, duration):
    weights = []
    for ch in text:
        if ch in PUNCT:
            weights.append(0.9 if ch in "。！？.!?" else 0.5)
        elif ch.isspace():
            weights.append(0.3)
        elif _is_cjk(ch):
            weights.append(1.0)
        else:
            weights.append(0.45)
    tot = max(0.001, sum(weights))
    head = min(0.15, duration * 0.04)
    span = max(0.1, duration - head * 1.5)
    units, cur = [], head
    for i, (ch, wt) in enumerate(zip(text, weights)):
        seg = span * wt / tot
        units.append(_unit_for(ch, cur, cur + seg, i))
        cur += seg
    return {"text": text, "units": units, "estimated": True, "duration": duration}


def timeline_viseme_curves(timeline, env_len):
    """100 Hz multi-dim curves {open, round, wide, close, teeth, gate}.

    Coarticulation: round/wide are smoothed over ~50 ms so the lips start
    rounding before a round vowel and release after it, instead of snapping.
    Bilabial closure starts ~30 ms early; punctuation/pauses close fully.
    """
    keys = ("open", "round", "wide", "close", "teeth", "gate")
    curves = {k: np.zeros(env_len, dtype=np.float32) for k in keys}
    for u in timeline.get("units", []):
        i0 = max(0, int(round(u["start"] * CURVE_RATE_HZ)))
        i1 = min(env_len, max(i0 + 1, int(round(u["end"] * CURVE_RATE_HZ))))
        if i0 >= env_len or u["kind"] != "char":
            continue
        seg = max(1, i1 - i0)
        vis = u.get("viseme") or viseme_for(u.get("initial", ""), u.get("final", ""))
        ini, fin = u.get("initial", ""), u.get("final", "")
        for k in range(i0, i1):
            frac = (k - i0) / float(seg)
            op, rd, wd = float(vis["open"]), float(vis["round"]), float(vis["wide"])
            if frac < 0.18 and ini:
                # onset: bilabials shut, f touches teeth, others start smaller
                op *= 0.05 if ini in _BILABIAL else (0.45 if ini in _LABIODENTAL else 0.62)
                rd *= 0.55
            elif frac > 0.86 and fin and fin[-1] in ("n", "g"):
                op *= 0.62
            curves["open"][k] = op
            curves["round"][k] = rd
            curves["wide"][k] = wd
            curves["teeth"][k] = float(vis.get("teeth", 0.0)) if frac < 0.55 else float(vis.get("teeth", 0.0)) * 0.4
            curves["gate"][k] = 1.0
        if float(u.get("closure", 0.0)) > 0:
            strength = float(u["closure"])
            c0 = max(0, i0 - 3)
            c1 = min(env_len, i0 + max(2, int(round(seg * 0.35))))
            for k in range(c0, c1):
                if k < i0:
                    w = (k - c0 + 1) / float(max(1, i0 - c0))
                else:
                    w = 1.0 - 0.6 * ((k - i0) / float(max(1, c1 - i0)))
                curves["close"][k] = max(curves["close"][k], strength * min(1.0, w))
                if k >= i0:
                    curves["open"][k] = min(curves["open"][k], 0.08)
                    curves["round"][k] *= 0.4
                    curves["wide"][k] *= 0.4
    if env_len >= 3:
        light = np.array([0.2, 0.6, 0.2], np.float32)
        wide_k = np.array([0.12, 0.24, 0.28, 0.24, 0.12], np.float32)
        curves["open"] = np.convolve(curves["open"], light, mode="same")
        curves["open"] = np.where(curves["close"] > 0.5,
                                   np.minimum(curves["open"], 0.06), curves["open"])
        for k in ("round", "wide"):
            curves[k] = np.convolve(curves[k], wide_k, mode="same")
        curves["teeth"] = np.convolve(curves["teeth"], light, mode="same")
        curves["gate"] = np.convolve(curves["gate"], np.array([0.25, 0.5, 0.25], np.float32), mode="same")
    return {k: np.clip(v, 0, 1).astype(np.float32) for k, v in curves.items()}


def timeline_curves(timeline, env_len):
    """Back-compat (openness, closure, gate) view of the viseme curves."""
    c = timeline_viseme_curves(timeline, env_len)
    return c["open"], c["close"], c["gate"]


def unit_at(timeline, t):
    """Unit covering time t (same lookup the mouth curve uses)."""
    units = timeline.get("units", [])
    lo, hi, found = 0, len(units) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        u = units[mid]
        if t < u["start"]:
            hi = mid - 1
        elif t >= u["end"]:
            found = u
            lo = mid + 1
        else:
            return u
    if found is not None and t - found["end"] < 0.05:
        return found
    return None


def text_mouth_target(openness, closure, gate, settings):
    """Mouth target from text alone; close_threshold thresholds text openness."""
    thr = float(settings.get("close_threshold", 0.06))
    if gate <= 0.02 or openness <= thr:
        return 0.0
    target = float(openness) * float(gate)
    if closure > 0.5:
        target = min(target, 0.03)
    elif closure > 0.05:
        target *= (1.0 - 0.85 * float(closure))
    amp = float(settings.get("amplitude", 1.0))
    return float(max(0.0, min(1.0, target * amp)))


def text_viseme_target(vis, gate, settings):
    """Multi-dim mouth target from text alone, applying user settings.

    ``vis`` is {open, round, wide, close, teeth} sampled from the curves.
    Amplitude scales opening (capped so normal speech stays converged),
    round_strength scales rounding, mouth_width is passed to the renderer.
    """
    thr = float(settings.get("close_threshold", 0.06))
    out = {"open": 0.0, "round": 0.0, "wide": 0.0, "close": 0.0, "teeth": 0.0,
           "width": float(settings.get("mouth_width", 1.0))}
    if gate <= 0.02:
        return out
    op = float(vis.get("open", 0.0))
    close = float(vis.get("close", 0.0))
    if op <= thr and close <= 0.05:
        return out
    amp = float(settings.get("amplitude", 1.0))
    op = min(0.88, op * amp) * float(gate)
    if close > 0.5:
        op = min(op, 0.03)
    elif close > 0.05:
        op *= (1.0 - 0.85 * close)
    out["open"] = float(max(0.0, op))
    out["round"] = float(max(0.0, min(1.0, float(vis.get("round", 0.0))
                                       * float(settings.get("round_strength", 1.0)) * gate)))
    out["wide"] = float(max(0.0, min(1.0, float(vis.get("wide", 0.0)) * gate)))
    out["close"] = float(max(0.0, min(1.0, close)))
    out["teeth"] = float(max(0.0, min(1.0, float(vis.get("teeth", 0.0)) * gate)))
    return out


def script_matches_product(item, current_product_id):
    pid = (item or {}).get("product_id")
    if not pid:
        return True
    return bool(current_product_id) and str(pid) == str(current_product_id)


def mismatch_reason(item, current_product, product_names=None):
    pid = (item or {}).get("product_id")
    if not pid:
        return ""
    bound = (product_names or {}).get(str(pid), "已绑定产品")
    if not current_product:
        return "话术绑定「%s」，当前未设置在播产品，已挂起" % bound
    return "话术绑定「%s」，当前在播「%s」，已挂起" % (bound, current_product.get("name", ""))


def partition_queue(items, current_product, product_names=None):
    """Split into (playable, held) preserving order; held get held_reason."""
    pid = (current_product or {}).get("id")
    playable, held = [], []
    for it in items or []:
        item = dict(it)
        if script_matches_product(item, pid):
            item.pop("held_reason", None)
            playable.append(item)
        else:
            item["held_reason"] = mismatch_reason(item, current_product, product_names)
            held.append(item)
    return playable, held


def move_item(items, from_index, to_index):
    out = list(items)
    if not (0 <= from_index < len(out)):
        return out
    item = out.pop(from_index)
    out.insert(max(0, min(len(out), int(to_index))), item)
    return out
