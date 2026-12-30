# -*- coding: utf-8 -*-
"""Lip-sync timing core (v1.7.1).

Pure-numpy helpers so the alignment / calibration maths can be unit-tested
without a sound card, a camera or OpenCV.

Sign conventions (used everywhere in the app and the UI)
--------------------------------------------------------
``offset_ms`` (音画偏移) is how far the *mouth* is advanced relative to the
*audible* audio position:

* ``offset_ms > 0``  -> mouth moves earlier (口型提前).  This compensates the
  render -> virtual-camera -> live-software video pipeline, which is slower
  than the system-audio path the audience hears.
* ``offset_ms < 0``  -> mouth is delayed (口型延后).

``estimate_lag_ms(env, reference)`` returns the lag of ``env`` *behind*
``reference``: a positive value means the audio envelope happens later than
the reference curve (e.g. TTS word marks), so the mouth advance should be
reduced by that amount.
"""
from __future__ import annotations

import math

import numpy as np

CURVE_RATE_HZ = 100.0          # envelope / viseme curves are sampled at 100 Hz
PIPELINE_ADVANCE_MS = 60.0     # default mouth advance for render+vcam delay (~2 frames @30fps)

DEFAULT_SETTINGS = {
    "offset_ms": PIPELINE_ADVANCE_MS,   # mouth advance vs audible audio, -500..+500
    "amplitude": 1.0,                   # mouth opening scale, 0.3..1.6
    "attack_ms": 18.0,                  # smoothing time constant when opening
    "release_ms": 70.0,                 # smoothing time constant when closing
    "close_threshold": 0.06,            # below this -> lips fully closed
    "round_strength": 1.0,              # round-lip (o/u/ü) corner pull-in scale, 0..1.6
    "mouth_width": 1.0,                 # overall mouth width scale, 0.7..1.3
    "drive_mode": "text",               # "text" (default) | "audio" (fallback)
}

DRIVE_MODES = ("text", "audio")

LIMITS = {
    "offset_ms": (-500.0, 500.0),
    "amplitude": (0.3, 1.6),
    "attack_ms": (5.0, 120.0),
    "release_ms": (20.0, 300.0),
    "close_threshold": (0.0, 0.30),
    "round_strength": (0.0, 1.6),
    "mouth_width": (0.7, 1.3),
}


def clamp_settings(patch: dict | None, base: dict | None = None) -> dict:
    """Merge *patch* into *base* (or defaults), clamping every known key."""
    out = dict(DEFAULT_SETTINGS)
    if base:
        for k in DEFAULT_SETTINGS:
            if k in base:
                out[k] = base[k]
    # drive_mode is a string setting, merged separately from numeric limits
    for src in (base, patch):
        if src and src.get("drive_mode") in DRIVE_MODES:
            out["drive_mode"] = src["drive_mode"]
    if patch:
        for k, (lo, hi) in LIMITS.items():
            if k in patch and patch[k] is not None:
                try:
                    out[k] = max(lo, min(hi, float(patch[k])))
                except (TypeError, ValueError):
                    pass
    for k, (lo, hi) in LIMITS.items():
        try:
            out[k] = max(lo, min(hi, float(out[k])))
        except (TypeError, ValueError):
            out[k] = DEFAULT_SETTINGS[k]
    out["offset_ms"] = round(out["offset_ms"], 1)
    return out


# --------------------------------------------------------------------------- curves
def onset_curve(curve: np.ndarray) -> np.ndarray:
    """Positive derivative of a 100 Hz curve: syllable onsets stand out."""
    c = np.asarray(curve, dtype=np.float64)
    if len(c) < 2:
        return np.zeros_like(c)
    d = np.diff(c, prepend=c[0])
    return np.clip(d, 0.0, None)


def _normalised(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = float(np.linalg.norm(x))
    return x / n if n > 1e-9 else x * 0.0


def estimate_lag_ms(env, reference, rate_hz: float = CURVE_RATE_HZ,
                    max_lag_ms: float = 500.0, use_onsets: bool = True) -> dict:
    """Cross-correlate *env* against *reference* and report the lag of env.

    Returns ``{"lag_ms", "confidence", "peak", "second_peak_ratio"}`` where
    ``lag_ms > 0`` means env happens *later* than reference.  Confidence is
    the normalised correlation peak discounted by how ambiguous the peak is
    (a second, nearly-as-high peak far away lowers it).
    """
    a = np.asarray(env, dtype=np.float64).ravel()
    b = np.asarray(reference, dtype=np.float64).ravel()
    n = min(len(a), len(b))
    if n < int(rate_hz * 0.3):
        return {"lag_ms": 0.0, "confidence": 0.0, "peak": 0.0, "second_peak_ratio": 1.0}
    a, b = a[:n], b[:n]
    if use_onsets:
        a, b = onset_curve(a), onset_curve(b)
    a, b = _normalised(a), _normalised(b)
    if not np.any(a) or not np.any(b):
        return {"lag_ms": 0.0, "confidence": 0.0, "peak": 0.0, "second_peak_ratio": 1.0}

    max_lag = max(1, int(round(max_lag_ms * rate_hz / 1000.0)))
    max_lag = min(max_lag, n - 1)
    # full correlation; index (n-1+k) corresponds to env lagging reference by k
    corr = np.correlate(a, b, mode="full")
    centre = len(corr) // 2
    window = corr[centre - max_lag: centre + max_lag + 1]
    lags = np.arange(-max_lag, max_lag + 1)
    # np.correlate(a, b)[centre+k] = sum_t a[t+k] * b[t]; peak at k>0 means
    # a's features sit k samples later than b's -> env lags by k. Verify sign
    # in tests/test_lipsync.py with a synthetic known shift.
    best = int(np.argmax(window))
    peak = float(window[best])
    lag_samples = float(lags[best])

    # parabolic interpolation for sub-sample (sub-10 ms) resolution
    if 0 < best < len(window) - 1:
        y0, y1, y2 = window[best - 1], window[best], window[best + 1]
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) <= 1.0:
                lag_samples += float(delta)

    # ambiguity: highest peak at least 80 ms away from the winner
    far = np.abs(lags - lags[best]) >= max(2, int(rate_hz * 0.08))
    second = float(window[far].max()) if np.any(far) else 0.0
    ratio = (second / peak) if peak > 1e-9 else 1.0
    confidence = float(max(0.0, min(1.0, peak)) * max(0.0, 1.0 - 0.6 * max(0.0, ratio - 0.55)))
    return {
        "lag_ms": round(lag_samples * 1000.0 / rate_hz, 1),
        "confidence": round(confidence, 3),
        "peak": round(peak, 3),
        "second_peak_ratio": round(float(ratio), 3),
    }


def recommended_offset_ms(lag_ms: float, pipeline_advance_ms: float = PIPELINE_ADVANCE_MS) -> float:
    """Mouth advance to write into settings after a calibration measurement.

    The renderer/virtual-camera path needs the mouth advanced by roughly
    ``pipeline_advance_ms``; if the actual audio envelope lags the TTS marks
    by ``lag_ms`` the marks-driven mouth would run early, so subtract it.
    """
    return round(max(-500.0, min(500.0, pipeline_advance_ms - float(lag_ms))), 1)


def audible_clock_position(played_samples: float, callback_frames: int,
                           latency_sec: float, sample_rate: int,
                           elapsed_since_callback: float = 0.0) -> float:
    """Return the *currently audible* sample position on a continuous clock.

    ``played_samples`` includes the whole callback buffer, but its first frame
    will not reach the DAC until ``latency_sec`` later.  Therefore both the
    complete callback block and the reported output latency are still pending.
    Between callbacks, advance from the last anchor with the monotonic wall
    clock instead of leaving the mouth on a block-sized staircase.

    Negative positions are valid during playback pre-roll.
    """
    sr = max(1, int(sample_rate))
    pending = max(0, int(callback_frames)) + max(0.0, float(latency_sec)) * sr
    progressed = max(0.0, float(elapsed_since_callback)) * sr
    return float(played_samples) - pending + progressed


# --------------------------------------------------------------------------- mouth maths
def mouth_target(env_val: float, gate: float, viseme: float | None,
                 closure: float, settings: dict) -> float:
    """Instantaneous mouth-opening target (0..1) for one 100 Hz tick.

    * silence (env below the close threshold, or gate shut) -> fully closed,
      so the mouth never moves during pauses;
    * a bilabial closure (b/p/m) overrides everything -> lips meet;
    * otherwise blend the syllable shape (viseme) with live loudness, with
      no artificial floor (the old 0.30 floor kept the mouth half-open
      through consonants and short pauses).
    """
    thr = float(settings.get("close_threshold", DEFAULT_SETTINGS["close_threshold"]))
    if gate <= 0.02 or env_val <= thr:
        return 0.0
    env_part = float(env_val) ** 0.80
    if viseme is not None:
        dyn = min(1.0, float(env_val) * 2.4)
        target = gate * (0.62 * float(viseme) + 0.38 * env_part) * dyn
    else:
        target = env_part * gate
    if closure > 0.5:
        target = min(target, 0.03)
    elif closure > 0.05:
        target *= (1.0 - 0.85 * closure)
    amp = float(settings.get("amplitude", 1.0))
    return float(max(0.0, min(1.0, target * amp)))


def smooth_step(current: float, target: float, dt: float, settings: dict) -> float:
    """Asymmetric attack/release smoothing (fast open, slower close)."""
    if target > current:
        tau = max(0.003, float(settings.get("attack_ms", 18.0)) / 1000.0)
    else:
        tau = max(0.003, float(settings.get("release_ms", 70.0)) / 1000.0)
    out = current + (target - current) * (1.0 - math.exp(-max(dt, 0.0) / tau))
    if out < 0.012 and target == 0.0:
        return 0.0
    return float(max(0.0, min(1.0, out)))


VISEME_KEYS = ("open", "round", "wide", "close", "teeth")


def smooth_viseme(current: dict, target: dict, dt: float, settings: dict) -> dict:
    """Smooth one speech frame without smearing phoneme boundaries.

    The old fixed 45/75 ms shape smoothing plus 70 ms jaw release made short
    syllables late and kept the mouth open through b/p/m closures.  Jaw and
    lip channels now have phoneme-aware time constants: bilabial closures are
    fast, ordinary pauses close in 30 ms, and coarticulated round/wide shapes
    glide briefly without doubling the smoothing already present in curves.
    """
    current = current or {}
    target = target or {}
    out = {}
    close_tgt = max(0.0, min(1.0, float(target.get("close", 0.0))))
    for k in VISEME_KEYS:
        cur = float(current.get(k, 0.0))
        tgt = float(target.get(k, 0.0))
        if k == "open":
            tau_ms = float(settings.get("attack_ms" if tgt > cur else "release_ms", 18.0))
            if tgt < cur and close_tgt > 0.05:
                # b/p/m: lips must meet before the audible consonant release.
                tau_ms = min(tau_ms, 14.0)
            elif tgt < cur and tgt <= 0.012:
                # A normal speech pause should close promptly but not snap.
                tau_ms = min(tau_ms, 30.0)
            tau = max(0.003, tau_ms / 1000.0)
            v = cur + (tgt - cur) * (1.0 - math.exp(-max(dt, 0.0) / tau))
            if v < 0.012 and tgt == 0.0:
                v = 0.0
            out[k] = float(max(0.0, min(1.0, v)))
            continue
        if k == "close":
            tau = 0.010 if tgt > cur else 0.025
        elif k == "teeth":
            tau = 0.015 if tgt > cur else 0.035
        else:
            tau = 0.025 if tgt > cur else 0.045
        v = cur + (tgt - cur) * (1.0 - math.exp(-max(dt, 0.0) / tau))
        out[k] = float(max(0.0, min(1.0, v))) if abs(v) > 0.008 or tgt > 0 else 0.0
    out["width"] = float(target.get("width", current.get("width", 1.0)))
    return out
