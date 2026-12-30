# -*- coding: utf-8 -*-
"""Real-time drivers: microphone audio lip-sync, script playback, face-tracked video."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import wave

import cv2
import numpy as np

from . import assets
from . import lipsync as lipsync_mod
from . import textdrive as textdrive_mod
from .lipsync import clamp_settings as _clamp_lipsync

# Live lip-sync settings shared by every driver; the console updates this
# dict in place so slider changes take effect on the currently playing
# sentence without restarting playback.
_LIPSYNC_SETTINGS = _clamp_lipsync(None)
_LIPSYNC_LOCK = threading.Lock()


def set_lipsync_settings(patch: dict) -> dict:
    with _LIPSYNC_LOCK:
        merged = _clamp_lipsync(patch, base=_LIPSYNC_SETTINGS)
        _LIPSYNC_SETTINGS.clear()
        _LIPSYNC_SETTINGS.update(merged)
        return dict(_LIPSYNC_SETTINGS)


def get_lipsync_settings() -> dict:
    with _LIPSYNC_LOCK:
        return dict(_LIPSYNC_SETTINGS)

try:
    import sounddevice as sd
except Exception:  # pragma: no cover
    sd = None

try:
    from pypinyin import lazy_pinyin, Style as PinStyle
except Exception:  # optional dependency: falls back to envelope-only lip sync
    lazy_pinyin = None
    PinStyle = None

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
TTS_DIR = os.path.join(assets.RUNTIME, "tts")
UPLOAD_DIR = os.path.join(assets.RUNTIME, "uploads")
os.makedirs(TTS_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

MODEL_PATH = os.path.join(assets.MODELS, "face_detection_yunet_2023mar.onnx")
SAPI_SCRIPT = os.path.join(assets.ROOT, "tools", "sapi_tts.ps1")


def find_ffmpeg() -> str | None:
    p = shutil.which("ffmpeg")
    if p:
        return p
    candidates = [
        os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Links\ffmpeg.exe"),
        r"C:\ProgramData\chocolatey\bin\ffmpeg.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def _hidden_kwargs():
    return {"creationflags": CREATE_NO_WINDOW} if os.name == "nt" else {}


# --------------------------------------------------------------------------- audio helpers
def list_input_devices() -> list[dict]:
    if sd is None:
        return []
    out = []
    try:
        devices = list(sd.query_devices())
        hostapis = list(sd.query_hostapis())
        try:
            default_idx = int(sd.default.device[0])
        except Exception:
            default_idx = -1
        # Prefer the MME API on Windows: it exposes every input exactly once.
        for i, d in enumerate(devices):
            if d.get("max_input_channels", 0) <= 0:
                continue
            try:
                host = hostapis[d["hostapi"]]["name"]
            except Exception:
                host = ""
            if os.name == "nt" and "MME" not in host:
                continue
            out.append({"index": i, "name": d["name"], "host": host, "default": i == default_idx})
        if not out:
            for i, d in enumerate(devices):
                if d.get("max_input_channels", 0) > 0:
                    out.append({"index": i, "name": d["name"], "host": "", "default": i == default_idx})
        if out and not any(x["default"] for x in out):
            out[0]["default"] = True
    except Exception as e:
        print("[audio] list devices failed:", e)
    return out


# Neural voices (Microsoft Edge online TTS). Legacy keys female/male still work.
NEURAL_VOICES = {
    "xiaoxiao": {"edge": "zh-CN-XiaoxiaoNeural", "gender": "female", "label": "晓晓 · 女声（自然亲和）"},
    "xiaoyi": {"edge": "zh-CN-XiaoyiNeural", "gender": "female", "label": "晓伊 · 女声（清亮活泼）"},
    "yunxi": {"edge": "zh-CN-YunxiNeural", "gender": "male", "label": "云希 · 男声（年轻自然）"},
    "yunyang": {"edge": "zh-CN-YunyangNeural", "gender": "male", "label": "云扬 · 男声（专业播报）"},
}
VOICE_ALIASES = {"female": "xiaoxiao", "male": "yunxi"}


def normalize_voice(voice: str | None) -> str:
    """Accept a legacy key (xiaoxiao/...), an alias, or a raw edge-tts voice id."""
    v = (voice or "").strip()
    v = VOICE_ALIASES.get(v, v)
    if v in NEURAL_VOICES:
        return v
    if "Neural" in v and len(v) <= 80:      # e.g. zh-CN-XiaohanNeural (custom profile)
        return v
    return "xiaoxiao"


def resolve_voice(voice: str | None) -> dict:
    """Return {key, edge, label, gender} for a legacy key or raw edge voice id."""
    v = normalize_voice(voice)
    if v in NEURAL_VOICES:
        info = NEURAL_VOICES[v]
        return {"key": v, "edge": info["edge"], "label": info["label"], "gender": info["gender"]}
    gender = "male" if any(k in v for k in ("Yun", "yun")) else "female"
    return {"key": v, "edge": v, "label": v, "gender": gender}


async def _edge_synth(text: str, edge_voice: str, rate_pct: int, pitch_hz: int = 0):
    """Return (mp3 bytes, marks[{t,d,w}]) from Microsoft neural TTS with word timings."""
    import edge_tts  # lazy import: app still starts offline / without the package

    rs = "+" if rate_pct >= 0 else ""
    ps = "+" if pitch_hz >= 0 else ""
    comm = edge_tts.Communicate(text, edge_voice, rate=f"{rs}{rate_pct}%",
                                pitch=f"{ps}{pitch_hz}Hz", boundary="WordBoundary")
    audio = bytearray()
    marks = []
    async for ch in comm.stream():
        if ch.get("type") == "audio":
            audio.extend(ch["data"])
        elif ch.get("type") in ("WordBoundary", "SentenceBoundary"):
            marks.append({"t": round(float(ch.get("offset", 0)) / 1e7, 4),
                          "d": round(float(ch.get("duration", 0)) / 1e7, 4),
                          "w": ch.get("text", "")})
    return bytes(audio), marks


def synth_tts(text: str, voice: str = "xiaoxiao", rate: int = 8, pitch: int = 0) -> str:
    """Synthesize speech. Primary: Edge neural TTS (natural voice + word timing + pinyin visemes).
    Fallback: Windows SAPI offline voice."""
    text = (text or "").strip()
    if not text:
        raise ValueError("试播文案不能为空")
    if len(text) > 400:
        text = text[:400]
    vinfo = resolve_voice(voice)
    vkey = vinfo["key"]
    try:
        rate_i = int(round(float(rate)))
    except Exception:
        rate_i = 8
    rate_i = max(-30, min(40, rate_i))  # percent, e.g. +8% is a relaxed host pace
    try:
        pitch_i = int(round(float(pitch)))
    except Exception:
        pitch_i = 0
    pitch_i = max(-25, min(25, pitch_i))
    # v6: regenerate cached timelines for the continuous-clock lip-sync engine.
    key = hashlib.md5(f"v6|edge|{text}|{vinfo['edge']}|{rate_i}|{pitch_i}".encode("utf-8")).hexdigest()[:16]
    out = os.path.join(TTS_DIR, f"{key}.wav")
    marks_path = os.path.join(TTS_DIR, f"{key}.marks.json")
    if os.path.exists(out) and os.path.getsize(out) > 4000 and os.path.exists(marks_path):
        return out

    ff = find_ffmpeg()
    mp3 = os.path.join(TTS_DIR, f"{key}.mp3")
    t0 = time.time()
    edge_err = ""
    try:
        audio, marks = asyncio.run(_edge_synth(text, vinfo["edge"], rate_i, pitch_i))
        if len(audio) < 1200:
            raise RuntimeError("神经网络语音返回空音频")
        with open(mp3, "wb") as f:
            f.write(audio)
        if ff:
            cmd = [ff, "-hide_banner", "-loglevel", "error", "-y", "-i", mp3, "-vn",
                   "-ac", "1", "-ar", "24000", "-sample_fmt", "s16", out]
            subprocess.run(cmd, capture_output=True, timeout=60, **_hidden_kwargs())
        if not (os.path.exists(out) and os.path.getsize(out) > 4000):
            raise RuntimeError("音频转码失败")
        normalize_wav(out)
        visemes = None
        closures = None
        marks_shift_ms = 0.0
        try:
            samples, sr = load_wav_mono(out)
            env = compute_envelope(samples, sr)
            env_len = len(env)
            built = build_viseme_curve(text, marks, env_len, sr, len(samples))
            if built is not None:
                vc, cc = built
                visemes = [round(float(x), 3) for x in vc]
                closures = [round(float(x), 3) for x in cc]
                # Edge word marks are timed against the MP3 stream; decoding
                # adds encoder priming / container padding, so the marks can
                # sit tens of ms away from the actual WAV speech.  Measure
                # that misalignment by cross-correlating the real envelope
                # onsets against the syllable curve and store the correction;
                # playback shifts the viseme/gate curves by it.
                est = lipsync_mod.estimate_lag_ms(env, vc, max_lag_ms=350.0)
                if est["confidence"] >= 0.30 and abs(est["lag_ms"]) >= 15.0:
                    marks_shift_ms = float(max(-350.0, min(350.0, est["lag_ms"])))
                    print(f"[tts] marks alignment shift {marks_shift_ms:+.0f}ms "
                          f"(confidence {est['confidence']:.2f})")
        except Exception as ve:
            print("[tts] viseme build skipped:", ve)
        timeline = None
        try:
            _smp, _sr = load_wav_mono(out)
            timeline = textdrive_mod.build_text_timeline(text, marks, len(_smp) / float(_sr))
        except Exception as te:
            print("[tts] text timeline build skipped:", te)
        with open(marks_path, "w", encoding="utf-8") as f:
            json.dump({"voice": vkey, "edge_voice": vinfo["edge"], "rate": rate_i, "pitch": pitch_i,
                       "text": text, "marks": marks, "visemes": visemes, "closures": closures,
                       "timeline": timeline,
                       "marks_shift_ms": marks_shift_ms}, f, ensure_ascii=False)
        try:
            os.remove(mp3)
        except Exception:
            pass
        print(f"[tts] neural {len(text)} chars in {time.time()-t0:.2f}s voice={vkey} rate={rate_i}% pitch={pitch_i}Hz "
              f"marks={len(marks)} visemes={'yes' if visemes else 'no'} -> {out}")
        return out
    except Exception as e:
        edge_err = str(e)
        print(f"[tts] edge neural failed, falling back to SAPI: {edge_err}")

    # ---- offline fallback: Windows SAPI
    key2 = hashlib.md5(f"sapi|{text}|{vinfo['gender']}|{rate_i}".encode("utf-8")).hexdigest()[:16]
    out2 = os.path.join(TTS_DIR, f"{key2}.wav")
    if os.path.exists(out2) and os.path.getsize(out2) > 2000:
        _write_sapi_meta(out2, text, vkey)
        return out2
    txt = os.path.join(TTS_DIR, f"{key2}.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write(text)
    ps = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
    if not os.path.exists(ps):
        ps = "powershell"
    sapi_rate = max(0, min(5, int(round(rate_i / 10.0)) + 2))
    cmd = [ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", SAPI_SCRIPT,
           "-TextFile", txt, "-OutFile", out2, "-Voice", vinfo["gender"], "-Rate", str(sapi_rate)]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=60, **_hidden_kwargs())
    except Exception as e:
        raise RuntimeError(f"语音合成失败（神经网络语音不可用：{edge_err[:60]}；系统语音：{e}）")
    if not (os.path.exists(out2) and os.path.getsize(out2) > 2000):
        err = (r.stderr or b"").decode("utf-8", "ignore")[:120]
        raise RuntimeError(f"语音合成失败（请检查网络或系统语音：{edge_err[:60]} {err}）")
    _write_sapi_meta(out2, text, vkey)
    print(f"[tts] SAPI fallback -> {out2}")
    return out2


def _write_sapi_meta(wav_path: str, text: str, vkey: str):
    """Offline voice has no word marks: store text so playback can build an
    estimated text timeline (still text-driven, timing estimated)."""
    try:
        meta_path = os.path.splitext(wav_path)[0] + ".marks.json"
        if os.path.exists(meta_path):
            return
        samples, sr = load_wav_mono(wav_path)
        timeline = textdrive_mod.build_text_timeline(text, [], len(samples) / float(sr))
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"voice": vkey, "text": text, "marks": [], "visemes": None,
                       "closures": None, "timeline": timeline,
                       "marks_shift_ms": 0.0}, f, ensure_ascii=False)
    except Exception as e:
        print("[tts] sapi meta skipped:", e)


# --------------------------------------------------------------------------- lip-sync calibration
CALIBRATION_TEXT = "爸爸妈妈买面包，宝宝慢慢把包包抱好。朋友们，品牌品质有保障，拍下马上安排。"
BILABIAL_TEST_TEXT = "爸爸妈妈买面包，宝宝把包包抱好，朋友们慢慢品尝。"


def measure_output_latency_ms(samplerate: int = 24000) -> float | None:
    """Open the default output briefly and read its reported latency.

    Returns milliseconds, or None when no output device is available.  This
    latency is already subtracted from the playback master clock; calibration
    reports it so the user can see what was compensated, it is not added to
    the mouth offset a second time.
    """
    if sd is None:
        return None
    stream = None
    try:
        stream = sd.OutputStream(samplerate=samplerate, channels=1, dtype="float32",
                                 blocksize=1024)
        stream.start()
        time.sleep(0.15)
        latency = float(stream.latency)
        return round(latency * 1000.0, 1) if latency > 0 else None
    except Exception as e:
        print("[calibrate] output latency unavailable:", e)
        return None
    finally:
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass


def analyze_wav_alignment(wav_path: str) -> dict:
    """Measure marks-vs-audio misalignment for a synthesised WAV.

    Cross-correlates the real loudness-envelope onsets against the syllable
    (viseme) curve built from the TTS word marks.  ``lag_ms > 0`` means the
    audible speech happens later than the marks claim.
    """
    samples, sr = load_wav_mono(wav_path)
    env = compute_envelope(samples, sr)
    marks_path = os.path.splitext(wav_path)[0] + ".marks.json"
    meta = {}
    if os.path.exists(marks_path):
        with open(marks_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    marks = meta.get("marks", [])
    text = meta.get("text", "")
    built = build_viseme_curve(text, marks, len(env), sr, len(samples)) if marks else None
    if built is None:
        return {"ok": False, "reason": "没有逐词时间戳（离线系统语音不支持），无法自动校准，请手动拖动音画偏移",
                "lag_ms": 0.0, "confidence": 0.0}
    viseme, _closure = built
    est = lipsync_mod.estimate_lag_ms(env, viseme, max_lag_ms=500.0)
    return {"ok": True, "lag_ms": est["lag_ms"], "confidence": est["confidence"],
            "peak": est["peak"], "second_peak_ratio": est["second_peak_ratio"],
            "marks_shift_ms": float(meta.get("marks_shift_ms", 0.0) or 0.0),
            "marks": len(marks), "duration": round(len(samples) / float(sr), 2)}


def calibrate_lipsync(voice: str = "xiaoxiao", rate: int = 0, pitch: int = 0) -> dict:
    """One-click auto calibration.

    1. Synthesise a bilabial-rich test sentence with word timestamps.
    2. Cross-correlate envelope onsets vs the syllable curve to measure how
       far the audible speech lags the TTS marks (MP3 priming etc.).
    3. Measure the output device latency (already compensated in playback).
    4. Recommended mouth advance = pipeline advance (60 ms, render+vcam)
       minus the measured marks lag, clamped to +-500 ms.

    The caller decides whether to persist the recommendation; when the
    correlation confidence is low the result says so instead of pretending.
    """
    wav = synth_tts(CALIBRATION_TEXT, voice, rate, pitch)
    analysis = analyze_wav_alignment(wav)
    latency_ms = measure_output_latency_ms()
    result = {
        "ok": bool(analysis.get("ok")),
        "text": CALIBRATION_TEXT,
        "lag_ms": analysis.get("lag_ms", 0.0),
        "confidence": analysis.get("confidence", 0.0),
        "device_latency_ms": latency_ms,
        "pipeline_advance_ms": lipsync_mod.PIPELINE_ADVANCE_MS,
        "wav": wav,
    }
    if not analysis.get("ok"):
        result["reason"] = analysis.get("reason", "校准失败")
        result["recommended_offset_ms"] = None
        return result
    # Playback already shifts the viseme/gate curves by marks_shift_ms (stored
    # at synthesis time), so only the *residual* misalignment still needs
    # compensating in the mouth advance -- subtracting the full lag again
    # would double-correct.
    residual_ms = analysis["lag_ms"] - analysis.get("marks_shift_ms", 0.0)
    result["residual_lag_ms"] = round(residual_ms, 1)
    result["marks_shift_ms"] = analysis.get("marks_shift_ms", 0.0)
    recommended = lipsync_mod.recommended_offset_ms(residual_ms)
    result["recommended_offset_ms"] = recommended
    conf = analysis["confidence"]
    if conf >= 0.55:
        level = "高"
    elif conf >= 0.32:
        level = "中"
    else:
        level = "低"
    result["confidence_level"] = level
    result["explanation"] = (
        f"实测语音包络相对逐词时间戳滞后 {analysis['lag_ms']:+.0f} ms"
        f"（互相关置信度 {conf:.2f}，{level}），其中 {analysis.get('marks_shift_ms', 0.0):+.0f} ms "
        f"已在合成时自动修正，残余 {residual_ms:+.0f} ms；"
        f"输出设备延迟 {latency_ms if latency_ms is not None else '未知'} ms 已在播放主时钟中扣除；"
        f"再预留 {lipsync_mod.PIPELINE_ADVANCE_MS:.0f} ms 渲染/虚拟摄像头提前量，"
        f"建议音画偏移 {recommended:+.0f} ms（正数=口型提前）。"
    )
    if conf < 0.32:
        result["explanation"] += "置信度偏低，建议校准后用双唇音测试句复听，必要时手动微调。"
    return result


def convert_to_wav(src: str, dst: str) -> str:
    ff = find_ffmpeg()
    if ff:
        cmd = [ff, "-hide_banner", "-loglevel", "error", "-y", "-i", src, "-vn",
               "-ac", "1", "-ar", "22050", "-sample_fmt", "s16", dst]
        r = subprocess.run(cmd, capture_output=True, timeout=120, **_hidden_kwargs())
        if r.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 1000:
            return dst
    if src.lower().endswith(".wav"):
        shutil.copyfile(src, dst)
        return dst
    raise RuntimeError("音频转换失败：请确认已安装 ffmpeg 或直接上传 WAV 文件")


def load_wav_mono(path: str):
    """Load PCM WAV -> (float32 samples in [-1,1], sample_rate)."""
    with wave.open(path, "rb") as w:
        nch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError("不支持的 WAV 位深")
    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)
    return np.ascontiguousarray(data.astype(np.float32)), int(sr)


def compute_envelope(samples: np.ndarray, sr: int) -> np.ndarray:
    """Loudness envelope (0..1) sampled at 100 Hz, window *centred* on each tick.

    v1.3 used a forward window [t, t+25ms], so the envelope led the audio by
    ~12 ms and disagreed in phase with the syllable curve.  Centring makes
    env[i] describe the audio at i*10 ms, the same convention the viseme
    curve and the playback clock use.
    """
    hop = max(1, sr // 100)
    win = max(hop * 2, int(sr * 0.025))
    n = len(samples)
    sq = np.concatenate([[0.0], np.cumsum(samples.astype(np.float64) ** 2)])
    centres = np.arange(0, n, hop)
    starts = np.maximum(0, centres - win // 2)
    ends = np.minimum(n, centres + win - win // 2)
    rms = np.sqrt(np.maximum(sq[ends] - sq[starts], 0.0) / np.maximum(ends - starts, 1))
    ref = float(np.percentile(rms[rms > 1e-4], 95)) if np.any(rms > 1e-4) else 1.0
    env = np.clip(rms / max(ref, 1e-4), 0.0, 1.0)
    # Keep short closures between syllables: light symmetric smoothing only.
    env = np.convolve(env, np.array([0.25, 0.5, 0.25], np.float32), mode="same")
    env[env < 0.02] = 0.0
    return env.astype(np.float32)


def build_speech_gate(marks: list[dict], sr: int, n_samples: int, env_len: int) -> np.ndarray | None:
    """Word-timing gate at 100 Hz: 1 while speaking, 0 in pauses (soft 40 ms edges)."""
    if not marks:
        return None
    dur = n_samples / float(sr)
    gate = np.zeros(env_len, dtype=np.float32)
    for m in marks:
        a = max(0.0, float(m.get("t", 0.0)))
        b = min(dur, a + max(0.06, float(m.get("d", 0.0))))
        i0, i1 = int(a * 100), min(env_len, int(math.ceil(b * 100)) + 1)
        if i1 > i0:
            gate[i0:i1] = 1.0
    if gate.max() <= 0:
        return None
    # v1.3 widened the gate by +-20 ms and blurred it over 50 ms, which kept
    # the mouth moving well into pauses (and np.roll wrapped the end of the
    # sentence back to the start).  Only soften the edges by ~20 ms now;
    # co-articulation is handled by the viseme curve itself.
    gate = np.convolve(gate, np.array([0.25, 0.5, 0.25], np.float32), mode="same")
    return np.clip(gate, 0.0, 1.0).astype(np.float32)


# Only b/p/m are bilabial: the lips must actually meet.  v1.3 also treated
# d/t/g/k as lip closures, which made the mouth snap shut on syllables where
# the lips stay open (tongue closure, not lip closure).
_BILABIAL_INITIALS = {"b", "p", "m"}
_LABIODENTAL_INITIALS = {"f"}
_WIDE_FINALS = {"a", "ia", "ua", "ao", "iao", "ang", "iang", "uang", "an", "ian", "uan", "van", "ai", "uai"}
_ROUND_FINALS = {"o", "uo", "ou", "ong", "iong"}
_MID_FINALS = {"e", "er", "ei", "en", "eng", "ue", "ui", "uei"}
_THIN_FINALS = {"i", "in", "ing", "iu", "ie"}
_PUCKER_FINALS = {"u", "un", "v", "vn", "ve"}


def _vowel_openness(final: str) -> float:
    f = (final or "").lower()
    if f in _WIDE_FINALS:
        return 0.95
    if f in _ROUND_FINALS:
        return 0.80
    if f in _MID_FINALS:
        return 0.60
    if f in _THIN_FINALS:
        return 0.38
    if f in _PUCKER_FINALS:
        return 0.45
    if not f:
        return 0.50
    c = f[0]
    return {"a": 0.95, "o": 0.80, "e": 0.60, "i": 0.38, "u": 0.45, "v": 0.45}.get(c, 0.50)


def build_viseme_curve(text: str, marks: list[dict], env_len: int, sr: int, n_samples: int):
    """Syllable-level mouth curves from pinyin initials/finals + edge word timings.

    Returns ``(openness, closure)`` 100 Hz arrays, or None if pinyin/timings
    are unavailable:
    - openness: wide vowels (a/ang/ao...) open the mouth, i/u/ü stay smaller
    - closure: 1.0 while the lips must meet for b/p/m (starting ~30 ms before
      the syllable, as in real co-articulation), ~0.7 for f (lip-teeth)
    - n/ng tails relax the jaw slightly
    """
    if lazy_pinyin is None or PinStyle is None or not marks:
        return None
    dur = n_samples / float(sr)
    curve = np.zeros(env_len, dtype=np.float32)
    closure = np.zeros(env_len, dtype=np.float32)
    units: list[tuple[float, float, str]] = []
    for m in marks:
        w = str(m.get("w", "")).strip()
        if not w:
            continue
        t0 = max(0.0, float(m.get("t", 0.0)))
        d = max(0.05, float(m.get("d", 0.0)))
        parts: list[str] = []
        buf = ""
        for ch in w:
            if "\u4e00" <= ch <= "\u9fff":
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
        if buf:
            parts.append(buf)
        if not parts:
            parts = [w]
        weights = [1.0 if (len(p) == 1 and "\u4e00" <= p <= "\u9fff") else max(0.9, len(p) * 0.30) for p in parts]
        tot = max(0.001, sum(weights))
        cur = t0
        for p, wt in zip(parts, weights):
            seg = d * wt / tot
            units.append((cur, cur + seg, p))
            cur += seg
    if not units:
        return None
    for (t0, t1, part) in units:
        i0 = max(0, int(round(t0 * 100.0)))
        i1 = min(env_len, max(i0 + 1, int(round(min(t1, dur) * 100.0))))
        if i0 >= env_len:
            continue
        cjk = len(part) == 1 and "\u4e00" <= part <= "\u9fff"
        ini, fin = "", ""
        if cjk:
            try:
                ini = lazy_pinyin(part, style=PinStyle.INITIALS, strict=False)[0]
                fin = lazy_pinyin(part, style=PinStyle.FINALS, strict=False)[0]
            except Exception:
                pass
        op = _vowel_openness(fin)
        seg_len = max(1, i1 - i0)
        for k in range(i0, i1):
            frac = (k - i0) / float(seg_len)
            v = op
            if frac < 0.18 and ini:
                v = op * (0.05 if ini in _BILABIAL_INITIALS else 0.55)
            elif frac > 0.86 and fin and fin[-1] in ("n", "g"):
                v = op * 0.62
            curve[k] = v
        if ini in _BILABIAL_INITIALS or ini in _LABIODENTAL_INITIALS:
            strength = 1.0 if ini in _BILABIAL_INITIALS else 0.7
            # lips meet slightly before the acoustic onset and release into
            # the vowel: cover [-30 ms, +35% of the syllable]
            c0 = max(0, i0 - 3)
            c1 = min(env_len, i0 + max(2, int(round(seg_len * 0.35))))
            for k in range(c0, c1):
                # ramp in over the pre-closure, hold, then release
                if k < i0:
                    w = (k - c0 + 1) / float(max(1, i0 - c0))
                else:
                    w = 1.0 - 0.6 * ((k - i0) / float(max(1, c1 - i0)))
                closure[k] = max(closure[k], strength * min(1.0, w))
                if k >= i0:
                    curve[k] = min(curve[k], 0.08)
    curve = np.convolve(curve, np.array([0.2, 0.6, 0.2], np.float32), mode="same")
    # re-assert closures after smoothing (smoothing alone diluted them)
    curve = np.where(closure > 0.5, np.minimum(curve, 0.06), curve)
    return (np.clip(curve, 0.0, 1.0).astype(np.float32),
            np.clip(closure, 0.0, 1.0).astype(np.float32))


def normalize_wav(path: str, target_rms: float = 0.11, peak_ceil: float = 0.92) -> None:
    """Raise/level speech loudness so the audience hears a consistent host voice."""
    try:
        samples, sr = load_wav_mono(path)
        if len(samples) == 0:
            return
        peak = float(np.max(np.abs(samples)))
        if peak < 1e-4:
            return
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        gain = min(peak_ceil / peak, target_rms / max(rms, 1e-4), 4.0)
        if abs(gain - 1.0) < 0.04:
            return
        out = np.clip(samples * gain, -1.0, 1.0)
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes((out * 32767.0).astype("<i2").tobytes())
    except Exception as e:
        print("[tts] normalize failed:", e)


# --------------------------------------------------------------------------- base driver
class BaseDriver(threading.Thread):
    kind = "base"

    def __init__(self):
        super().__init__(daemon=True)
        self.stop_evt = threading.Event()
        self.error = ""
        self.params = {"mouth": 0.0, "blink": 0.0, "yaw": 0.0, "pitch": 0.0, "roll": 0.0,
                       "energy": 0.0, "face_found": False}
        self.label = ""
        self._params_lock = threading.Lock()

    def _set_params(self, **kw):
        with self._params_lock:
            self.params.update(kw)

    def get_anim(self, now: float) -> dict:
        with self._params_lock:
            return dict(self.params)

    def status(self) -> dict:
        return {"label": self.label}

    def alive(self) -> bool:
        return (not self.stop_evt.is_set()) and (not self.error)

    def stop(self):
        self.stop_evt.set()

    def join_quiet(self, timeout: float = 1.5):
        try:
            self.join(timeout)
        except Exception:
            pass


# --------------------------------------------------------------------------- microphone
class MicDriver(BaseDriver):
    kind = "mic"

    def __init__(self, device: int | None, sensitivity: float = 1.0):
        super().__init__()
        self.device = device
        self.sensitivity = max(0.3, min(3.0, float(sensitivity)))
        self.label = "麦克风实时驱动"
        self._rms = 0.0
        self._level = 0.0
        self._cal_start = 0.0
        self.noise_floor = 0.004
        self.calibrating = True
        self._cal_samples: list[float] = []
        self._mouth = 0.0
        self._energy = 0.0
        self._level_raw = 0.0

    def _callback(self, indata, frames, time_info, status):
        try:
            x = indata[:, 0]
            self._rms = float(np.sqrt(np.mean(x * x)))
        except Exception:
            pass

    def get_anim(self, now: float) -> dict:
        e = self._energy
        calm = 1.0 - 0.55 * e
        yaw = (0.11 * math.sin(now * 0.29 + 0.4) + 0.06 * math.sin(now * 0.13 + 1.7)) * calm \
              + e * (0.075 * math.sin(now * 0.83 + 0.2) + 0.035 * math.sin(now * 1.57 + 1.1))
        pitch = (0.055 * math.sin(now * 0.23 + 2.0) + 0.035 * math.sin(now * 0.41 + 0.6)) * calm \
                + e * (0.06 * math.sin(now * 1.9 + 0.5) - 0.02)
        roll = 0.018 * math.sin(now * 0.17 + 0.9)
        with self._params_lock:
            return {"mouth": self._mouth, "energy": e, "blink": 0.0,
                    "yaw": yaw, "pitch": pitch, "roll": roll, "face_found": False}

    def status(self) -> dict:
        return {"label": self.label, "level": round(self._level, 3), "calibrating": self.calibrating,
                "sensitivity": self.sensitivity, "noise_floor": self.noise_floor,
                "drive_mode": "audio", "drive_fallback_reason": "麦克风无播报文字，音频驱动回退"}

    def run(self):
        if sd is None:
            self.error = "缺少 sounddevice 运行库"
            return
        stream = None
        try:
            stream = sd.InputStream(samplerate=16000, channels=1, dtype="float32", blocksize=320,
                                    device=self.device, callback=self._callback)
            stream.start()
            self._cal_start = time.time()
            while not self.stop_evt.is_set():
                time.sleep(0.01)
                now = time.time()
                rms = max(0.0, self._rms)
                if self.calibrating:
                    self._cal_samples.append(rms)
                    self._level = 0.0
                    if now - self._cal_start >= 0.7 and len(self._cal_samples) > 8:
                        med = float(np.median(self._cal_samples))
                        self.noise_floor = float(np.clip(med * 1.5, 0.0018, 0.03))
                        self.calibrating = False
                    self._set_params(level=0.0)
                    continue
                # remove steady noise floor, map speech RMS to 0..1
                speech = math.sqrt(max(rms * rms - self.noise_floor ** 2, 0.0))
                raw = max(0.0, min(1.0, (speech - 0.0015) * 8.5 * self.sensitivity))
                self._level_raw = raw
                self._level = 0.82 * self._level + 0.18 * raw
                settings = get_lipsync_settings()
                # silence gate: below the close threshold the lips fully meet
                if raw <= settings["close_threshold"]:
                    target_mouth = 0.0
                else:
                    target_mouth = min(1.0, (raw ** 0.68) * settings["amplitude"])
                # A live microphone cannot be advanced; a negative offset is
                # honoured with a small delay line, a positive one is ignored.
                delay_ms = max(0.0, -settings["offset_ms"])
                hist = getattr(self, "_target_hist", None)
                if hist is None:
                    hist = self._target_hist = []
                hist.append((now, target_mouth))
                cutoff = now - delay_ms / 1000.0
                while len(hist) > 1 and hist[1][0] <= cutoff:
                    hist.pop(0)
                if hist and hist[0][0] <= cutoff:
                    target_mouth = hist[0][1]
                elif delay_ms > 0:
                    target_mouth = 0.0
                dt = max(0.004, min(0.06, now - getattr(self, "_prev_t", now)))
                self._prev_t = now
                self._mouth = lipsync_mod.smooth_step(self._mouth, target_mouth, dt, settings)
                self._energy += (self._level - self._energy) * (1.0 - math.exp(-dt / 0.16))
                self._set_params(level=self._level, mouth=self._mouth, energy=self._energy,
                                 yaw=self.get_anim(now)["yaw"], pitch=self.get_anim(now)["pitch"])
        except Exception as e:
            self.error = f"麦克风打开失败：{e}"
            print("[mic]", self.error)
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass


# --------------------------------------------------------------------------- playback (TTS / audio file)
class PlaybackDriver(BaseDriver):
    """Audio playback with a unified audio master clock (v1.4.0).

    Timing model
    ------------
    * ``_played`` counts samples handed to the sound-card callback.  Those
      samples are NOT audible yet: they sit in the device buffer for
      ``latency`` seconds (measured from the callback's DAC timestamp).
      v1.3 drove the mouth straight from ``_played``, so the mouth ran ahead
      of the heard voice by the whole device latency, then the 30/95 ms
      smoothing and the 30 fps renderer pushed it back the other way — the
      net error varied by machine, which is why it never looked right.
    * Each callback anchors the audible position at
      ``played - callback_frames - latency_samples``: the complete callback
      block is still pending, not just the reported DAC latency.  Between
      callbacks a monotonic clock interpolates the position, avoiding both a
      one-block lead and block-sized mouth jitter.
    * Trailing silence after the last speech sample stays on the same output
      timeline, so the mouth closes on the true tail and playback can finish.
    * The mouth lookup additionally advances by the user/calibrated
      ``offset_ms`` (default +60 ms) to cover render + virtual-camera delay.
    * 250 ms of silence is pre-rolled before the first sample so the stream
      latency is measured and stable before speech starts, and the mouth can
      pre-open for the first syllable instead of snapping open late.
    """
    kind = "playback"
    PREROLL_SEC = 0.25

    def __init__(self, wav_path: str, loop: bool = False, label: str = "脚本试播",
                 speak: bool = True, gain: float = 1.0, utterance_id: str = ""):
        super().__init__()
        self.wav_path = wav_path
        self.loop = loop
        self.label = label
        self.speak = speak
        self.gain = max(0.0, min(1.5, float(gain)))
        self.utterance_id = str(utterance_id or "")
        self.samples, self.sr = load_wav_mono(wav_path)
        self.n = len(self.samples)
        self.duration = self.n / float(self.sr)
        self.env = compute_envelope(self.samples, self.sr)
        self.gate = None
        self.viseme = None
        self.closure = None
        self.has_marks = False
        self.marks_shift_ms = 0.0
        self.text = ""
        self.timeline = None
        self.text_open = None
        self.text_closure = None
        self.text_gate = None
        self.text_curves = None      # multi-dim viseme curves (v1.6.0)
        self._viseme = {"open": 0.0, "round": 0.0, "wide": 0.0,
                        "close": 0.0, "teeth": 0.0, "width": 1.0}
        self._char_index = -1
        self._char = ""
        self._text_pos = 0.0
        marks_path = os.path.splitext(wav_path)[0] + ".marks.json"
        try:
            if os.path.exists(marks_path):
                with open(marks_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                marks = meta.get("marks", [])
                self.text = str(meta.get("text", "") or "")
                tl = meta.get("timeline")
                if not (isinstance(tl, dict) and tl.get("units")) and self.text:
                    tl = textdrive_mod.build_text_timeline(self.text, marks, self.duration)
                if isinstance(tl, dict) and tl.get("units"):
                    self.timeline = tl
                    self.text_curves = textdrive_mod.timeline_viseme_curves(tl, len(self.env))
                    self.text_open = self.text_curves["open"]
                    self.text_closure = self.text_curves["close"]
                    self.text_gate = self.text_curves["gate"]
                self.gate = build_speech_gate(marks, self.sr, self.n, len(self.env))
                self.has_marks = self.gate is not None
                self.marks_shift_ms = float(meta.get("marks_shift_ms", 0.0) or 0.0)
                for attr, key in (("viseme", "visemes"), ("closure", "closures")):
                    vals = meta.get(key)
                    if isinstance(vals, list) and len(vals) >= 4:
                        arr = np.zeros(len(self.env), dtype=np.float32)
                        m = min(len(vals), len(arr))
                        arr[:m] = np.asarray(vals[:m], dtype=np.float32)
                        setattr(self, attr, arr)
        except Exception as e:
            print("[playback] marks load failed:", e)
        self.t0 = 0.0
        self.finished = False
        self.audio_ok = False
        self._stream = None
        self._preroll = int(self.PREROLL_SEC * self.sr)
        self._cursor = -self._preroll      # negative = still in pre-roll silence
        self._played = -self._preroll      # samples handed to the device (incl. pre-roll)
        self._latency_sec = 0.0            # measured device latency (callback -> DAC)
        self._src_lock = threading.Lock()
        self._mouth = 0.0
        self._energy = 0.0
        self._finished_at = 0.0
        self._audible_pos = 0              # last audible sample position (for status)
        self._clock_anchor_pos = -self._preroll
        self._clock_anchor_time = 0.0      # perf_counter at the latest audio callback
        self._clock_callback_frames = 0

    # ------------------------------------------------------------------ audio callback
    def _callback(self, outdata, frames, time_info, status):
        callback_now = time.perf_counter()
        # Measure how long this buffer will wait before it is heard.
        try:
            dac = float(time_info.outputBufferDacTime)
            cur = float(time_info.currentTime)
            if dac > cur and dac - cur < 1.0:
                self._latency_sec = dac - cur
        except Exception:
            pass
        with self._src_lock:
            outdata[:] = 0
            if self.stop_evt.is_set():
                return
            written = 0
            while written < frames:
                if self._cursor < 0:                       # pre-roll silence
                    take = min(frames - written, -self._cursor)
                    self._cursor += take
                    self._played += take
                    written += take
                    continue
                if self._cursor >= self.n:
                    if self.loop and self.n > 0:
                        self._cursor = 0
                        continue
                    break
                take = min(frames - written, self.n - self._cursor)
                seg = self.samples[self._cursor:self._cursor + take]
                if self.gain != 1.0:
                    seg = np.clip(seg * self.gain, -1.0, 1.0)
                outdata[written:written + take, 0] = seg
                self._cursor += take
                self._played += take
                written += take
            # Trailing silence is also on the output timeline.  Without this,
            # _played stopped at the final speech sample and playback could
            # neither close on the true tail clock nor reach its finish mark.
            if written < frames:
                self._played += frames - written
            # _played includes this complete callback buffer, none of which is
            # audible yet.  Anchor behind both that block and the DAC latency,
            # then let _positions interpolate smoothly between callbacks.
            latency = self._latency_sec if self._latency_sec > 0.0 else 0.03
            self._clock_anchor_pos = lipsync_mod.audible_clock_position(
                self._played, frames, latency, self.sr)
            self._clock_anchor_time = callback_now
            self._clock_callback_frames = frames

    def _positions(self, elapsed: float, now: float | None = None):
        """Return (audible_pos, mouth_pos) on a continuous audio master clock."""
        settings = get_lipsync_settings()
        now = time.perf_counter() if now is None else now
        with self._src_lock:
            if self.audio_ok:
                if self._clock_anchor_time > 0.0:
                    audible = int(round(
                        self._clock_anchor_pos
                        + max(0.0, now - self._clock_anchor_time) * self.sr))
                else:
                    # Before the first callback there is no reliable DAC anchor.
                    latency = self._latency_sec
                    if latency <= 0.0 and self._stream is not None:
                        try:
                            latency = float(self._stream.latency)
                        except Exception:
                            latency = 0.0
                    if latency <= 0.0:
                        latency = 0.03
                    audible = int(round(lipsync_mod.audible_clock_position(
                        self._played, 1024, latency, self.sr)))
            else:
                audible = int((elapsed - self.PREROLL_SEC) * self.sr)
        advance = int(settings["offset_ms"] * self.sr / 1000.0)
        return audible, audible + advance, settings

    def drive_mode(self, settings: dict | None = None) -> tuple[str, str]:
        """(effective_mode, fallback_reason). Text drive is the default;
        audio envelope is only a fallback when there is no text timeline
        (uploaded audio) or the user switched it off."""
        settings = settings or get_lipsync_settings()
        if settings.get("drive_mode", "text") != "text":
            return "audio", "已手动切换为音频驱动"
        if self.timeline is None:
            return "audio", "无播报文字（上传音频），音频驱动回退"
        return "text", ""

    def _curve_at(self, curve, pos_samples: int, shift_ms: float = 0.0):
        if curve is None:
            return None
        idx = int((pos_samples - shift_ms * self.sr / 1000.0) * 100.0 / self.sr)
        if self.loop and len(curve) > 0:
            idx %= len(curve)
        idx = max(0, min(len(curve) - 1, idx))
        return float(curve[idx])

    def run(self):
        self.t0 = time.perf_counter()
        prev_now = self.t0
        if self.speak and sd is not None:
            try:
                self._stream = sd.OutputStream(samplerate=self.sr, channels=1, dtype="float32",
                                               blocksize=1024, callback=self._callback)
                self._stream.start()
                self.audio_ok = True
            except Exception as e:
                print("[playback] audio output unavailable, silent clock:", e)
                self._stream = None
                self.audio_ok = False
        try:
            while not self.stop_evt.is_set():
                now = time.perf_counter()
                elapsed = now - self.t0
                audible, mouth_pos, settings = self._positions(elapsed, now=now)
                self._audible_pos = audible
                if not self.loop and audible >= self.n + int(0.05 * self.sr):
                    self.finished = True
                    self._finished_at = time.time()
                    break
                mode_eff, _reason = self.drive_mode(settings)
                # Text position on the same master clock as the mouth lookup:
                # highlight and mouth always refer to the same character.
                tpos = mouth_pos / float(self.sr) - self.marks_shift_ms / 1000.0
                if self.loop and self.duration > 0:
                    tpos = tpos % self.duration
                self._text_pos = tpos
                unit = textdrive_mod.unit_at(self.timeline, tpos) if self.timeline else None
                self._char_index = int(unit["index"]) if unit else -1
                self._char = str(unit["ch"]) if unit else ""
                if mouth_pos < 0:
                    target = 0.0
                    vis_target = {"open": 0.0, "round": 0.0, "wide": 0.0, "close": 0.0,
                                  "teeth": 0.0, "width": settings.get("mouth_width", 1.0)}
                    val = 0.0
                    gate = 0.0
                elif mode_eff == "text":
                    # Mouth shape comes from the character being spoken;
                    # audio loudness (val) is NOT used for the mouth.
                    # Multi-dim viseme: round/wide shape the lips, not just open.
                    vis = {}
                    for k in ("open", "round", "wide", "close", "teeth"):
                        curve = (self.text_curves or {}).get(k)
                        vis[k] = self._curve_at(curve, mouth_pos, self.marks_shift_ms) or 0.0
                    gate = self._curve_at(self.text_gate, mouth_pos, self.marks_shift_ms)
                    gate = 0.0 if gate is None else gate
                    vis_target = textdrive_mod.text_viseme_target(vis, gate, settings)
                    target = vis_target["open"]
                    val = vis["open"] * gate  # head micro-motion energy only
                else:
                    val = self._curve_at(self.env, mouth_pos) or 0.0
                    gate = self._curve_at(self.gate, mouth_pos, self.marks_shift_ms)
                    gate = 1.0 if gate is None else gate
                    pose = self._curve_at(self.viseme, mouth_pos, self.marks_shift_ms)
                    closure = self._curve_at(self.closure, mouth_pos, self.marks_shift_ms) or 0.0
                    target = lipsync_mod.mouth_target(val, gate, pose, closure, settings)
                    # audio fallback has no phoneme shape: neutral lips
                    vis_target = {"open": target, "round": 0.0, "wide": 0.15,
                                  "close": closure, "teeth": 0.0,
                                  "width": settings.get("mouth_width", 1.0)}
                dt = max(0.004, min(0.06, now - prev_now))
                prev_now = now
                # Compute each channel once and keep the jaw on the same target.
                # Bilabials and pauses use the fast closure path in smooth_viseme
                # instead of the slow generic release that blurred short sounds.
                self._viseme = lipsync_mod.smooth_viseme(self._viseme, vis_target, dt, settings)
                self._mouth = self._viseme["open"]
                self._energy += (val * gate - self._energy) * (1.0 - math.exp(-dt / 0.14))

                # Natural idle + speech micro-motion: slow layered drift, no rigid sine bob.
                t = now
                calm = 1.0 - 0.55 * self._energy
                yaw = (0.11 * math.sin(t * 0.29 + 0.4) + 0.06 * math.sin(t * 0.13 + 1.7)) * calm \
                      + self._energy * (0.075 * math.sin(t * 0.83 + 0.2) + 0.035 * math.sin(t * 1.57 + 1.1))
                pitch = (0.055 * math.sin(t * 0.23 + 2.0) + 0.035 * math.sin(t * 0.41 + 0.6)) * calm \
                        + self._energy * (0.06 * math.sin(t * 1.9 + 0.5) - 0.02)
                roll = 0.018 * math.sin(t * 0.17 + 0.9)
                pts = mouth_pos / float(self.sr)
                if self.loop and self.duration > 0:
                    pts = pts % self.duration
                self._set_params(mouth=self._mouth, viseme=dict(self._viseme),
                                 energy=self._energy, blink=0.0,
                                 yaw=yaw, pitch=pitch, roll=roll,
                                 pts=pts, utterance_id=self.utterance_id,
                                 speaking=bool(mouth_pos >= 0))
                time.sleep(0.008)
        finally:
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass

    def status(self) -> dict:
        pos = self._audible_pos / float(self.sr) if self.sr else 0.0
        if self.loop and self.duration > 0:
            pos = pos % self.duration
        else:
            pos = max(0.0, min(pos, self.duration))
        return {"label": self.label, "progress": round(pos / self.duration, 3) if self.duration else 0,
                "position": round(pos, 2), "duration": round(self.duration, 2), "loop": self.loop,
                "audio_ok": self.audio_ok, "word_sync": self.has_marks, "viseme": self.viseme is not None,
                "drive_mode": self.drive_mode()[0],
                "drive_mode_setting": get_lipsync_settings().get("drive_mode", "text"),
                "drive_fallback_reason": self.drive_mode()[1],
                "text": self.text, "char_index": self._char_index, "char": self._char,
                "text_estimated": bool(self.timeline and self.timeline.get("estimated")),
                "device_latency_ms": round(self._latency_sec * 1000.0, 1),
                "marks_shift_ms": round(self.marks_shift_ms, 1)}


# --------------------------------------------------------------------------- video / face tracking
class VideoDriver(BaseDriver):
    kind = "video"

    def __init__(self, source: str, path: str | None = None, camera_name: str | None = None,
                 display_name: str = "", loop: bool = True):
        super().__init__()
        self.source = source  # "file" | "camera"
        self.path = path
        self.camera_name = camera_name
        self.display_name = display_name
        self.loop = loop
        self.label = "视频驱动"
        self.face_found = False
        self.progress = 0.0
        self.track_label = "准备中"
        self._preview_jpeg = b""
        self._preview_seq = 0
        self._preview_cond = threading.Condition()
        self._face_x = 0.5
        self._blink_base = None
        self._pitch_base = None
        self._mouth = 0.0
        self._blink = 0.0
        self._yaw = 0.0
        self._pitch = 0.0
        self._roll = 0.0
        self._proc_frames = 0
        self._proc_fps = 0.0
        self._proc_t0 = time.time()
        self._proc_win: list[float] = []
        self._last_params_emit = 0.0

    def wait_preview(self, last_seq: int, timeout: float = 1.0):
        with self._preview_cond:
            if self._preview_seq == last_seq:
                self._preview_cond.wait(timeout)
            return self._preview_jpeg, self._preview_seq

    def status(self) -> dict:
        return {"label": self.track_label, "face_found": self.face_found, "progress": round(self.progress, 3),
                "fps": round(self._proc_fps, 1), "source": self.source, "name": self.display_name,
                "error": self.error}

    def get_anim(self, now: float) -> dict:
        with self._params_lock:
            return dict(self.params)

    # ---- source helpers
    def _iter_frames(self):
        if self.source == "camera":
            ff = find_ffmpeg()
            if not ff:
                raise RuntimeError("未找到 ffmpeg，无法打开摄像头")
            vf = ("hflip,scale=640:360:force_original_aspect_ratio=decrease,"
                  "pad=640:360:(ow-iw)/2:(oh-ih)/2")
            cmd = [ff, "-hide_banner", "-loglevel", "error", "-f", "dshow", "-rtbufsize", "32M",
                   "-i", f"video={self.camera_name}", "-vf", vf, "-r", "15",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    stdin=subprocess.DEVNULL, **_hidden_kwargs())
            self._proc = proc
            fsize = 640 * 360 * 3
            try:
                while not self.stop_evt.is_set():
                    buf = proc.stdout.read(fsize)
                    if not buf or len(buf) < fsize:
                        break
                    frame = np.frombuffer(buf, np.uint8).reshape(360, 640, 3).copy()
                    yield frame, None, 15.0
            finally:
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            return

        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise RuntimeError("视频文件无法读取，请更换 MP4 / MOV / WebM 格式")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if not (4 <= fps <= 60):
            fps = 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._total_frames = total
        self._video_fps = fps
        start = time.perf_counter()
        idx = 0
        try:
            while not self.stop_evt.is_set():
                ok, frame = cap.read()
                if not ok:
                    if not self.loop:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    idx = 0
                    start = time.perf_counter()
                    ok, frame = cap.read()
                    if not ok:
                        break
                # pace the video at real time (max ~16 processed fps)
                idx += 1
                if total > 0:
                    self.progress = (idx % max(total, 1)) / float(total)
                # drop frames when source fps is high to keep CPU low
                ahead = (idx / fps) - (time.perf_counter() - start)
                if ahead < -0.05 and self.loop:
                    # fell behind (e.g. heavy load): resync clock a bit
                    pass
                yield frame, idx, fps
                target = (idx / fps)
                delay = target - (time.perf_counter() - start)
                if delay > 0.003:
                    if self.stop_evt.wait(min(delay, 0.2)):
                        break
        finally:
            cap.release()

    @staticmethod
    def _letterbox(frame, W=640, H=360):
        h, w = frame.shape[:2]
        if (w, h) == (W, H):
            return frame
        s = min(W / w, H / h)
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        r = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((H, W, 3), np.uint8)
        x0, y0 = (W - nw) // 2, (H - nh) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = r
        return canvas

    def run(self):
        self.label = "视频驱动"
        try:
            det = cv2.FaceDetectorYN.create(MODEL_PATH, "", (640, 360), 0.6, 0.3, 5000)
        except Exception as e:
            self.error = f"人脸模型加载失败：{e}"
            return

        prev_gray = None
        last_preview_t = 0.0
        last_tick = time.perf_counter()
        last_idx = None
        try:
            for frame_raw, idx, fps in self._iter_frames():
                if self.stop_evt.is_set():
                    break
                now = time.perf_counter()
                dt = max(0.005, min(0.2, now - last_tick))
                last_tick = now
                frame = self._letterbox(frame_raw)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # detect
                face = None
                try:
                    det.setInputSize((640, 360))
                    _, faces = det.detect(frame)
                    if faces is not None and len(faces) > 0:
                        face = max(faces, key=lambda f: float(f[-1]))
                except Exception:
                    face = None

                t = time.time()
                if face is not None:
                    self.face_found = True
                    bx, by, bw, bh = [float(v) for v in face[:4]]
                    lm = face[4:14].reshape(5, 2).astype(np.float32)
                    eye_r, eye_l, nose, m_r, m_l = lm
                    eye_mid = (eye_l + eye_r) / 2.0
                    eye_dist = max(20.0, float(np.linalg.norm(eye_l - eye_r)))
                    mouth_c = (m_l + m_r) / 2.0
                    mouth_w = max(16.0, float(abs(m_l[0] - m_r[0])))

                    # ---- mouth opening from oral-cavity darkness inside mouth ROI
                    rx0 = int(max(0, mouth_c[0] - 0.34 * mouth_w))
                    rx1 = int(min(640, mouth_c[0] + 0.34 * mouth_w))
                    ry0 = int(max(0, mouth_c[1] - 0.03 * bh - 2))
                    ry1 = int(min(360, mouth_c[1] + 0.20 * bh))
                    raw_mouth = 0.0
                    if rx1 - rx0 >= 6 and ry1 - ry0 >= 4:
                        roi = frame[ry0:ry1, rx0:rx1]
                        vch = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 2]
                        # weight central columns to ignore lip corners
                        wgt = max(1, int((rx1 - rx0) * 0.12))
                        core = vch[:, wgt:-wgt] if vch.shape[1] > 2 * wgt + 4 else vch
                        dark_frac = float((core < 92).mean())
                        if dark_frac >= 0.022:
                            raw_mouth = float(np.clip((dark_frac - 0.012) / 0.20, 0.0, 1.0)) ** 0.85
                    a_att, a_rel = 1 - math.exp(-dt / 0.025), 1 - math.exp(-dt / 0.065)
                    self._mouth += (raw_mouth - self._mouth) * (a_att if raw_mouth > self._mouth else a_rel)
                    if self._mouth < 0.02 and raw_mouth == 0.0:
                        self._mouth = 0.0

                    # ---- blink from eye-region darkness (iris disappears under eyelid)
                    blink_raw = 0.0
                    ratios = []
                    for ex, ey in (eye_r, eye_l):
                        ex0, ex1 = int(max(0, ex - 0.25 * eye_dist)), int(min(640, ex + 0.25 * eye_dist))
                        ey0, ey1 = int(max(0, ey - 0.15 * eye_dist)), int(min(360, ey + 0.15 * eye_dist))
                        if ex1 - ex0 > 4 and ey1 - ey0 > 4:
                            eg = gray[ey0:ey1, ex0:ex1]
                            ratios.append(float((eg < 70).mean()))
                    if ratios:
                        ratio = float(np.mean(ratios))
                        if self._blink_base is None:
                            self._blink_base = ratio
                        if self._blink_base > 0.075:
                            blink_raw = 1.0 if ratio < 0.64 * self._blink_base else 0.0
                            if ratio > 0.80 * self._blink_base:
                                self._blink_base = 0.94 * self._blink_base + 0.06 * ratio
                    b_att, b_rel = 1 - math.exp(-dt / 0.02), 1 - math.exp(-dt / 0.07)
                    self._blink += (blink_raw - self._blink) * (b_att if blink_raw > self._blink else b_rel)
                    if self._blink < 0.01:
                        self._blink = 0.0

                    # ---- head pose from facial landmarks
                    yaw_raw = float(np.clip((nose[0] - eye_mid[0]) / (0.38 * eye_dist), -1.0, 1.0))
                    pitch_ratio = float((nose[1] - eye_mid[1]) / eye_dist)
                    if self._pitch_base is None:
                        self._pitch_base = pitch_ratio
                    else:
                        self._pitch_base = 0.995 * self._pitch_base + 0.005 * pitch_ratio
                    pitch_raw = float(np.clip((pitch_ratio - self._pitch_base) / 0.16, -1.0, 1.0))
                    roll_raw = float(np.clip(math.atan2(eye_l[1] - eye_r[1], eye_l[0] - eye_r[0]), -0.55, 0.55))
                    s = 1 - math.exp(-dt / 0.09)
                    self._yaw += (yaw_raw - self._yaw) * s
                    self._pitch += (pitch_raw - self._pitch) * s
                    self._roll += (roll_raw - self._roll) * s
                    self._face_x = 0.5 * self._face_x + 0.5 * ((bx + bw / 2.0) / 640.0)
                    energy = min(1.0, 0.26 + 0.58 * raw_mouth + 0.12 * abs(self._yaw))
                    self.track_label = "已锁定人脸 · 口型同步中"
                    self._set_params(mouth=self._mouth, blink=self._blink, yaw=self._yaw, pitch=self._pitch,
                                     roll=self._roll, energy=energy, face_found=True)

                    # draw tracking preview
                    dbg = frame.copy()
                    cv2.rectangle(dbg, (int(bx), int(by)), (int(bx + bw), int(by + bh)), (88, 230, 150), 2)
                    cv2.rectangle(dbg, (rx0, ry0), (rx1, ry1), (70, 205, 255), 1)
                    for (px, py) in lm:
                        cv2.circle(dbg, (int(px), int(py)), 3, (70, 205, 255), -1)
                    cv2.putText(dbg, "TRACKING", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (88, 230, 150), 2, cv2.LINE_AA)
                else:
                    self.face_found = False
                    if prev_gray is not None:
                        small_now = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
                        small_prev = cv2.resize(prev_gray, (160, 90), interpolation=cv2.INTER_AREA)
                        motion = float(np.abs(small_now.astype(np.float32) - small_prev.astype(np.float32)).mean()) / 255.0
                        energy = float(np.clip(motion * 12.0, 0.0, 1.0))
                        target_m = float(np.clip(energy * 0.55 * (0.65 + 0.35 * abs(math.sin(t * 9.0))), 0.0, 0.6))
                    else:
                        energy, target_m = 0.0, 0.0
                    s = 1 - math.exp(-dt / 0.12)
                    self._mouth += (target_m - self._mouth) * (1 - math.exp(-dt / 0.05) if target_m > self._mouth else 1 - math.exp(-dt / 0.15))
                    self._blink += (0.0 - self._blink) * s
                    self._yaw += (0.0 - self._yaw) * s
                    self._pitch += (0.0 - self._pitch) * s
                    self._roll += (0.0 - self._roll) * s
                    self.track_label = "未检测到人脸 · 动作律动中"
                    self._set_params(mouth=self._mouth, blink=0.0, yaw=self._yaw, pitch=self._pitch,
                                     roll=self._roll, energy=energy, face_found=False)
                    dbg = frame.copy()
                    cv2.putText(dbg, "NO FACE - MOTION MODE", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56,
                                (70, 205, 255), 2, cv2.LINE_AA)
                prev_gray = gray

                # fps stats
                self._proc_frames += 1
                self._proc_win.append(now)
                cut = now - 1.5
                while self._proc_win and self._proc_win[0] < cut:
                    self._proc_win.pop(0)
                self._proc_fps = len(self._proc_win) / 1.5

                # preview jpeg (~12 fps)
                if now - last_preview_t >= 0.07:
                    last_preview_t = now
                    ok, buf = cv2.imencode(".jpg", cv2.resize(dbg, (480, 270)), [cv2.IMWRITE_JPEG_QUALITY, 72])
                    if ok:
                        with self._preview_cond:
                            self._preview_jpeg = buf.tobytes()
                            self._preview_seq += 1
                            self._preview_cond.notify_all()
        except Exception as e:
            self.error = f"视频驱动中断：{e}"
            print("[video]", self.error)
        finally:
            self._set_params(mouth=0.0, blink=0.0, energy=0.0)


# --------------------------------------------------------------------------- manager
class DriverManager:
    def __init__(self):
        self._lock = threading.RLock()
        self.driver: BaseDriver | None = None
        self.mode = "idle"
        self.source = ""
        self.loading = False
        self.last_error = ""
        self._status_cache = "待机"
        self.video: VideoDriver | None = None

    def _cleanup_current(self):
        d, self.driver = self.driver, None
        if d is not None:
            d.stop()
            d.join_quiet(1.0)
        self.video = None
        self.mode = "idle"
        self.source = ""

    def stop(self):
        with self._lock:
            self._cleanup_current()
            self.last_error = ""
            self.loading = False

    def _install(self, drv: BaseDriver, mode: str, source: str):
        with self._lock:
            self._cleanup_current()
            self.driver = drv
            self.mode = mode
            self.source = source
            self.last_error = ""
            drv.start()

    def start_mic(self, device: int | None, sensitivity: float = 1.0):
        if sd is None:
            raise RuntimeError("缺少 sounddevice 运行库")
        drv = MicDriver(device, sensitivity)
        self._install(drv, "audio", "mic")

    def start_playback(self, wav_path: str, loop: bool, label: str, speak: bool = True,
                       gain: float = 1.0, utterance_id: str = ""):
        drv = PlaybackDriver(wav_path, loop=loop, label=label, speak=speak, gain=gain,
                             utterance_id=utterance_id)
        if drv.duration < 0.2:
            raise RuntimeError("音频太短，无法播放")
        self._install(drv, "audio", "playback")
        return drv

    def start_video_file(self, path: str, display_name: str, loop: bool = True):
        drv = VideoDriver("file", path=path, display_name=display_name, loop=loop)
        self._install(drv, "video", "file")
        self.video = drv

    def start_video_camera(self, name: str):
        drv = VideoDriver("camera", camera_name=name, display_name=name, loop=True)
        self._install(drv, "video", "camera")
        self.video = drv

    def get_anim(self, now: float) -> dict:
        d = self.driver
        idle = {"mouth": 0.0, "blink": 0.0, "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "energy": 0.0, "face_found": False,
                "pts": None, "utterance_id": "", "speaking": False}
        if d is None:
            return idle
        # detect finished/error drivers
        if d.error:
            self.last_error = d.error
            with self._lock:
                self._cleanup_current()
            return idle
        if d.kind == "playback" and getattr(d, "finished", False):
            with self._lock:
                if self.driver is d:
                    self._cleanup_current()
            return idle
        p = d.get_anim(now)
        out = dict(idle)
        out.update({k: p.get(k, idle[k]) for k in idle})
        # neural lip engine lookup keys (v1.7.0); absent for mic/video/idle
        for k in ("viseme", "pts", "utterance_id", "speaking"):
            if k in p:
                out[k] = p[k]
        return out

    def status(self) -> dict:
        d = self.driver
        st = {"mode": self.mode, "source": self.source, "loading": self.loading, "error": self.last_error,
              "label": "待机", "level": 0.0}
        if d is not None:
            try:
                st.update(d.status())
                if d.error:
                    st["error"] = d.error
            except Exception:
                pass
        return st


def list_cameras() -> list[str]:
    ff = find_ffmpeg()
    if not ff:
        return []
    try:
        r = subprocess.run([ff, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                           capture_output=True, timeout=15, **_hidden_kwargs())
        text = (r.stderr or b"").decode("utf-8", "ignore")
    except Exception:
        return []
    skip = ("todesk", "tblive", "webcastmate", "obs", "云镜", "virtual", "steam", "manycam", "xsplit", "droidcam")
    names = []
    for m in re.finditer(r'"([^"]+)"\s+\((video|none|audio)\)', text):
        name, kind = m.group(1), m.group(2)
        if kind not in ("video", "none"):
            continue
        if any(k in name.lower() for k in skip):
            continue
        if name not in names:
            names.append(name)
    return names