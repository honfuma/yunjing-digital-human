# -*- coding: utf-8 -*-
"""云镜数字人 · 神经网络口型引擎（MuseTalk 1.5，v2.0.0 神经口型优化）。

架构（见《神经网络口型本地化方案.md》）：
- 云镜主进程 Python 3.11，**不 import torch**；神经推理跑在独立
  Python 3.10 venv（``<root>/neural-venv``）的子进程里
  （``python -m core.neural_worker``，见 core/neural_worker.py）。
- 主进程与子进程之间：stdin/stdout JSON Lines 传控制命令，
  帧数据走 ``runtime/`` 下的 mmap 环形文件传 BGRA 帧（槽位复用 +
  frame_ack 背压），避免 25fps × ~4MB 帧走管道。
- MuseTalkBackend 是真正调用官方管线的代码，**只应在 neural venv
  子进程中实例化**；所有 torch/musetalk import 都延迟到方法内，
  主进程 import 本模块零重依赖（numpy 亦延迟导入）。
- 任何一环失败（无模型/无 venv/子进程崩溃/连续欠载）都干净回退
  文字驱动精灵口型，直播永不黑屏。

目录约定（root = 云镜程序根目录）：
    <root>/models/                  MuseTalk 权重（必需集约 4.39GB）
    <root>/neural-venv/             Python 3.10 独立环境
    <root>/neural-engine/MuseTalk/  MuseTalk 官方源码
    <root>/runtime/neural_cache/<cache_key>/  形象预计算缓存
    <root>/runtime/neural_frames.mmap         帧环形文件
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import mmap
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import wave
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class NeuralError(RuntimeError):
    """神经引擎通用错误（message 面向用户可读）。"""


class NeuralUnavailableError(NeuralError):
    """环境/模型/依赖缺失：应回退精灵口型并提示安装。"""


class NeuralWorkerError(NeuralError):
    """推理子进程崩溃/协议错误。主进程捕获后本句回退，不带崩直播。"""


class NeuralTimeoutError(NeuralWorkerError):
    """子进程命令超时。"""


# ---------------------------------------------------------------------------
# 目录约定
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NeuralPaths:
    root: Path

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def venv_dir(self) -> Path:
        return self.root / "neural-venv"

    @property
    def venv_python(self) -> Path:
        if os.name == "nt":
            return self.venv_dir / "Scripts" / "python.exe"
        return self.venv_dir / "bin" / "python"

    @property
    def source_dir(self) -> Path:
        """MuseTalk 官方源码目录。"""
        return self.root / "neural-engine" / "MuseTalk"

    @property
    def runtime_dir(self) -> Path:
        return self.root / "runtime"

    @property
    def cache_dir(self) -> Path:
        return self.runtime_dir / "neural_cache"

    @property
    def mmap_path(self) -> Path:
        return self.runtime_dir / "neural_frames.mmap"

    @property
    def worker_log(self) -> Path:
        return self.runtime_dir / "neural_worker.log"


def neural_paths(root: str | Path) -> NeuralPaths:
    return NeuralPaths(Path(root).expanduser().resolve()
                       if str(root) else Path.cwd())


# ---------------------------------------------------------------------------
# 模型清单：只含推理必需项（不含 v1.0 权重与训练用 syncnet，省约 3.9GB）。
# size/sha256 来自 HuggingFace API（2026-12-29 核实）。
# 注意：官方 download_weights.bat 把 VAE 下到 sd-vae-ft-mse/，而
# load_all_model 读 models/sd-vae/，云镜统一落到 sd-vae/。
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelFile:
    rel_path: str          # 相对 models/ 的路径
    repo: str              # HuggingFace 仓库
    repo_file: str         # 仓库内文件路径
    size: int              # 字节
    sha256: Optional[str] = None


MODEL_MANIFEST: tuple[ModelFile, ...] = (
    ModelFile("musetalkV15/unet.pth", "TMElyralab/MuseTalk",
              "musetalkV15/unet.pth", 3_400_074_924,
              "7ebf6c98c181e20838e4c0054e96e944ac60d5d692cc01db42839fe11b787007"),
    ModelFile("musetalkV15/musetalk.json", "TMElyralab/MuseTalk",
              "musetalkV15/musetalk.json", 748),
    ModelFile("sd-vae/diffusion_pytorch_model.bin", "stabilityai/sd-vae-ft-mse",
              "diffusion_pytorch_model.bin", 334_707_217,
              "1b4889b6b1d4ce7ae320a02dedaeff1780ad77d415ea0d744b476155c6377ddc"),
    ModelFile("sd-vae/config.json", "stabilityai/sd-vae-ft-mse",
              "config.json", 547),
    ModelFile("whisper/pytorch_model.bin", "openai/whisper-tiny",
              "pytorch_model.bin", 151_095_027,
              "9607f98a2b22d9e229ae43c52ecea79dcede9e0c5cfae67e8da6eda86d8aac1d"),
    ModelFile("whisper/config.json", "openai/whisper-tiny", "config.json", 1983),
    ModelFile("whisper/preprocessor_config.json", "openai/whisper-tiny",
              "preprocessor_config.json", 184_990),
    ModelFile("dwpose/dw-ll_ucoco_384.pth", "yzd-v/DWPose",
              "dw-ll_ucoco_384.pth", 406_878_486,
              "0d9408b13cd863c4e95a149dd31232f88f2a12aa6cf8964ed74d7d97748c7a07"),
    ModelFile("face-parse-bisent/79999_iter.pth",
              "ManyOtherFunctions/face-parse-bisent", "79999_iter.pth",
              53_289_463,
              "468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567"),
    ModelFile("face-parse-bisent/resnet18-5c106cde.pth",
              "ManyOtherFunctions/face-parse-bisent",
              "resnet18-5c106cde.pth", 46_827_520,
              "5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8"),
)

TOTAL_DOWNLOAD_BYTES = sum(m.size for m in MODEL_MANIFEST)


class EngineState(Enum):
    UNAVAILABLE = "unavailable"    # 无模型/无显卡/依赖缺失 → 精灵回退
    READY = "ready"                # 可用
    DEGRADED = "degraded"          # 可用但帧率/显存不足 → 预渲染缓冲模式
    FAILED = "failed"              # 运行时出错 → 本场直播回退并告警


@dataclass
class ProbeResult:
    state: EngineState
    reasons: list[str] = field(default_factory=list)
    gpu_name: Optional[str] = None
    vram_gb: Optional[float] = None
    missing_files: list[str] = field(default_factory=list)
    corrupt_files: list[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return self.state in (EngineState.READY, EngineState.DEGRADED)

    def to_dict(self) -> dict:
        return {
            "state": self.state.value,
            "usable": self.usable,
            "reasons": list(self.reasons),
            "gpu_name": self.gpu_name,
            "vram_gb": self.vram_gb,
            "missing_files": list(self.missing_files),
            "corrupt_files": list(self.corrupt_files),
            "download_bytes": TOTAL_DOWNLOAD_BYTES,
        }


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_model_files(models_dir: str | Path,
                      verify_hash: bool = False) -> tuple[list[str], list[str]]:
    """返回 (缺失文件, 损坏文件)。默认只查存在与大小，verify_hash 查 sha256。"""
    root = Path(models_dir)
    missing, corrupt = [], []
    for m in MODEL_MANIFEST:
        p = root / m.rel_path
        if not p.is_file():
            missing.append(m.rel_path)
            continue
        if p.stat().st_size != m.size:
            corrupt.append(m.rel_path)
            continue
        if verify_hash and m.sha256 and sha256_file(p) != m.sha256:
            corrupt.append(m.rel_path)
    return missing, corrupt


def probe_engine(models_dir: str | Path,
                 min_vram_gb: float = 6.0) -> ProbeResult:
    """探测神经引擎是否可用。torch 只在独立 venv 里存在，
    主进程探测不到 torch 是正常情况（子进程模式下由子进程自报，
    模型齐全时标记 DEGRADED 待确认，仍 usable）。"""
    missing, corrupt = check_model_files(models_dir)
    reasons: list[str] = []
    if missing:
        reasons.append(f"模型文件缺失 {len(missing)} 个")
    if corrupt:
        reasons.append(f"模型文件损坏 {len(corrupt)} 个（大小不符，需重下）")

    gpu_name = vram_gb = None
    if importlib.util.find_spec("torch") is None:
        reasons.append("当前进程无 torch（预期走独立 venv 子进程）")
    else:  # pragma: no cover - 主进程无 torch 时不执行
        try:
            import torch  # type: ignore
            if not torch.cuda.is_available():
                reasons.append("torch 存在但 CUDA 不可用")
            else:
                gpu_name = torch.cuda.get_device_name(0)
                vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
                if vram_gb < min_vram_gb:
                    reasons.append(f"显存 {vram_gb:.1f}GB 低于下限 {min_vram_gb}GB")
        except Exception as exc:
            reasons.append(f"torch 探测失败: {exc}")

    if missing or corrupt:
        state = EngineState.UNAVAILABLE
    elif gpu_name is None:
        state = EngineState.DEGRADED
    elif vram_gb is not None and vram_gb < 8.0:
        state = EngineState.DEGRADED
        reasons.append("显存 <8GB：使用预渲染缓冲 + 小 batch")
    else:
        state = EngineState.READY
    return ProbeResult(state, reasons, gpu_name, vram_gb, missing, corrupt)


# ---------------------------------------------------------------------------
# 形象预计算缓存
# 官方 realtime 管线 preparation：对形象帧序列做人脸 landmark/bbox、
# VAE latent 编码、face-parsing mask，之后逐帧只跑 UNet+VAE decoder。
# 云镜形象是静态精灵：先生成待机循环帧（呼吸/眨眼/微摆头，正反乒乓），
# 再做同样的预计算；缓存键绑定形象素材哈希+参数，素材变了自动失效。
# 落盘：runtime/neural_cache/<cache_key>/frames/NNNN.png（BGRA）
#       runtime/neural_cache/<cache_key>/manifest.json
#       runtime/neural_cache/<cache_key>/prep.pt（worker torch.save 产物）
# ---------------------------------------------------------------------------


def avatar_cache_key(avatar_id: str, sprite_files: list[str | Path],
                     scale: float = 1.0, bbox_shift: int = 0,
                     extra_margin: int = 10, parsing_mode: str = "jaw") -> str:
    h = hashlib.sha256()
    h.update(f"{avatar_id}|{scale}|{bbox_shift}|{extra_margin}|{parsing_mode}".encode())
    for fp in sprite_files or []:
        p = Path(fp)
        h.update(p.name.encode())
        if p.is_file():
            h.update(str(p.stat().st_size).encode())
            with p.open("rb") as f:
                h.update(f.read(1 << 16))  # 头部采样，够区分素材版本
    return h.hexdigest()[:16]


@dataclass
class AvatarPrep:
    """一个形象的预计算产物（官方 Avatar.prepare_material 的等价物）。"""
    avatar_id: str
    cache_key: str
    frame_count: int                 # 待机循环帧数（乒乓后）
    latents: Any = None              # vae.get_latents_for_unet 逐帧 latent
    coords: Any = None               # get_landmark_and_bbox 的脸部 bbox 列表
    masks: Any = None                # get_image_prepare_material 的解析 mask
    mask_coords: Any = None
    frames: Any = None               # 原始 BGRA 帧列表（融合底图，含 alpha）
    shape: Optional[tuple] = None    # (h, w, 4) BGRA
    cache_hit: bool = False
    ready: bool = False


def pingpong(frames: list) -> list:
    """正反乒乓拼接实现无缝待机循环：[0..n-1] + [n-2..1]。"""
    if len(frames) <= 1:
        return list(frames)
    return list(frames) + list(frames[-2:0:-1])


def _write_png_bgra(path: Path, frame: Any) -> None:
    """把 BGRA ndarray 写成 PNG（保留 alpha）。优先 cv2，退 PIL 通道交换。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    try:
        import cv2  # type: ignore
        if not cv2.imwrite(str(tmp), frame):
            raise NeuralError(f"写入帧 PNG 失败: {path}")
    except ImportError:
        import numpy as np
        from PIL import Image
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[2] != 4:
            raise NeuralError(f"idle_frames 须为 BGRA ndarray，得到 shape={arr.shape}")
        rgba = arr[:, :, [2, 1, 0, 3]]
        Image.fromarray(rgba, "RGBA").save(str(tmp))
    os.replace(tmp, path)


def write_idle_frames(cache_dir: str | Path, cache_key: str,
                      avatar_id: str, idle_frames: list) -> dict:
    """把 idle_frames（BGRA ndarray 或 PNG 路径）落盘到缓存目录。

    已有同 key 且帧数/形状一致的 manifest 时直接复用（不重写）。
    返回 manifest dict。idle_frames 为空但缓存已存在时返回已有 manifest。
    """
    cdir = Path(cache_dir) / cache_key
    frames_dir = cdir / "frames"
    manifest_path = cdir / "manifest.json"
    existing = None
    if manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing = None
    if not idle_frames:
        if existing and existing.get("cache_key") == cache_key:
            return existing
        raise NeuralUnavailableError(
            "没有待机帧可预计算（idle_frames 为空且无缓存），请先生成形象待机帧")

    shape = None
    first = idle_frames[0]
    if hasattr(first, "shape"):
        shape = tuple(int(x) for x in first.shape)
    if (existing and existing.get("cache_key") == cache_key
            and existing.get("idle_frame_count") == len(idle_frames)
            and (shape is None or tuple(existing.get("shape") or ()) == shape)
            and frames_dir.is_dir()
            and len(list(frames_dir.glob("*.png"))) >= len(idle_frames)):
        return existing

    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.png"):
        old.unlink()
    for i, frame in enumerate(idle_frames):
        dst = frames_dir / f"{i:04d}.png"
        if isinstance(frame, (str, Path)):
            src = Path(frame)
            if not src.is_file():
                raise NeuralUnavailableError(f"待机帧文件不存在: {src}")
            shutil.copyfile(src, dst)
            if shape is None:
                shape = _png_shape(dst)
        else:
            if shape is None and hasattr(frame, "shape"):
                shape = tuple(int(x) for x in frame.shape)
            _write_png_bgra(dst, frame)
    manifest = {
        "cache_key": cache_key,
        "avatar_id": avatar_id,
        "idle_frame_count": len(idle_frames),
        "frame_count": len(pingpong(list(idle_frames))),
        "shape": list(shape) if shape else None,
        "channel_order": "BGRA",
        "created_at": time.time(),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    return manifest


def _png_shape(path: Path) -> Optional[tuple]:
    try:
        import cv2  # type: ignore
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is not None:
            if img.ndim == 2:
                return (int(img.shape[0]), int(img.shape[1]), 1)
            return tuple(int(x) for x in img.shape)
    except ImportError:
        pass
    try:
        from PIL import Image
        with Image.open(path) as im:
            return (im.height, im.width, len(im.getbands()))
    except Exception:
        return None


def read_cached_frames(cache_dir: str | Path, cache_key: str) -> tuple[list, dict]:
    """读缓存 PNG 帧（BGRA ndarray 列表）+ manifest。worker 侧使用。"""
    cdir = Path(cache_dir) / cache_key
    manifest_path = cdir / "manifest.json"
    if not manifest_path.is_file():
        raise NeuralUnavailableError(f"形象缓存不存在: {cdir}（请先 prepare_avatar）")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = sorted((cdir / "frames").glob("*.png"))
    if not files:
        raise NeuralUnavailableError(f"形象缓存无帧文件: {cdir / 'frames'}")
    frames = []
    try:
        import cv2  # type: ignore
        import numpy as np
        for fp in files:
            img = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise NeuralError(f"读取缓存帧失败: {fp}")
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
            elif img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            frames.append(np.ascontiguousarray(img))
    except ImportError:
        import numpy as np
        from PIL import Image
        for fp in files:
            rgba = np.asarray(Image.open(fp).convert("RGBA"))
            frames.append(np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]]))
    return frames, manifest


# ---------------------------------------------------------------------------
# alpha 保留融合：MuseTalk 融合只产出 BGR，云镜精灵帧是 BGRA，
# 融合结果必须把原始 alpha 原样带回（透明/绿幕兼容）。
# ---------------------------------------------------------------------------


def blend_preserve_alpha(original_bgra: Any, redrawn_bgr: Any,
                         mask: Any = None) -> Any:
    """把重绘 BGR（或 BGRA，alpha 被忽略）按 mask 融回原帧，保留原 alpha。

    mask: None=整帧替换 BGR；或 [h,w] / [h,w,1] 浮点 0..1 / uint8 0..255。
    返回新的 BGRA ndarray（不修改入参）。
    """
    import numpy as np
    orig = np.asarray(original_bgra)
    if orig.ndim != 3 or orig.shape[2] != 4:
        raise NeuralError(f"original 须为 BGRA，得到 shape={orig.shape}")
    red = np.asarray(redrawn_bgr)
    if red.ndim != 3 or red.shape[2] not in (3, 4) or red.shape[:2] != orig.shape[:2]:
        raise NeuralError(
            f"redrawn 须为同尺寸 BGR/BGRA，得到 shape={red.shape} vs {orig.shape}")
    # 一次分配写满 4 通道，避免 orig.copy() 后再整帧覆盖 BGR 的重复带宽。
    out = np.empty_like(orig)
    red_bgr = red[:, :, :3]
    if mask is None:
        if red_bgr.dtype == np.uint8:
            out[:, :, :3] = red_bgr
        else:
            out[:, :, :3] = np.clip(red_bgr, 0, 255).astype(np.uint8)
    else:
        m = np.asarray(mask)
        if m.ndim == 3:
            m = m[:, :, 0]
        # 只在 mask>0 的包围盒内做浮点混合：直播里人脸只占画面一小块，
        # 原先对 1080P 整帧 float32 计算（每帧 ~24MB 临时内存）太浪费。
        mf = m.astype(np.float32)
        if mf.max(initial=0) > 1.0:
            mf /= 255.0
        mf = np.clip(mf, 0.0, 1.0)
        rows = np.flatnonzero(mf.max(axis=1) > 0.0)
        cols = np.flatnonzero(mf.max(axis=0) > 0.0)
        out[:, :, :3] = orig[:, :, :3]
        if rows.size and cols.size:
            # 连续外扩 1 像素，避免边缘半透明像素被截断
            r0, r1 = max(0, int(rows[0]) - 1), min(mf.shape[0], int(rows[-1]) + 2)
            c0, c1 = max(0, int(cols[0]) - 1), min(mf.shape[1], int(cols[-1]) + 2)
            mr = mf[r0:r1, c0:c1, None]
            base = orig[r0:r1, c0:c1, :3].astype(np.float32)
            src = red_bgr[r0:r1, c0:c1].astype(np.float32)
            out[r0:r1, c0:c1, :3] = np.clip(
                base * (1.0 - mr) + src * mr, 0, 255).astype(np.uint8)
    out[:, :, 3] = orig[:, :, 3]   # alpha 永远来自原帧
    return out


def composite_face_bgra(original_bgra: Any, face_bgr: Any, face_box: Any,
                        mask: Any, crop_box: Any) -> Any:
    """把重绘人脸 ROI 融回 BGRA 原帧并保留原 alpha（单次整帧拷贝 + 局部混合）。

    与官方 blending.get_image_blending + blend_preserve_alpha 语义一致，
    但不再把 1080P 整帧转 PIL RGB、贴回、再转回 numpy（原先每帧多次
    整帧拷贝 + 两次全图 RGB/BGR 翻转，是 CPU 侧主要瓶颈之一）。
    """
    import numpy as np
    orig = np.asarray(original_bgra)
    if orig.ndim != 3 or orig.shape[2] != 4:
        raise NeuralError(f"original 须为 BGRA，得到 shape={orig.shape}")
    face = np.asarray(face_bgr)
    height, width = orig.shape[:2]
    x, y, x1, y1 = [int(v) for v in face_box]
    x_s, y_s, x_e, y_e = [int(v) for v in crop_box]
    out = orig.copy()                      # alpha 已随整帧保留
    fx0 = max(x, x_s, 0)
    fy0 = max(y, y_s, 0)
    fx1 = min(x1, x_e, width)
    fy1 = min(y1, y_e, height)
    if fx1 <= fx0 or fy1 <= fy0:
        return out
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[:, :, 0]
    mx0, my0 = fx0 - x_s, fy0 - y_s
    mx1, my1 = mx0 + (fx1 - fx0), my0 + (fy1 - fy0)
    if mx0 < 0 or my0 < 0 or mx1 > m.shape[1] or my1 > m.shape[0]:
        return out
    alpha = m[my0:my1, mx0:mx1].astype(np.float32)
    if alpha.size == 0 or float(alpha.max(initial=0)) <= 0.0:
        return out
    if alpha.max(initial=0) > 1.0:
        alpha /= 255.0
    alpha = np.clip(alpha, 0.0, 1.0)[:, :, None]
    fh, fw = fy1 - fy0, fx1 - fx0
    src_face = face[fy0 - y:fy0 - y + fh, fx0 - x:fx0 - x + fw, :3]
    if src_face.shape[0] != fh or src_face.shape[1] != fw:
        return out
    base = orig[fy0:fy1, fx0:fx1, :3].astype(np.float32)
    src = src_face.astype(np.float32)
    out[fy0:fy1, fx0:fx1, :3] = np.clip(
        base * (1.0 - alpha) + src * alpha, 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# 静音帧跳过：TTS 的句间停顿/标点静音不需要跑 UNet+VAE，
# 直接复用待机精灵帧（嘴自然闭合），把算力留给真正有声音的帧。
# ---------------------------------------------------------------------------


def detect_silent_frames(wav_path: str | Path, fps: int = 25,
                         rel_db: float = -34.0, abs_db: float = -50.0,
                         min_run: int = 2) -> list[bool]:
    """按帧 RMS 标出静音帧。只把连续 >= min_run 帧的静音段记为可跳过，
    避免单个弱辅音/气口被误判；相对阈值锚定本句最响帧，适配不同 TTS 音量。"""
    import numpy as np
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= (1 << 23), v - (1 << 24), v)
        x = v.astype(np.float32) / float(1 << 23)
    elif sw == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
    else:
        raise NeuralError(f"不支持的 WAV 采样位宽: {sw * 8}bit")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    hop = max(1, int(sr / max(1, int(fps))))
    total = max(1, int(round((len(x) / float(sr) if sr else 0.0) * fps)))
    if x.size == 0:
        return [True] * total
    rms = np.zeros(total, dtype=np.float32)
    for i in range(total):
        seg = x[i * hop:(i + 1) * hop]
        if seg.size:
            rms[i] = float(np.sqrt(np.mean(seg * seg)))
    peak = float(rms.max())
    if peak <= 1e-7:
        return [True] * total
    thr = max(peak * (10.0 ** (rel_db / 20.0)), 10.0 ** (abs_db / 20.0))
    flags = [bool(v < thr) for v in rms]
    out = list(flags)
    i = 0
    while i < total:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j < total and flags[j]:
            j += 1
        if (j - i) < max(1, int(min_run)):
            for k in range(i, j):
                out[k] = False
        i = j
    return out


def active_batch_positions(start: int, count: int,
                           silent_flags: Optional[list[bool]]) -> list[int]:
    """当前 batch 内需要送 UNet 的本地下标（静音帧为 []）。"""
    if not silent_flags:
        return list(range(count))
    n = len(silent_flags)
    return [k for k in range(count)
            if start + k >= n or not silent_flags[start + k]]


# ---------------------------------------------------------------------------
# 逐帧推理队列：生产者（推理线程）→ 消费者（renderer 取帧）
# 每帧带目标播出时刻（相对本句音频起点秒），过期帧直接丢弃。
# ---------------------------------------------------------------------------


@dataclass
class NeuralFrame:
    pts: float          # 相对本句音频起点的播出时刻（秒）
    image: Any          # 重绘后的精灵帧（BGRA ndarray）
    seq: int = 0


class FrameRingBuffer:
    def __init__(self, fps: int = 25, start_buffer_frames: int = 12,
                 max_buffer_frames: int = 250):
        self.fps = fps
        self.start_buffer_frames = start_buffer_frames
        self._q: "queue.Queue[NeuralFrame]" = queue.Queue(maxsize=max_buffer_frames)
        self._seq = 0
        self._lock = threading.Lock()
        self.dropped_late = 0
        self.underruns = 0
        self.put_count = 0

    def put(self, pts: float, image: Any) -> bool:
        with self._lock:
            frame = NeuralFrame(pts=pts, image=image, seq=self._seq)
            self._seq += 1
        try:
            self._q.put_nowait(frame)
            self.put_count += 1
            return True
        except queue.Full:
            return False

    @property
    def buffered(self) -> int:
        return self._q.qsize()

    @property
    def can_start_audio(self) -> bool:
        """预渲染缓冲达到起播水位（默认 12 帧 ≈ 0.48s @25fps）。"""
        return self.buffered >= self.start_buffer_frames

    def wait_buffer(self, timeout: float,
                    min_frames: Optional[int] = None) -> bool:
        """等缓冲达到 min_frames（默认起播水位），超时返回 False。"""
        need = self.start_buffer_frames if min_frames is None else min_frames
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if self.buffered >= need:
                return True
            remain = deadline - time.monotonic()
            if remain <= 0:
                return self.buffered >= need
            time.sleep(min(0.01, remain))

    def take_for_time(self, now_pts: float,
                      max_lateness: float = 0.12) -> Optional[NeuralFrame]:
        """取与当前音频时刻最近的帧；迟到超过 max_lateness 的丢弃。

        25 fps 神经帧送给 30 fps 渲染时，以半个神经帧（20 ms）为切换
        阈值，在上一个和下一个候选中选择更近者。旧的整帧阈值会系统性地
        多选未来帧，造成口型领先发音且误差随渲染相位来回跳动。
        返回 None 表示本帧应回退精灵口型。
        """
        best: Optional[NeuralFrame] = None
        switch_threshold = 0.5 / self.fps
        while True:
            try:
                frame = self._q.get_nowait()
            except queue.Empty:
                break
            if frame.pts < now_pts - max_lateness:
                self.dropped_late += 1
                continue
            best = frame
            if frame.pts >= now_pts - switch_threshold:
                break
        if best is None:
            self.underruns += 1
        return best

    def clear(self) -> None:
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                return


# ---------------------------------------------------------------------------
# 回退策略 + 掉帧降级阶梯
# ① 缓冲水位持续低 → 请求上调 batch 提吞吐（显存允许时）
# ② 仍不足 → 输出 25→20fps（口型帧复用）
# ③ 连续欠载 25 帧（约 1s）→ 本句剩余回退精灵，下一句重试
# ④ 连续 3 句失败 → 本场禁用神经引擎
# ---------------------------------------------------------------------------


class FallbackPolicy:
    def __init__(self, max_consecutive_underruns: int = 25,
                 max_failed_utterances: int = 3):
        self.max_consecutive_underruns = max_consecutive_underruns
        self.max_failed_utterances = max_failed_utterances
        self._consec_underruns = 0
        self._failed_utterances = 0
        self._failure_counted = False
        self.utterance_fallback = False
        self.session_disabled = False

    @property
    def consecutive_underruns(self) -> int:
        return self._consec_underruns

    @property
    def failed_utterances(self) -> int:
        return self._failed_utterances

    def on_frame_ok(self) -> None:
        self._consec_underruns = 0

    def on_underrun(self) -> bool:
        """记录一次欠载，返回是否应立即回退精灵。"""
        self._consec_underruns += 1
        if self._consec_underruns >= self.max_consecutive_underruns:
            self.on_utterance_failure()
        return self.utterance_fallback

    def on_utterance_failure(self) -> None:
        """本句失败（欠载达阈/子进程崩溃等），每句只计一次。"""
        if self._failure_counted:
            self.utterance_fallback = True
            return
        self._failure_counted = True
        self.utterance_fallback = True
        self._failed_utterances += 1
        if self._failed_utterances >= self.max_failed_utterances:
            self.session_disabled = True

    def on_utterance_start(self) -> None:
        self._consec_underruns = 0
        self._failure_counted = False
        self.utterance_fallback = False

    def on_utterance_success(self) -> None:
        self._failed_utterances = 0
        self._consec_underruns = 0


@dataclass
class DegradeAction:
    level: int = 0                 # 0 正常 1 batch上调 2 20fps复用 3 本句回退
    output_fps: int = 25
    requested_batch: Optional[int] = None
    reuse_last_frame: bool = False
    fallback: bool = False
    reason: str = ""


class DegradationController:
    """可测的降级阶梯。NeuralLipEngine 每帧/每次欠载时喂观测值，
    按返回动作执行（上调 batch、20fps 复用上一帧、本句回退）。"""

    def __init__(self, policy: Optional[FallbackPolicy] = None,
                 base_batch: int = 8, max_batch: int = 16,
                 start_buffer_frames: int = 12, fps: int = 25,
                 low_watermark_streak: int = 3):
        self.policy = policy or FallbackPolicy()
        self.base_batch = base_batch
        self.max_batch = max(base_batch, max_batch)
        self.start_buffer_frames = start_buffer_frames
        self.fps = fps
        self.low_watermark_streak = low_watermark_streak
        self.level = 0
        self.current_batch = base_batch
        self._low_streak = 0
        self._batch_requested_for: Optional[int] = None

    def reset_utterance(self) -> None:
        self.level = 0
        self._low_streak = 0
        self._batch_requested_for = None
        # batch 不自动降回：吞吐不足是持续状态，下一句直接用大 batch

    @property
    def output_fps(self) -> int:
        return 20 if self.level >= 2 else self.fps

    def observe(self, buffered: int, *, underrun: bool = False,
                frame_ok: bool = False) -> DegradeAction:
        if frame_ok:
            self.policy.on_frame_ok()
        if underrun:
            self.policy.on_underrun()
        if self.policy.utterance_fallback:
            self.level = 3
            return DegradeAction(level=3, output_fps=self.output_fps,
                                 fallback=True,
                                 reason="连续欠载达阈，本句回退精灵口型")
        # 缓冲水位：低于起播水位一半视为低水位
        if buffered < max(1, self.start_buffer_frames // 2):
            self._low_streak += 1
        else:
            self._low_streak = 0
            if self.level in (1, 2) and buffered >= self.start_buffer_frames:
                self.level = 0   # 缓冲恢复到起播水位 → 解除降级
        action = DegradeAction(level=self.level, output_fps=self.output_fps)
        if self._low_streak >= self.low_watermark_streak and self.level == 0:
            self.level = 1
            action.level = 1
            action.reason = "缓冲水位持续偏低，请求上调 batch"
            if self.current_batch < self.max_batch:
                self.current_batch = min(self.max_batch,
                                         self.current_batch + 4)
                action.requested_batch = self.current_batch
        # 欠载累计到 5 次或缓冲见底且已上调过 batch → 20fps 复用
        if self.level == 1 and (self.policy.consecutive_underruns >= 5
                                or buffered == 0 and underrun):
            self.level = 2
            action.level = 2
            action.output_fps = 20
            action.reuse_last_frame = True
            action.reason = "吞吐仍不足，降为 20fps 复用口型帧"
        elif self.level >= 2:
            action.level = self.level
            action.output_fps = 20
            action.reuse_last_frame = True
        return action

    def status(self) -> dict:
        return {
            "level": self.level,
            "output_fps": self.output_fps,
            "current_batch": self.current_batch,
            "low_watermark_streak": self._low_streak,
            "consecutive_underruns": self.policy.consecutive_underruns,
            "failed_utterances": self.policy.failed_utterances,
        }


# ---------------------------------------------------------------------------
# 推理后端接口
# ---------------------------------------------------------------------------


class NeuralBackend:
    """后端协议：prepare_avatar 做预计算，infer_utterance 把整句音频
    的重绘帧按 pts=i/25 顺序写入 FrameRingBuffer（可在音频起播前预渲染）。

    可选能力（子类按需实现，引擎以 getattr 探测）：
    set_batch(n) / cancel() / benchmark(wav, prep) / shutdown() / ping()
    """

    batch_size: int = 8

    def prepare_avatar(self, avatar_id: str, idle_frames: list,
                       cache_key: Optional[str] = None,
                       sprite_files: Optional[list] = None) -> AvatarPrep:
        raise NotImplementedError

    def infer_utterance(self, prep: AvatarPrep, wav_path: str,
                        out: FrameRingBuffer,
                        cancel: threading.Event,
                        utterance_id: Optional[str] = None,
                        frame_sink: Optional[Callable[[float, Any], bool]] = None
                        ) -> int:
        """返回写入帧数。cancel 置位时尽快停止（切产品/插播打断）。
        frame_sink 给定时帧交给它（worker 写 mmap 用），否则写入 out。"""
        raise NotImplementedError


def _emit(out: FrameRingBuffer,
          frame_sink: Optional[Callable[[float, Any], bool]],
          pts: float, image: Any) -> bool:
    if frame_sink is not None:
        return bool(frame_sink(pts, image))
    return out.put(pts=pts, image=image)


class MockBackend(NeuralBackend):
    """单元测试与无显卡开发用：按 25fps 生成占位帧（或 BGRA 数组）。"""

    def __init__(self, fps: int = 25, frame_delay: float = 0.0,
                 frame_shape: Optional[tuple] = None):
        self.fps = fps
        self.frame_delay = frame_delay
        self.frame_shape = frame_shape   # 给定则产 BGRA ndarray，否则字符串
        self.batch_size = 8
        self.prepared: Optional[AvatarPrep] = None
        self.infer_calls = 0

    def set_batch(self, n: int) -> None:
        self.batch_size = int(n)

    def prepare_avatar(self, avatar_id: str, idle_frames: list,
                       cache_key: Optional[str] = None,
                       sprite_files: Optional[list] = None) -> AvatarPrep:
        shape = self.frame_shape
        if shape is None and idle_frames and hasattr(idle_frames[0], "shape"):
            shape = tuple(int(x) for x in idle_frames[0].shape)
        prep = AvatarPrep(avatar_id=avatar_id,
                          cache_key=cache_key or "mock",
                          frame_count=len(pingpong(list(idle_frames))) if idle_frames else 0,
                          shape=shape, ready=True)
        self.prepared = prep
        return prep

    def infer_utterance(self, prep: AvatarPrep, wav_path: str,
                        out: FrameRingBuffer,
                        cancel: threading.Event,
                        utterance_id: Optional[str] = None,
                        frame_sink: Optional[Callable[[float, Any], bool]] = None,
                        duration_sec: float = 1.0) -> int:
        self.infer_calls += 1
        n = int(duration_sec * self.fps)
        written = 0
        for i in range(n):
            if cancel.is_set():
                break
            if self.frame_delay:
                time.sleep(self.frame_delay)
            if self.frame_shape:
                import numpy as np
                img = np.zeros(self.frame_shape, dtype=np.uint8)
                img[:, :, 3] = 255
                img[0, 0, 0] = i % 256
            else:
                img = f"frame-{i}"
            if _emit(out, frame_sink, i / self.fps, img):
                written += 1
        return written

    def benchmark(self, wav_path: str, prep: Optional[AvatarPrep] = None) -> dict:
        t0 = time.monotonic()
        buf = FrameRingBuffer(fps=self.fps)
        frames = self.infer_utterance(prep or self.prepared, wav_path, buf,
                                      threading.Event(), duration_sec=1.0)
        elapsed = max(1e-6, time.monotonic() - t0)
        return {"fps": frames / elapsed, "vram_mb": 0.0,
                "first_frame_ms": 0.0, "frames": frames, "mock": True}


# ---------------------------------------------------------------------------
# MuseTalkBackend：真实官方管线。只在 neural venv 子进程实例化。
# 对应关系（官方 TMElyralab/MuseTalk scripts/realtime_inference.py）：
#   load_models      -> musetalk.utils.utils.load_all_model
#                       + AudioProcessor + WhisperModel + FaceParsing
#   prepare_avatar   -> Avatar.prepare_material
#                       (get_landmark_and_bbox / vae.get_latents_for_unet /
#                        get_image_prepare_material)
#   infer_utterance  -> Avatar.inference
#                       (get_audio_feature / get_whisper_chunk / datagen /
#                        pe + unet.model 单步 / vae.decode_latents /
#                        get_image_blending 融合回原帧保留 alpha)
# 官方多处用相对路径读 models/（VAE、face-parse-bisent、dwpose），
# 因此 load 前 chdir 到 root（models/ 所在目录），子进程内保持。
# ---------------------------------------------------------------------------

_IMPORT_HINTS = {
    "torch": "torch 未安装或损坏：请在安装向导中重装依赖（torch 2.0.1+cu118）",
    "cv2": "opencv-python 未安装：请重装神经依赖",
    "numpy": "numpy 未安装：请重装神经依赖",
    "transformers": "transformers 未安装：请重装神经依赖",
    "diffusers": "diffusers 未安装：请重装神经依赖",
    "mmcv": "mmcv 未安装（Windows 难点）：请用 openmim 重装 mmcv==2.0.1",
    "mmdet": "mmdet 未安装：请用 openmim 重装 mmdet==3.1.0",
    "mmpose": "mmpose 未安装：请用 openmim 重装 mmpose==1.1.0",
    "librosa": "librosa 未安装：请重装神经依赖",
    "musetalk": "MuseTalk 源码缺失：应位于 neural-engine/MuseTalk，请重新下载源码",
}


def _import_or_raise(modname: str):
    try:
        return __import__(modname, fromlist=["*"])
    except Exception as exc:
        root_mod = modname.split(".")[0]
        hint = _IMPORT_HINTS.get(root_mod, f"请重装神经依赖（缺 {root_mod}）")
        raise NeuralUnavailableError(
            f"导入 {modname} 失败：{exc}。{hint}") from exc


class MuseTalkBackend(NeuralBackend):
    def __init__(self, models_dir: str | Path, batch_size: int = 8,
                 fps: int = 25, use_float16: bool = True,
                 root: Optional[str | Path] = None,
                 source_dir: Optional[str | Path] = None,
                 cache_dir: Optional[str | Path] = None,
                 device: str = "cuda", bbox_shift: int = 0,
                 extra_margin: int = 10, parsing_mode: str = "jaw",
                 skip_silence: bool = True, silence_rel_db: float = -34.0,
                 dejitter: float = 0.25, face_sharpen: float = 0.2):
        self.models_dir = Path(models_dir)
        self.root = Path(root) if root else self.models_dir.parent
        paths = neural_paths(self.root)
        self.source_dir = Path(source_dir) if source_dir else paths.source_dir
        self.cache_dir = Path(cache_dir) if cache_dir else paths.cache_dir
        self.batch_size = int(batch_size)   # 8GB 显存建议 4~8，官方默认 20
        self.fps = int(fps)                 # 模型按 25fps 训练
        self.use_float16 = bool(use_float16)  # 8GB 必须 fp16
        self.device = device
        self.bbox_shift = int(bbox_shift)
        self.extra_margin = int(extra_margin)   # v15 官方默认 10
        self.parsing_mode = parsing_mode        # v15 官方 "jaw"
        self.skip_silence = bool(skip_silence)  # 静音帧直接复用待机帧，省 UNet
        self.silence_rel_db = float(silence_rel_db)
        self.dejitter = float(dejitter)         # 相邻帧人脸结果时域平滑（0 关闭）
        self.face_sharpen = float(face_sharpen)  # 256→bbox 上采样后的轻度锐化
        self._loaded = False
        self._mods: dict[str, Any] = {}
        self._vae = self._unet = self._pe = None
        self._whisper = self._audio_processor = self._fp = None
        self._weight_dtype = None
        self._prep: Optional[AvatarPrep] = None
        self.last_infer_stats: dict = {}

    # -- 加载 ------------------------------------------------------------
    def _ensure_source_on_path(self) -> None:
        if not (self.source_dir / "musetalk").is_dir():
            raise NeuralUnavailableError(
                f"MuseTalk 源码不存在: {self.source_dir}。"
                "请在安装向导中下载源码到 neural-engine/MuseTalk，或继续用精灵口型")
        missing, corrupt = check_model_files(self.models_dir)
        if missing or corrupt:
            raise NeuralUnavailableError(
                f"模型文件不完整（缺失 {len(missing)}、损坏 {len(corrupt)}）："
                f"{(missing + corrupt)[:5]}。请先在安装向导下载模型")
        src = str(self.source_dir)
        if src not in sys.path:
            sys.path.insert(0, src)
        # MuseTalk 源码里的 ./models/... 相对路径：在源码目录建指向主 models 的链接（Windows Junction）
        link = self.source_dir / "models"
        if not link.exists():
            try:
                if os.name == "nt":
                    import _winapi
                    _winapi.CreateJunction(str(self.models_dir.resolve()), str(link))
                else:
                    os.symlink(self.models_dir.resolve(), link,
                               target_is_directory=True)
            except Exception:
                pass

    def load_models(self) -> None:
        """load_all_model + Whisper + FaceParsing，全部 fp16 / cuda。"""
        if self._loaded:
            return
        self._ensure_source_on_path()
        torch = _import_or_raise("torch")
        self._mods["torch"] = torch
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise NeuralUnavailableError(
                "CUDA 不可用：未检测到 NVIDIA 显卡或驱动过旧，"
                "请更新驱动后重试，或继续用精灵口型")
        if self.device.startswith("cuda"):
            # 推理提速：cuDNN benchmark 自动选最快卷积算法（实测比启发式快
            # 一个数量级）+ 允许 TF32；启动时用同 batch 形状预热一次，避免
            # 第一句/首次试播因首次算法搜索卡数秒。
            try:
                torch.backends.cudnn.benchmark = True
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            except Exception:
                pass
        # 官方相对路径同时读 models/ 与 ./musetalk/utils/...，必须以 MuseTalk 源码目录为 cwd；
        # 该目录下的 models 指向根目录 models（启动/下载时自动建立 Junction）。
        try:
            os.chdir(self.source_dir if (self.source_dir / "models").exists() else self.root)
        except OSError as exc:
            raise NeuralUnavailableError(f"无法切换到 MuseTalk 目录 {self.source_dir}: {exc}")
        utils = _import_or_raise("musetalk.utils.utils")
        audio_mod = _import_or_raise("musetalk.utils.audio_processor")
        try:
            from transformers import WhisperModel
        except Exception as exc:
            raise NeuralUnavailableError(
                f"导入 transformers.WhisperModel 失败：{exc}。{_IMPORT_HINTS['transformers']}")
        try:
            from musetalk.utils.face_parsing import FaceParsing
        except Exception as exc:
            raise NeuralUnavailableError(
                f"导入 FaceParsing 失败：{exc}。请确认 MuseTalk 源码完整且 "
                "models/face-parse-bisent 权重已下载")
        self._mods.update(utils=utils, audio=audio_mod)
        self._weight_dtype = torch.float16 if self.use_float16 else torch.float32
        try:
            # 官方: vae, unet, pe = load_all_model(unet_model_path, vae_type,
            #        unet_config, device)；vae_type="sd-vae" 读 models/sd-vae/
            self._vae, self._unet, self._pe = utils.load_all_model(
                unet_model_path=str(self.models_dir / "musetalkV15" / "unet.pth"),
                vae_type="sd-vae",
                unet_config=str(self.models_dir / "musetalkV15" / "musetalk.json"),
                device=self.device)
            if self.use_float16:
                # 官方 realtime: unet.model.half() / vae.vae.half() / pe.half()
                for obj in (getattr(self._unet, "model", None),
                            getattr(self._vae, "vae", None), self._pe):
                    if obj is not None and hasattr(obj, "half"):
                        obj.half()
            whisper_dir = str(self.models_dir / "whisper")
            self._audio_processor = audio_mod.AudioProcessor(
                feature_extractor_path=whisper_dir)
            self._whisper = WhisperModel.from_pretrained(whisper_dir).to(self.device)
            if self.use_float16:
                self._whisper = self._whisper.half()
            self._whisper.eval()
            for p in self._whisper.parameters():
                p.requires_grad = False
            # v15 jaw 模式官方参数
            self._fp = FaceParsing(left_cheek_width=90, right_cheek_width=90)
        except NeuralError:
            raise
        except Exception as exc:
            raise NeuralUnavailableError(
                f"MuseTalk 模型加载失败：{type(exc).__name__}: {exc}。"
                "常见原因：显存不足（关其他占显存程序）、权重损坏（重新下载校验）、"
                "依赖版本不匹配（重装神经依赖）") from exc
        # 首次推理前做一次同 batch 形状预热：触发 cuDNN benchmark 算法选择与
        # CUDA kernel 初始化，避免第一句直播/首次试播首帧卡 6~20 秒。
        self._warmup_cuda()
        self._loaded = True

    def _warmup_cuda(self) -> None:
        """加载完模型后用当前 batch 形状空跑一次 UNet+VAE，预热显卡算子。"""
        if not self.device.startswith("cuda"):
            return
        torch = self._mods.get("torch")
        if torch is None or self._unet is None or self._vae is None:
            return
        t0 = time.monotonic()
        # 音频链路预热：librosa 24k→16k 重采样（numba JIT）与 Whisper encoder
        # 在冷进程里首次调用要 6~10 秒，会直接拖慢第一句首帧；这里先用 0.5s
        # 静音 WAV 走一遍同路径。
        try:
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                wp = os.path.join(td, "warmup.wav")
                with wave.open(wp, "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(24000)
                    w.writeframes(b"\x00\x00" * 12000)
                feats, length = self._audio_processor.get_audio_feature(
                    wp, self._weight_dtype)
                chunk_fn = self._audio_processor.get_whisper_chunk
                params = inspect.signature(chunk_fn).parameters
                kw = {
                    "device": self.device,
                    "weight_dtype": self._weight_dtype,
                    "whisper": self._whisper,
                    "whisper_model": self._whisper,
                    "librosa_length": length,
                    "fps": self.fps,
                    "audio_padding_length_left": 2,
                    "audio_padding_length_right": 2,
                }
                kw = {k: v for k, v in kw.items()
                      if k in params and v is not None}
                with torch.inference_mode():
                    chunk_fn(feats, **kw)
            print(f"[warmup] audio ok in {time.monotonic()-t0:.1f}s",
                  file=sys.stderr, flush=True)
        except Exception as exc:
            print(f"[warmup] audio failed: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
        try:
            b = max(1, min(16, int(self.batch_size or 1)))
            lb_shape = (4, 32, 32)
            ts = torch.zeros((1,), dtype=torch.long, device=self.device)
            # 预热实际推理路径：固定 bs=1 的 VAE 解码 + 4 的倍数批形状
            # UNet（静音跳帧后主动 batch 会 pad 到 4/8/12/16，提前触发
            # cuDNN benchmark，避免重启后第一句试播/开播多等约 2 秒）
            warm_sizes = [b] + [x for x in (4, 8, 12, 16) if x != b]
            for bb in warm_sizes:
                wb = torch.zeros((bb, 50, 384), dtype=self._weight_dtype,
                                 device=self.device)
                lb = torch.zeros((bb, 8) + lb_shape[1:],
                                 dtype=self._unet.model.dtype, device=self.device)
                with torch.inference_mode():
                    af = self._pe(wb)
                    pred = self._unet.model(
                        lb, ts, encoder_hidden_states=af).sample
                    if bb == b:
                        # 预热实际推理使用的逐帧 VAE 解码路径（bs=1）
                        self._vae.decode_latents(pred[:1])
                _sync = getattr(getattr(torch, "cuda", None), "synchronize", None)
                if _sync is not None:
                    _sync()
                del wb, lb, af, pred
            print(f"[warmup] batch={b} shapes={warm_sizes} "
                  f"ok in {time.monotonic()-t0:.1f}s",
                  file=sys.stderr, flush=True)
        except Exception as exc:
            # 预热失败不影响正常推理，只是首帧稍慢
            print(f"[warmup] batch failed: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)

    def set_batch(self, n: int) -> None:
        self.batch_size = max(1, min(32, int(n)))

    def vram_mb(self) -> Optional[float]:
        torch = self._mods.get("torch")
        if torch is None or not self.device.startswith("cuda"):
            return None
        try:
            return torch.cuda.max_memory_allocated() / (1024 * 1024)
        except Exception:
            return None

    # -- 形象预计算 --------------------------------------------------------
    def prepare_avatar(self, avatar_id: str, idle_frames: list,
                       cache_key: Optional[str] = None,
                       sprite_files: Optional[list] = None) -> AvatarPrep:
        """Avatar.prepare_material 等价物，产物 torch.save 缓存、命中免重算。"""
        key = cache_key or avatar_cache_key(
            avatar_id, sprite_files or [],
            bbox_shift=self.bbox_shift, extra_margin=self.extra_margin,
            parsing_mode=self.parsing_mode)
        manifest = write_idle_frames(self.cache_dir, key, avatar_id,
                                     list(idle_frames or []))
        frames_bgra, manifest = read_cached_frames(self.cache_dir, key)
        # coords/latents/masks 只针对唯一待机帧列表生成；帧数必须与它们等长，
        # 不能拿乒乓扩展后的长度当循环周期（否则循环下标会越界）。
        n_frames = len(frames_bgra)
        shape = tuple(int(x) for x in frames_bgra[0].shape)
        prep_path = self.cache_dir / key / "prep.pt"

        self.load_models()
        torch = self._mods["torch"]
        # 缓存命中：键+形状+各表等长且与当前帧数一致才免重算
        if prep_path.is_file():
            try:
                saved = torch.load(str(prep_path), map_location="cpu")
                tables = [saved.get(k) for k in
                          ("latents", "coords", "masks", "mask_coords")]
                if (saved.get("cache_key") == key
                        and tuple(saved.get("shape") or ()) == shape
                        and all(isinstance(t, list) and len(t) == n_frames
                                for t in tables)):
                    prep = AvatarPrep(
                        avatar_id=avatar_id, cache_key=key,
                        frame_count=n_frames, latents=saved["latents"],
                        coords=saved["coords"], masks=saved["masks"],
                        mask_coords=saved["mask_coords"], frames=frames_bgra,
                        shape=shape, cache_hit=True, ready=True)
                    self._prep = prep
                    return prep
            except Exception:
                pass  # 缓存损坏 → 重算覆盖

        cv2 = _import_or_raise("cv2")
        preprocessing = _import_or_raise("musetalk.utils.preprocessing")
        blending = self._blending_module()
        # 官方 get_landmark_and_bbox 接收“图片路径列表”，内部 cv2.imread；
        # 直接传入已落盘的缓存 PNG，返回顺序与 manifest 一致。
        frame_files = [str(fp) for fp in
                       sorted((self.cache_dir / key / "frames").glob("*.png"))]
        try:
            coord_list, frame_list = preprocessing.get_landmark_and_bbox(
                frame_files, self.bbox_shift)
        except Exception as exc:
            raise NeuralUnavailableError(
                f"人脸 landmark/bbox 检测失败：{exc}。常见原因：dwpose 权重缺失、"
                "mmpose 未装好、形象图无人脸。已回退精灵口型") from exc
        # 官方对无脸帧用占位 bbox 后跳过 latent（会错位）；云镜用最近有效
        # bbox 填充，保证 latent/coords/masks/frames 四表等长对齐。
        coords = self._fill_invalid_coords(coord_list, shape)
        latents, masks, mask_coords = [], [], []
        crops = []
        for bbox, frame_bgr in zip(coords, frame_list):
            x1, y1, x2, y2 = [int(v) for v in bbox]
            y2 = min(frame_bgr.shape[0], y2 + self.extra_margin)  # v15
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                raise NeuralUnavailableError(
                    f"脸部裁剪为空 bbox={bbox}，形象素材可能无人脸，已回退精灵口型")
            crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LANCZOS4)
            crops.append(crop)
            mask, crop_box = blending.get_image_prepare_material(
                frame_bgr, [x1, y1, x2, y2], fp=self._fp, mode=self.parsing_mode)
            masks.append(mask)
            mask_coords.append(crop_box)
        # 批量 VAE 编码（4 帧/批）比逐帧 encode 少大量内核启动，首轮预计算更快
        latents = self._encode_latents_batched(crops)
        prep = AvatarPrep(avatar_id=avatar_id, cache_key=key,
                          frame_count=n_frames, latents=latents,
                          coords=coords, masks=masks, mask_coords=mask_coords,
                          frames=frames_bgra, shape=shape, cache_hit=False,
                          ready=True)
        if len(coords) != n_frames or len(latents) != n_frames:
            raise NeuralUnavailableError(
                f"预计算表长不一致：frames={n_frames} coords={len(coords)} "
                f"latents={len(latents)}，请清理该形象缓存后重试")
        try:
            cpu_latents = [t.detach().cpu() if hasattr(t, "detach") else t
                           for t in latents]
            tmp = prep_path.with_suffix(".tmp.pt")
            torch.save({"cache_key": key, "avatar_id": avatar_id,
                        "shape": shape, "frame_count": n_frames,
                        "latents": cpu_latents, "coords": coords,
                        "masks": masks, "mask_coords": mask_coords}, str(tmp))
            os.replace(tmp, prep_path)
        except Exception:
            pass  # 缓存写失败不影响本次使用
        self._prep = prep
        return prep

    def _encode_latents_batched(self, crops: list, batch_size: int = 4) -> list:
        """把多张 256x256 人脸裁剪批量送 VAE 编码；任一异常回退逐帧官方路径。"""
        torch = self._mods.get("torch")
        if torch is None or not crops:
            return [self._vae.get_latents_for_unet(c) for c in crops]
        try:
            out = []
            for i in range(0, len(crops), max(1, int(batch_size))):
                chunk = crops[i:i + batch_size]
                masked = torch.cat(
                    [self._vae.preprocess_img(c, half_mask=True) for c in chunk], dim=0)
                ref = torch.cat(
                    [self._vae.preprocess_img(c, half_mask=False) for c in chunk], dim=0)
                with torch.no_grad():
                    lat_masked = self._vae.encode_latents(masked)
                    lat_ref = self._vae.encode_latents(ref)
                    both = torch.cat([lat_masked, lat_ref], dim=1)
                out.extend([t.contiguous() for t in both.split(1, dim=0)])
            return out
        except Exception:
            return [self._vae.get_latents_for_unet(c) for c in crops]

    @staticmethod
    def _fill_invalid_coords(coord_list: list, shape: tuple) -> list:
        def valid(b) -> bool:
            try:
                x1, y1, x2, y2 = [int(v) for v in b]
            except Exception:
                return False
            return x2 > x1 and y2 > y1
        coords = [tuple(int(v) for v in b) if valid(b) else None
                  for b in coord_list]
        if all(c is None for c in coords):
            raise NeuralUnavailableError(
                "形象帧未检测到人脸，无法预计算神经口型，已回退精灵口型")
        last = next(c for c in coords if c is not None)
        out = []
        for c in coords:
            if c is None:
                out.append(last)
            else:
                out.append(c)
                last = c
        return out

    def _blending_module(self):
        # 不同版本 get_image_blending 在 utils.blending 或 utils.utils
        for name in ("musetalk.utils.blending", "musetalk.utils.utils"):
            try:
                mod = __import__(name, fromlist=["*"])
                if hasattr(mod, "get_image_blending") and \
                        hasattr(mod, "get_image_prepare_material"):
                    return mod
            except Exception:
                continue
        raise NeuralUnavailableError(
            "MuseTalk 源码缺 get_image_blending/get_image_prepare_material，"
            "源码不完整，请重新下载到 neural-engine/MuseTalk")

    # -- 逐句推理 ----------------------------------------------------------
    def infer_utterance(self, prep: AvatarPrep, wav_path: str,
                        out: FrameRingBuffer,
                        cancel: threading.Event,
                        utterance_id: Optional[str] = None,
                        frame_sink: Optional[Callable[[float, Any], bool]] = None
                        ) -> int:
        """Avatar.inference 等价物：whisper chunk → datagen 组批 →
        UNet 单步 → VAE decode → 融合回原帧保留 alpha，pts=i/25。"""
        if prep is None or not prep.ready:
            raise NeuralUnavailableError("形象尚未预计算，无法神经推理")
        if not Path(wav_path).is_file():
            raise NeuralUnavailableError(f"音频文件不存在: {wav_path}")
        self.load_models()
        torch = self._mods["torch"]
        cv2 = _import_or_raise("cv2")
        utils = self._mods["utils"]

        t_audio0 = time.monotonic()
        feat = self._audio_processor.get_audio_feature(wav_path,
                                                       self._weight_dtype)
        if isinstance(feat, (tuple, list)) and len(feat) == 2:
            whisper_feature, librosa_length = feat
        else:  # 旧版只返回特征
            whisper_feature, librosa_length = feat, None
        chunk_fn = self._audio_processor.get_whisper_chunk
        kwargs: dict[str, Any] = {}
        params = inspect.signature(chunk_fn).parameters
        candidates = {
            "device": self.device,
            "weight_dtype": self._weight_dtype,
            "whisper": self._whisper,
            "whisper_model": self._whisper,
            "librosa_length": librosa_length,
            "fps": self.fps,
            "audio_padding_length_left": 2,
            "audio_padding_length_right": 2,
        }
        for k, v in candidates.items():
            if k in params and v is not None:
                kwargs[k] = v
        whisper_chunks = chunk_fn(whisper_feature, **kwargs)
        audio_ms = (time.monotonic() - t_audio0) * 1000.0

        datagen = utils.datagen
        dparams = inspect.signature(datagen).parameters
        dkwargs = {}
        if "delay_frame" in dparams:
            dkwargs["delay_frame"] = 0
        if "device" in dparams:
            dkwargs["device"] = self.device
        total = len(whisper_chunks)
        # 静音帧计划：只跳过连续 >=2 帧的静音段，其余帧正常神经重绘
        silent: Optional[list[bool]] = None
        if self.skip_silence and total:
            try:
                silent = detect_silent_frames(
                    wav_path, fps=self.fps, rel_db=self.silence_rel_db)
                if len(silent) < total:
                    silent = silent + [False] * (total - len(silent))
                elif len(silent) > total:
                    silent = silent[:total]
            except Exception:
                silent = None
        gen = datagen(whisper_chunks, prep.latents, self.batch_size, **dkwargs)
        timesteps = torch.tensor([0], device=self.device)
        skipped = 0
        active_frames = 0
        idx = 0
        unet_ms = 0.0
        vae_ms = 0.0
        active_batches = 0
        # 流水线：主线程只做 UNet+VAE（GPU），后台单线程按批顺序做 CPU 融合/
        # 锐化/抗抖/alpha 合成与发帧，把 ~8ms/帧 的 CPU 后处理藏进下一批 GPU
        # 时间里；输出顺序与原来完全一致（静音帧与有效帧都进同一队列）。
        emit_q: "queue.Queue" = queue.Queue(maxsize=2)
        consumer_state = {
            "written": 0, "skipped": 0, "post_ms": 0.0, "emit_ms": 0.0,
            "error": None,
        }

        def _consumer() -> None:
            prev_face = None
            prev_bbox = None
            written = 0
            skipped_local = 0
            post_ms = 0.0
            emit_ms = 0.0
            error = None
            try:
                while True:
                    item = emit_q.get()
                    if item is None:
                        break
                    if error is not None:
                        continue
                    try:
                        idx0, n, recon_for_k, silent_batch = item
                        for k in range(n):
                            i = idx0 + k
                            cyc = i % max(1, prep.frame_count)
                            if cancel.is_set():
                                continue
                            if silent_batch[k]:
                                # 静音帧：直接复用待机精灵帧（保留呼吸/眨眼与 alpha）
                                frame_bgra = prep.frames[cyc]
                                prev_face = None
                                prev_bbox = None
                                skipped_local += 1
                                t_e = time.monotonic()
                                if _emit(out, frame_sink, i / self.fps, frame_bgra):
                                    written += 1
                                emit_ms += (time.monotonic() - t_e) * 1000.0
                                continue
                            res_frame = recon_for_k[k]
                            if res_frame is None:
                                # 推理结果不足（理论上不会发生）：回退待机帧
                                t_e = time.monotonic()
                                if _emit(out, frame_sink, i / self.fps,
                                         prep.frames[cyc]):
                                    written += 1
                                emit_ms += (time.monotonic() - t_e) * 1000.0
                                continue
                            t_f = time.monotonic()
                            bbox = prep.coords[cyc]
                            ori_bgra = prep.frames[cyc]
                            x1, y1, x2, y2 = [int(v) for v in bbox]
                            y2 = min(ori_bgra.shape[0], y2 + self.extra_margin)
                            face = cv2.resize(
                                res_frame.astype("uint8"), (x2 - x1, y2 - y1),
                                interpolation=cv2.INTER_LANCZOS4)
                            # 轻度反锐化：VAE 解码只有 256×256，放大回 bbox 后唇线偏软，
                            # 0.2 强度可提清晰度且不产生明显白边/光晕。
                            if self.face_sharpen > 0.0 and face.size:
                                blur = cv2.GaussianBlur(face, (0, 0), 1.2)
                                kk = max(0.0, min(0.6, self.face_sharpen))
                                face = cv2.addWeighted(face, 1.0 + kk, blur, -kk, 0.0)
                            # 时域抗抖：与上一帧人脸同位置同尺寸时轻度指数平滑，
                            # 消除逐帧 UNet 独立出图的嘴部/下巴细碎抖动。
                            if self.dejitter > 0.0 and prev_face is not None \
                                    and prev_face.shape == face.shape \
                                    and prev_bbox is not None \
                                    and abs(prev_bbox[0] - x1) <= 3 \
                                    and abs(prev_bbox[1] - y1) <= 3:
                                a = max(0.0, min(0.9, self.dejitter))
                                face = cv2.addWeighted(face, 1.0 - a,
                                                       prev_face, a, 0.0)
                            prev_face = face.copy() if self.dejitter > 0.0 else None
                            prev_bbox = (x1, y1, x2, y2)
                            frame_bgra = composite_face_bgra(
                                ori_bgra, face, [x1, y1, x2, y2],
                                prep.masks[cyc], prep.mask_coords[cyc])
                            post_ms += (time.monotonic() - t_f) * 1000.0
                            t_e = time.monotonic()
                            if _emit(out, frame_sink, i / self.fps, frame_bgra):
                                written += 1
                            emit_ms += (time.monotonic() - t_e) * 1000.0
                    except BaseException as exc:  # 保留错误，交给主线程抛出
                        error = exc
            finally:
                consumer_state["written"] = written
                consumer_state["skipped"] = skipped_local
                consumer_state["post_ms"] = post_ms
                consumer_state["emit_ms"] = emit_ms
                consumer_state["error"] = error

        # torch>=2.0 用 inference_mode（比 no_grad 更彻底地去掉 autograd 元数据）
        ctx = torch.inference_mode() if hasattr(torch, "inference_mode") \
            else torch.no_grad()
        consumer = threading.Thread(target=_consumer, daemon=True,
                                    name="neural-post")
        consumer.start()
        try:
            with ctx:
                for whisper_batch, latent_batch in gen:
                    if cancel.is_set() or idx >= total:
                        break
                    wx_shape = getattr(whisper_batch, "shape", None)
                    n = int(wx_shape[0]) if wx_shape is not None else len(whisper_batch)
                    n = min(n, total - idx)
                    local_active = active_batch_positions(idx, n, silent)
                    recon = []
                    if local_active:
                        # 官方 datagen 仅在最后一批 .to(device)，满批仍是 CPU 张量；
                        # 必须统一搬上显卡（并对齐 fp16 权重 dtype）再过 UNet/PE。
                        wb = whisper_batch.to(
                            device=self.device, dtype=self._weight_dtype)
                        lb = latent_batch.to(
                            device=self.device, dtype=self._unet.model.dtype)
                        can_subset = (hasattr(wb, "index_select")
                                      and hasattr(lb, "index_select"))
                        if len(local_active) != n and can_subset:
                            sel = torch.tensor(local_active, dtype=torch.long,
                                               device=wb.device)
                            wb = wb.index_select(0, sel)
                            lb = lb.index_select(0, sel)
                        elif len(local_active) != n:
                            local_active = list(range(n))  # 无法切片时退回整批
                        # 主动 batch 数随静音位置变化（如 9/11/14/16），不同形状
                        # 会让 cuDNN benchmark=True 每个都重新搜卷积算法（首句多
                        # 约 1.7s）。这里 pad 到 4 的倍数（4/8/12/16，已在加载时
                        # 预热并缓存），UNet 后用真实行数切片丢弃 padding。
                        real_n = int(wb.shape[0])
                        pad_n = ((real_n + 3) // 4) * 4
                        if pad_n > real_n:
                            wb_pad = torch.zeros(
                                (pad_n, *wb.shape[1:]), dtype=wb.dtype,
                                device=wb.device)
                            lb_pad = torch.zeros(
                                (pad_n, *lb.shape[1:]), dtype=lb.dtype,
                                device=lb.device)
                            wb_pad[:real_n] = wb
                            lb_pad[:real_n] = lb
                            wb, lb = wb_pad, lb_pad
                        audio_feature_batch = self._pe(wb)
                        t_u = time.monotonic()
                        pred_latents = self._unet.model(
                            lb, timesteps,
                            encoder_hidden_states=audio_feature_batch).sample
                        if self.device.startswith("cuda"):
                            cuda_mod = getattr(torch, "cuda", None)
                            sync_fn = getattr(cuda_mod, "synchronize", None)
                            if sync_fn is not None:
                                sync_fn()
                        t_v = time.monotonic()
                        unet_ms += (t_v - t_u) * 1000.0
                        pred_latents = pred_latents[:real_n]
                        # VAE 逐帧解码：实测 RTX 4060 Ti 8GB 上 bs=1 约 15~30ms/帧，
                        # 明显快于 bs=16（~470ms/批）；固定 bs=1 也不会因静音跳帧
                        # 造成各种 batch 形状反复触发 cuDNN 算法搜索。
                        n_lat = int(pred_latents.shape[0])
                        for j in range(n_lat):
                            dec = self._vae.decode_latents(pred_latents[j:j + 1])
                            if len(dec):
                                recon.append(dec[0])
                        vae_ms += (time.monotonic() - t_v) * 1000.0
                        active_frames += len(recon)
                        active_batches += 1
                    recon_for_k: list[Any] = [None] * n
                    for pos, rf in zip(local_active, recon):
                        if 0 <= pos < n:
                            recon_for_k[pos] = rf
                    if silent is None:
                        silent_batch = [False] * n
                    else:
                        silent_batch = [bool(silent[idx + k]) for k in range(n)]
                    item = (idx, n, recon_for_k, silent_batch)
                    while True:
                        try:
                            emit_q.put(item, timeout=0.05)
                            break
                        except queue.Full:
                            if cancel.is_set() or consumer_state["error"] is not None:
                                break
                    idx += n
                    # 本地 buffer 背压：水位过高时等消费者取帧（frame_sink 路径由
                    # worker 的 mmap ack 背压，这里只管本地 buffer）
                    if frame_sink is None:
                        while out.buffered > out._q.maxsize - self.batch_size \
                                and not cancel.is_set() \
                                and consumer_state["error"] is None:
                            time.sleep(0.005)
        finally:
            try:
                emit_q.put(None, timeout=5.0)
            except queue.Full:
                pass
            consumer.join()
        if consumer_state["error"] is not None:
            raise consumer_state["error"]
        written = consumer_state["written"]
        skipped = consumer_state["skipped"]
        self.last_infer_stats = {
            "frames": total, "written": written, "skipped_silent": skipped,
            "active_frames": active_frames, "batch_size": self.batch_size,
            "audio_ms": audio_ms, "unet_ms": unet_ms, "vae_ms": vae_ms,
            "post_ms": consumer_state["post_ms"],
            "emit_ms": consumer_state["emit_ms"],
            "active_batches": active_batches,
        }
        return written

    def benchmark(self, wav_path: str, prep: Optional[AvatarPrep] = None) -> dict:
        prep = prep or self._prep
        if prep is None:
            raise NeuralUnavailableError("形象尚未预计算，无法试播验证")
        self.load_models()
        torch = self._mods["torch"]
        if self.device.startswith("cuda"):
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
        first_at: list[float] = []
        t0 = time.monotonic()

        def sink(pts: float, image: Any) -> bool:
            if not first_at:
                first_at.append(time.monotonic())
            return True

        frames = self.infer_utterance(prep, wav_path,
                                      FrameRingBuffer(fps=self.fps),
                                      threading.Event(), frame_sink=sink)
        elapsed = max(1e-6, time.monotonic() - t0)
        stats = dict(getattr(self, "last_infer_stats", {}) or {})
        skipped = int(stats.get("skipped_silent", 0) or 0)
        active = int(stats.get("active_frames", frames - skipped) or 0)
        return {
            "fps": frames / elapsed if frames else 0.0,
            "vram_mb": self.vram_mb(),
            "first_frame_ms": (first_at[0] - t0) * 1000.0 if first_at else None,
            "frames": frames,
            "batch_size": self.batch_size,
            "skipped_silent": skipped,
            "active_frames": active,
            "active_fps": (active / elapsed if active and elapsed else 0.0),
            "elapsed_ms": elapsed * 1000.0,
            "audio_ms": stats.get("audio_ms"),
            "unet_ms": stats.get("unet_ms"),
            "vae_ms": stats.get("vae_ms"),
            "post_ms": stats.get("post_ms"),
            "emit_ms": stats.get("emit_ms"),
            "active_batches": stats.get("active_batches"),
        }


# ---------------------------------------------------------------------------
# SubprocessBackend：主进程侧。拉起 neural-venv python -m core.neural_worker，
# stdin/stdout JSON Lines 控制，帧经 runtime mmap 环形文件传 BGRA。
# 协议（worker 侧见 core/neural_worker.py）：
#   请求 {"id":n,"cmd":"ping|load|prepare|infer|cancel|set_batch|benchmark|shutdown",...}
#   应答 {"id":n,"ok":true,"result":{...}} / {"id":n,"ok":false,"error":{...}}
#   帧事件 {"type":"frame","utterance_id":..,"seq":i,"pts":i/25,"slot":s,"shape":[h,w,4]}
#   背压 {"cmd":"frame_ack","seq":i}（无 id，不应答）
# 子进程崩溃/超时：pending 请求全部以 NeuralWorkerError 失败，
# 主进程不受影响，下一句自动重启子进程重试。
# ---------------------------------------------------------------------------


def _wav_duration_sec(path: str) -> Optional[float]:
    try:
        with wave.open(path, "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return None


class SubprocessBackend(NeuralBackend):
    def __init__(self, root: str | Path, batch_size: int = 8, fps: int = 25,
                 python_exe: Optional[str | Path] = None,
                 worker_cmd: Optional[list] = None,
                 frame_slots: int = 32,
                 startup_timeout: float = 30.0,
                 load_timeout: float = 600.0,
                 prepare_timeout: float = 900.0,
                 popen_factory: Optional[Callable] = None,
                 env_extra: Optional[dict] = None):
        self.paths = neural_paths(root)
        self.root = self.paths.root
        self.batch_size = int(batch_size)
        self.fps = int(fps)
        self.python_exe = Path(python_exe) if python_exe else self.paths.venv_python
        self.worker_cmd = worker_cmd
        self.frame_slots = max(4, int(frame_slots))
        self.startup_timeout = startup_timeout
        self.load_timeout = load_timeout
        self.prepare_timeout = prepare_timeout
        self._popen_factory = popen_factory or subprocess.Popen
        self._env_extra = env_extra or {}
        self._proc = None
        self._reader: Optional[threading.Thread] = None
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._pending: dict[int, "queue.Queue[dict]"] = {}
        self._next_id = 0
        self._frame_handler: Optional[Callable[[dict], None]] = None
        self._log_tail: list[str] = []
        self._stderr_fh = None
        self._mmap = None
        self._mmap_shape: Optional[tuple] = None
        self._prepared: Optional[AvatarPrep] = None
        self.last_error: Optional[str] = None

    # -- 生命周期 ----------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _command(self) -> list:
        if self.worker_cmd:
            return list(self.worker_cmd)
        return [str(self.python_exe), "-m", "core.neural_worker",
                "--root", str(self.root),
                "--batch-size", str(self.batch_size),
                "--fps", str(self.fps)]

    def start(self) -> None:
        with self._state_lock:
            if self.running:
                return
            if not self.worker_cmd and not self.python_exe.is_file():
                raise NeuralUnavailableError(
                    f"神经引擎环境不存在: {self.python_exe}。"
                    "请先在安装向导中安装依赖（创建 neural-venv），或继续用精灵口型")
            self.paths.runtime_dir.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(self.root) + (
                os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            env["PYTHONIOENCODING"] = "utf-8"
            env.update(self._env_extra)
            try:
                self._stderr_fh = open(self.paths.worker_log, "ab")
            except OSError:
                self._stderr_fh = subprocess.DEVNULL
            try:
                popen_kw: dict = {}
                if os.name == "nt":
                    popen_kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                self._proc = self._popen_factory(
                    self._command(), cwd=str(self.root), env=env,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=self._stderr_fh, text=True, encoding="utf-8",
                    errors="replace", bufsize=1, **popen_kw)
            except OSError as exc:
                raise NeuralUnavailableError(
                    f"启动神经推理子进程失败: {exc}。请检查 neural-venv 是否完整")
            proc = self._proc
            self._reader = threading.Thread(
                target=self._read_loop, args=(proc, self._stderr_fh), daemon=True,
                name="neural-worker-reader")
            self._reader.start()
        # 启动探活：worker 能应答 ping 才算就绪
        try:
            self._request("ping", {}, timeout=self.startup_timeout,
                          _already_started=True)
        except NeuralError:
            self._kill()
            raise

    def _read_loop(self, proc, stderr_fh=None) -> None:
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    self._log_tail.append(line)
                    self._log_tail = self._log_tail[-50:]
                    continue
                if msg.get("type") == "frame":
                    handler = self._frame_handler
                    if handler is not None:
                        try:
                            handler(msg)
                        except Exception as exc:
                            self.last_error = f"帧处理失败: {exc}"
                    continue
                if msg.get("type") == "log":
                    self._log_tail.append(str(msg.get("message", "")))
                    self._log_tail = self._log_tail[-50:]
                    continue
                mid = msg.get("id")
                with self._state_lock:
                    q = self._pending.get(mid)
                if q is not None:
                    q.put(msg)
        except Exception:
            pass
        finally:
            # EOF：子进程退出/崩溃，唤醒全部 pending，干净报错
            rc = proc.poll()
            err = {"ok": False, "error": {
                "type": "worker_exit",
                "message": (f"神经推理子进程已退出（exit={rc}）。"
                            "常见原因：显存不足 OOM、依赖损坏。"
                            "本句已回退精灵口型，下一句将自动重启重试。"
                            + (f" 日志尾行: {self._log_tail[-1]}"
                               if self._log_tail else ""))}}
            with self._state_lock:
                pending = list(self._pending.values())
                if self._proc is proc:
                    self._proc = None
            for q in pending:
                q.put(err)
            # 崩溃/退出后关管道，避免重启时泄漏句柄（Windows 上还会锁日志文件）
            for stream in (getattr(proc, "stdin", None),
                           getattr(proc, "stdout", None), stderr_fh):
                try:
                    if stream is not None and hasattr(stream, "close"):
                        stream.close()
                except Exception:
                    pass
            with self._state_lock:
                if self._stderr_fh is stderr_fh:
                    self._stderr_fh = None

    def _send(self, obj: dict) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None:
            raise NeuralWorkerError("神经推理子进程未运行")
        line = json.dumps(obj, ensure_ascii=False)
        with self._write_lock:
            try:
                proc.stdin.write(line + "\n")
                proc.stdin.flush()
            except (OSError, ValueError) as exc:
                raise NeuralWorkerError(f"向神经子进程发送命令失败: {exc}")

    def _request(self, cmd: str, params: dict, timeout: float,
                 _already_started: bool = False) -> dict:
        if not _already_started:
            self.start()
        with self._state_lock:
            self._next_id += 1
            mid = self._next_id
            q: "queue.Queue[dict]" = queue.Queue(maxsize=1)
            self._pending[mid] = q
        try:
            self._send({"id": mid, "cmd": cmd, **params})
            try:
                msg = q.get(timeout=timeout)
            except queue.Empty:
                self._kill()
                raise NeuralTimeoutError(
                    f"神经子进程命令 {cmd} 超时（{timeout:.0f}s），已重启子进程，"
                    "本句回退精灵口型")
        finally:
            with self._state_lock:
                self._pending.pop(mid, None)
        if not msg.get("ok"):
            err = msg.get("error") or {}
            message = err.get("message") or f"神经子进程命令 {cmd} 失败"
            self.last_error = message
            if err.get("type") in ("unavailable", "NeuralUnavailableError"):
                raise NeuralUnavailableError(message)
            raise NeuralWorkerError(message)
        return msg.get("result") or {}

    def _close_proc_io(self, proc) -> None:
        for stream in (getattr(proc, "stdin", None),
                       getattr(proc, "stdout", None)):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass
        fh, self._stderr_fh = self._stderr_fh, None
        try:
            if fh is not None and hasattr(fh, "close"):
                fh.close()
        except Exception:
            pass

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if proc is not None:
            self._close_proc_io(proc)
        self._close_mmap()

    def shutdown(self) -> None:
        if not self.running:
            self._close_mmap()
            return
        try:
            self._request("shutdown", {}, timeout=5.0, _already_started=True)
        except NeuralError:
            pass
        proc = self._proc
        if proc is not None:
            try:
                proc.wait(timeout=5)
            except Exception:
                self._kill()
                return
            with self._state_lock:
                if self._proc is proc:
                    self._proc = None
            self._close_proc_io(proc)
        self._close_mmap()

    # -- 命令 --------------------------------------------------------------
    def ping(self) -> dict:
        return self._request("ping", {}, timeout=self.startup_timeout)

    def load(self) -> dict:
        return self._request("load", {}, timeout=self.load_timeout)

    def cancel(self) -> bool:
        if not self.running:
            return False
        try:
            self._request("cancel", {}, timeout=5.0, _already_started=True)
            return True
        except NeuralError:
            return False

    def set_batch(self, n: int) -> None:
        self.batch_size = max(1, min(32, int(n)))
        if self.running:
            try:
                self._request("set_batch", {"batch_size": self.batch_size},
                              timeout=5.0, _already_started=True)
            except NeuralError:
                pass  # 下一句 infer 参数里还会带 batch_size

    def prepare_avatar(self, avatar_id: str, idle_frames: list,
                       cache_key: Optional[str] = None,
                       sprite_files: Optional[list] = None) -> AvatarPrep:
        key = cache_key or avatar_cache_key(avatar_id, sprite_files or [])
        manifest = write_idle_frames(self.paths.cache_dir, key, avatar_id,
                                     list(idle_frames or []))
        result = self._request("prepare", {
            "avatar_id": avatar_id,
            "cache_key": key,
            "cache_dir": str(self.paths.cache_dir),
            "batch_size": self.batch_size,
        }, timeout=self.prepare_timeout)
        shape = result.get("shape") or manifest.get("shape")
        prep = AvatarPrep(
            avatar_id=avatar_id, cache_key=key,
            frame_count=int(result.get("frame_count")
                            or manifest.get("frame_count") or 0),
            shape=tuple(int(x) for x in shape) if shape else None,
            cache_hit=bool(result.get("cache_hit")), ready=True)
        self._prepared = prep
        return prep

    def _open_mmap(self, shape: tuple) -> Path:
        frame_bytes = int(shape[0]) * int(shape[1]) * int(shape[2])
        total = frame_bytes * self.frame_slots
        if self._mmap is not None and self._mmap_shape == tuple(shape) \
                and self._mmap.size() >= total:
            return self.paths.mmap_path
        self._close_mmap()
        self.paths.runtime_dir.mkdir(parents=True, exist_ok=True)
        path = self.paths.mmap_path
        with open(path, "wb") as f:
            f.truncate(total)
        fh = open(path, "r+b")
        self._mmap = mmap.mmap(fh.fileno(), total)
        fh.close()
        self._mmap_shape = tuple(shape)
        return path

    def _close_mmap(self) -> None:
        if self._mmap is not None:
            try:
                self._mmap.close()
            except Exception:
                pass
            self._mmap = None
            self._mmap_shape = None

    def infer_utterance(self, prep: AvatarPrep, wav_path: str,
                        out: FrameRingBuffer,
                        cancel: threading.Event,
                        utterance_id: Optional[str] = None,
                        frame_sink: Optional[Callable[[float, Any], bool]] = None
                        ) -> int:
        if prep is None or not prep.ready:
            raise NeuralUnavailableError("形象尚未预计算，无法神经推理")
        if not prep.shape:
            raise NeuralUnavailableError("形象帧形状未知，请重新 prepare_avatar")
        import numpy as np
        shape = tuple(int(x) for x in prep.shape)
        mmap_path = self._open_mmap(shape)
        frame_bytes = shape[0] * shape[1] * shape[2]
        written = [0]
        handler_error: list[str] = []

        def on_frame(msg: dict) -> None:
            try:
                if utterance_id is not None and \
                        msg.get("utterance_id") not in (None, utterance_id):
                    return
                slot = int(msg["slot"])
                seq = int(msg.get("seq", 0))
                if tuple(msg.get("shape") or shape) != shape:
                    raise NeuralWorkerError(
                        f"帧形状协商不一致: worker {msg.get('shape')} vs {shape}")
                start = slot * frame_bytes
                raw = self._mmap[start:start + frame_bytes]
                img = np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
                if _emit(out, frame_sink, float(msg["pts"]), img):
                    written[0] += 1
                if seq % 8 == 7:   # 背压 ack 节流
                    try:
                        self._send({"cmd": "frame_ack", "seq": seq})
                    except NeuralError:
                        pass
            except Exception as exc:
                handler_error.append(str(exc))

        self._frame_handler = on_frame
        stop_watch = threading.Event()

        def watch_cancel() -> None:
            while not stop_watch.wait(0.05):
                if cancel.is_set():
                    self.cancel()
                    return

        watcher = threading.Thread(target=watch_cancel, daemon=True,
                                   name="neural-cancel-watch")
        watcher.start()
        duration = _wav_duration_sec(wav_path) or 60.0
        timeout = max(120.0, duration * 4 + 120.0)
        try:
            self._request("infer", {
                "wav_path": str(wav_path),
                "utterance_id": utterance_id,
                "cache_key": prep.cache_key,
                "avatar_id": prep.avatar_id,
                "batch_size": self.batch_size,
                "mmap_path": str(mmap_path),
                "slots": self.frame_slots,
                "shape": list(shape),
            }, timeout=timeout)
        finally:
            stop_watch.set()
            self._frame_handler = None
        if handler_error and written[0] == 0:
            raise NeuralWorkerError(f"接收神经帧失败: {handler_error[0]}")
        return written[0]

    def benchmark(self, wav_path: str, prep: Optional[AvatarPrep] = None) -> dict:
        prep = prep or self._prepared
        duration = _wav_duration_sec(wav_path) or 60.0
        return self._request("benchmark", {
            "wav_path": str(wav_path),
            "cache_key": prep.cache_key if prep else None,
            "avatar_id": prep.avatar_id if prep else None,
            "batch_size": self.batch_size,
        }, timeout=max(300.0, duration * 4 + 300.0))


# ---------------------------------------------------------------------------
# 引擎门面：renderer/drivers 只与这一层打交道
# ---------------------------------------------------------------------------


class NeuralLipEngine:
    def __init__(self, models_dir: str | Path,
                 backend: Optional[NeuralBackend] = None,
                 fps: int = 25, start_buffer_frames: int = 12,
                 base_batch: int = 8, max_batch: int = 16):
        self.models_dir = Path(models_dir)
        self.backend = backend
        self.fps = fps
        self.probe = probe_engine(models_dir)
        self.policy = FallbackPolicy()
        self.degradation = DegradationController(
            self.policy, base_batch=base_batch, max_batch=max_batch,
            start_buffer_frames=start_buffer_frames, fps=fps)
        self.buffer = FrameRingBuffer(fps=fps,
                                      start_buffer_frames=start_buffer_frames)
        self._prep: Optional[AvatarPrep] = None
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._utterance_id: Optional[str] = None
        self._last_image: Any = None
        self._last_pts: Optional[float] = None
        self._delivered = 0
        self.last_error: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return (self.backend is not None and self.probe.usable
                and not self.policy.session_disabled)

    @property
    def prep(self) -> Optional[AvatarPrep]:
        return self._prep

    @property
    def utterance_id(self) -> Optional[str]:
        return self._utterance_id

    def refresh_probe(self) -> ProbeResult:
        self.probe = probe_engine(self.models_dir)
        return self.probe

    def set_avatar(self, avatar_id: str, idle_frames: list,
                   cache_key: Optional[str] = None,
                   sprite_files: Optional[list] = None) -> bool:
        if not self.enabled:
            return False
        try:
            self._prep = self.backend.prepare_avatar(
                avatar_id, idle_frames, cache_key=cache_key,
                sprite_files=sprite_files)
        except TypeError:
            self._prep = self.backend.prepare_avatar(avatar_id, idle_frames)
        return bool(self._prep and self._prep.ready)

    def _apply_batch_request(self, action: DegradeAction) -> None:
        if action.requested_batch and self.backend is not None:
            setter = getattr(self.backend, "set_batch", None)
            if setter is not None:
                try:
                    setter(action.requested_batch)
                except Exception:
                    pass

    def start_utterance(self, wav_path: str,
                        utterance_id: Optional[str] = None) -> bool:
        """开始（预）渲染一句。返回 False 时调用方直接走精灵口型。"""
        if not self.enabled or self._prep is None:
            return False
        self.stop_utterance()
        self.buffer.clear()
        self._begin_utterance(utterance_id)
        self._cancel = threading.Event()
        cancel, prep, backend, buf = self._cancel, self._prep, self.backend, self.buffer

        def _run() -> None:
            try:
                backend.infer_utterance(prep, wav_path, buf, cancel,
                                        utterance_id=utterance_id)
            except TypeError:
                try:
                    backend.infer_utterance(prep, wav_path, buf, cancel)
                except Exception as exc:
                    self._on_infer_error(exc)
            except Exception as exc:
                # 推理崩溃不能带崩直播：标记本句回退，下一句再试
                if not cancel.is_set():
                    self._on_infer_error(exc)

        self._thread = threading.Thread(target=_run, daemon=True,
                                        name="neural-lip-infer")
        self._thread.start()
        return True

    def _begin_utterance(self, utterance_id: Optional[str]) -> None:
        self.policy.on_utterance_start()
        self.degradation.reset_utterance()
        self._utterance_id = utterance_id
        self._last_image = None
        self._last_pts = None
        self._delivered = 0

    def _on_infer_error(self, exc: Exception) -> None:
        self.last_error = str(exc)
        self.policy.on_utterance_failure()

    def adopt_prerender(self, buffer: FrameRingBuffer,
                        utterance_id: Optional[str] = None) -> bool:
        """接管预渲染好的缓冲（prerender_next 产物），不再重复推理。"""
        if not self.enabled or self._prep is None:
            return False
        self.stop_utterance()
        self.buffer = buffer
        self._begin_utterance(utterance_id)
        self._cancel = threading.Event()
        return True

    def stop_utterance(self) -> None:
        self._cancel.set()
        if self._thread is not None and self._thread.is_alive() \
                and self.backend is not None:
            canceller = getattr(self.backend, "cancel", None)
            if canceller is not None:
                try:
                    canceller()
                except Exception:
                    pass

    def finish_utterance(self, success: Optional[bool] = None) -> None:
        """一句播完结算：成功清零连续失败计数；明确失败计入本场禁用阶梯。
        success=None 时按「未回退且交付过帧」推断；打断停播不要传 False。"""
        if success is None:
            success = (not self.policy.utterance_fallback
                       and self._delivered > 0)
        if success:
            self.policy.on_utterance_success()
        elif self.policy.utterance_fallback:
            pass  # 已在回退触发时计数
        self.degradation.reset_utterance()

    def wait_buffer(self, timeout: float,
                    min_frames: Optional[int] = None) -> bool:
        return self.buffer.wait_buffer(timeout, min_frames)

    def frame_for_time(self, now_pts: float,
                       utterance_id: Optional[str] = None) -> Optional[Any]:
        """renderer 每帧调用：拿到神经帧用它，None 则回退精灵口型。
        含降级阶梯：低水位上调 batch、20fps 复用、连续欠载本句回退。"""
        if not self.enabled or self.policy.utterance_fallback:
            return None
        if utterance_id is not None and self._utterance_id is not None \
                and utterance_id != self._utterance_id:
            return None
        # 20fps 复用窗口内直接复用上一帧，不算欠载
        if self.degradation.level >= 2 and self._last_image is not None \
                and self._last_pts is not None \
                and 0 <= now_pts - self._last_pts < 1.0 / 20.0:
            return self._last_image
        frame = self.buffer.take_for_time(now_pts)
        if frame is None:
            action = self.degradation.observe(self.buffer.buffered,
                                              underrun=True)
            self._apply_batch_request(action)
            if action.reuse_last_frame and self._last_image is not None \
                    and self._last_pts is not None \
                    and now_pts - self._last_pts <= 0.12:
                return self._last_image
            return None
        action = self.degradation.observe(self.buffer.buffered, frame_ok=True)
        self._apply_batch_request(action)
        self._last_image = frame.image
        self._last_pts = frame.pts
        self._delivered += 1
        return frame.image

    def status(self) -> dict:
        return {
            "state": self.probe.state.value,
            "reasons": list(self.probe.reasons),
            "gpu": self.probe.gpu_name,
            "vram_gb": self.probe.vram_gb,
            "buffered_frames": self.buffer.buffered,
            "can_start_audio": self.buffer.can_start_audio,
            "utterance_id": self._utterance_id,
            "utterance_fallback": self.policy.utterance_fallback,
            "session_disabled": self.policy.session_disabled,
            "failed_utterances": self.policy.failed_utterances,
            "degradation": self.degradation.status(),
            "last_error": self.last_error,
            "download_bytes": TOTAL_DOWNLOAD_BYTES,
        }
