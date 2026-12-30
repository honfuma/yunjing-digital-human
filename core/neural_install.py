# -*- coding: utf-8 -*-
"""云镜神经口型引擎：环境探测 / 模型下载 / 依赖安装 / Job 状态机。

- 探测：nvidia-smi（显卡/显存/驱动）、磁盘空间、ffmpeg、Python 3.10
  发现（py -3.10 / PATH / 常见安装路径）、venv 与模型完整性。
- 下载：urllib + Range 断点续传，hf-mirror / huggingface 镜像切换，
  逐文件进度、大小+sha256 校验、不符自动重下、磁盘预检、可取消。
  只下推理必需集约 4.39GB（不含 v1.0 权重与 syncnet）。
- 安装：建 neural-venv（Python 3.10）、pip 装 torch 2.0.1+cu118 等、
  openmim 装 mmcv/mmdet/mmpose、下载 MuseTalk 源码 zip 到
  neural-engine/、逐项 import 验证。失败给出明确原因与
  「继续用精灵口型」出口，绝不污染云镜主环境（Python 3.11）。
- Job 状态机：idle/running/cancelling/done/failed/cancelled，
  进度、日志尾行、重试；同一时刻只跑一个 job。
- 命令执行层与网络层均可注入（runner / opener），便于 mock 测试。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Optional

from core.neural_engine import (
    MODEL_MANIFEST, TOTAL_DOWNLOAD_BYTES, ModelFile, NeuralError,
    check_model_files, neural_paths, sha256_file,
)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

MIRRORS = {
    "hf-mirror": "https://hf-mirror.com",
    "huggingface": "https://huggingface.co",
}
DEFAULT_MIRROR = "hf-mirror"   # 国内默认镜像（官方 bat 同款），可切官方源

MUSETALK_ZIP_URL = ("https://codeload.github.com/TMElyralab/MuseTalk/"
                    "zip/refs/heads/main")
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu118"
TORCH_PACKAGES = ["torch==2.0.1+cu118", "torchvision==0.15.2+cu118",
                  "torchaudio==2.0.2+cu118"]
MIM_PACKAGES = ["mmengine", "mmcv==2.0.1", "mmdet==3.1.0"]
# mmpose 1.1.0 的依赖 chumpy 在 Windows + 新 setuptools 上源码编译必失败
# （隔离构建环境报 No module named 'pip'）。改为 --no-deps 装 mmpose，
# 再单独补齐推理真正需要的运行依赖（不装 chumpy，推理路径不 import 它）。
MMPOSE_PACKAGE = "mmpose==1.1.0"
MMPOSE_EXTRA = ["xtcocotools>=1.12", "json-tricks", "munkres", "matplotlib"]
# 与 requirements-neural.txt 同步（安装时优先用文件，缺文件用此清单）
NEURAL_REQUIREMENTS = [
    "numpy==1.23.5",
    "opencv-python==4.9.0.80",
    "diffusers==0.30.2",
    "accelerate==0.28.0",
    "transformers==4.39.2",
    "huggingface_hub==0.30.2",
    "librosa==0.11.0",
    "soundfile==0.12.1",
    "einops==0.8.0",
    "imageio==2.34.1",
    "imageio-ffmpeg==0.5.1",
    "Pillow==10.3.0",
    "scipy==1.13.1",
    "requests>=2.31",
    "tqdm>=4.66",
    "PyYAML>=6.0",
]
# 安装后逐项 import 验证（模块名, 说明）
VERIFY_IMPORTS = [
    ("torch", "PyTorch"), ("torchvision", "torchvision"),
    ("cv2", "OpenCV"), ("numpy", "NumPy"),
    ("diffusers", "diffusers"), ("transformers", "transformers"),
    ("librosa", "librosa"), ("mmcv", "mmcv"), ("mmdet", "mmdet"),
    ("mmpose", "mmpose"),
]
# 磁盘预检：权重 4.4GB + venv 约 6~8GB，建议预留 15GB
RECOMMENDED_FREE_BYTES = 15 * 1024 ** 3


class InstallError(NeuralError):
    pass


class DownloadError(NeuralError):
    pass


class JobCancelled(NeuralError):
    pass


# ---------------------------------------------------------------------------
# 可注入的命令执行层
# runner(cmd, timeout) -> (rc, stdout, stderr)          探测用（短命令）
# stream_runner(cmd, log_cb, cancel) -> rc              安装用（长命令流式日志）
# ---------------------------------------------------------------------------

Runner = Callable[..., tuple]
StreamRunner = Callable[..., int]


def _no_window_kwargs() -> dict:
    """Windows 下隐藏子进程控制台窗口，避免 pythonw 主程序拉起的探测/安装命令一直弹终端。"""
    if os.name != "nt":
        return {}
    return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}


def default_runner(cmd: list, timeout: float = 15.0) -> tuple:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout,
                           **_no_window_kwargs())
        return p.returncode, p.stdout or "", p.stderr or ""
    except (OSError, subprocess.TimeoutExpired) as exc:
        return -1, "", str(exc)


def default_stream_runner(cmd: list, log_cb: Callable[[str], None],
                          cancel: threading.Event,
                          timeout: Optional[float] = None) -> int:
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", bufsize=1,
                                **_no_window_kwargs())
    except OSError as exc:
        log_cb(f"启动命令失败: {exc}")
        return -1
    assert proc.stdout is not None
    deadline = time.monotonic() + timeout if timeout else None
    for line in proc.stdout:
        log_cb(line.rstrip())
        if cancel.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            return -2
        if deadline and time.monotonic() > deadline:
            proc.kill()
            log_cb("命令超时已终止")
            return -3
    return proc.wait()


# ---------------------------------------------------------------------------
# 环境探测
# ---------------------------------------------------------------------------


def parse_nvidia_smi(text: str) -> list[dict]:
    """解析 `nvidia-smi --query-gpu=name,memory.total,driver_version
    --format=csv,noheader,nounits` 输出。"""
    gpus = []
    for line in (text or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3 or not parts[0]:
            continue
        try:
            vram_mb = float(parts[1])
        except ValueError:
            continue
        gpus.append({"name": parts[0], "vram_mb": vram_mb,
                     "vram_gb": round(vram_mb / 1024.0, 2),
                     "driver": parts[2]})
    return gpus


def _python310_candidates(environ: dict) -> list[Path]:
    cands: list[Path] = []
    local = environ.get("LOCALAPPDATA")
    if local:
        cands.append(Path(local) / "Programs" / "Python" / "Python310" / "python.exe")
    for base in (environ.get("ProgramFiles"), environ.get("ProgramFiles(x86)")):
        if base:
            cands.append(Path(base) / "Python310" / "python.exe")
    cands += [Path(r"C:\Python310\python.exe"),
              Path("/usr/bin/python3.10"), Path("/usr/local/bin/python3.10"),
              Path("/opt/homebrew/bin/python3.10")]
    return cands


def find_python310(runner: Runner = default_runner,
                   which: Callable[[str], Optional[str]] = shutil.which,
                   environ: Optional[dict] = None,
                   exists: Callable[[Path], bool] = Path.is_file) -> Optional[str]:
    """发现 Python 3.10：py 启动器 → PATH → 常见安装路径，逐个验版本。"""
    environ = os.environ if environ is None else environ

    def is310(exe: str) -> bool:
        rc, out, _ = runner([exe, "-c",
                             "import sys;print('%d.%d'%sys.version_info[:2])"],
                            timeout=10)
        return rc == 0 and out.strip() == "3.10"

    py = which("py")
    if py:
        rc, out, _ = runner([py, "-3.10", "-c",
                             "import sys;print(sys.executable)"], timeout=10)
        exe = out.strip().splitlines()[-1].strip() if out.strip() else ""
        if rc == 0 and exe and is310(exe):
            return exe
    for name in ("python3.10", "python310"):
        exe = which(name)
        if exe and is310(exe):
            return exe
    for cand in _python310_candidates(environ):
        if exists(cand) and is310(str(cand)):
            return str(cand)
    return None


def probe_environment(root: str | Path,
                      runner: Runner = default_runner,
                      which: Callable[[str], Optional[str]] = shutil.which,
                      disk_usage: Callable = shutil.disk_usage,
                      environ: Optional[dict] = None) -> dict:
    """安装向导第 1 步：逐项红黄绿探测。返回 JSON 友好的 dict。"""
    paths = neural_paths(root)

    gpu: dict[str, Any] = {"ok": False, "name": None, "vram_mb": None,
                           "vram_gb": None, "driver": None, "reason": ""}
    smi = which("nvidia-smi")
    if not smi:
        gpu["reason"] = "未找到 nvidia-smi：无 NVIDIA 显卡或驱动未安装，只能用精灵口型"
    else:
        rc, out, err = runner(
            [smi, "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader,nounits"], timeout=15)
        gpus = parse_nvidia_smi(out) if rc == 0 else []
        if not gpus:
            gpu["reason"] = f"nvidia-smi 无输出（驱动异常？）: {(err or out).strip()[:200]}"
        else:
            best = max(gpus, key=lambda g: g["vram_mb"])
            gpu.update(best)
            gpu["ok"] = best["vram_mb"] >= 6 * 1024
            gpu["warn"] = best["vram_mb"] < 7_900
            gpu["reason"] = ("" if gpu["ok"] and not gpu["warn"] else
                             "显存 <8GB：将用预渲染缓冲+小 batch" if gpu["ok"]
                             else "显存 <6GB：不建议启用神经口型")

    try:
        usage = disk_usage(str(paths.root if paths.root.exists() else Path.cwd()))
        free = int(usage.free)
    except OSError:
        free = 0
    disk = {"ok": free >= RECOMMENDED_FREE_BYTES,
            "free_bytes": free,
            "free_gb": round(free / 1024 ** 3, 1),
            "recommended_bytes": RECOMMENDED_FREE_BYTES,
            "reason": "" if free >= RECOMMENDED_FREE_BYTES else
            f"可用空间 {free / 1024 ** 3:.1f}GB，建议预留 15GB（权重 4.4GB+环境约 7GB）"}

    ffmpeg_path = which("ffmpeg")
    ffmpeg = {"ok": bool(ffmpeg_path), "path": ffmpeg_path,
              "reason": "" if ffmpeg_path else "未找到 ffmpeg，请安装并加入 PATH"}

    py310 = find_python310(runner=runner, which=which, environ=environ)
    python = {"ok": bool(py310), "path": py310,
              "reason": "" if py310 else
              "未找到 Python 3.10（神经环境必需，与云镜 3.11 隔离），"
              "请从 python.org 安装 3.10 64 位版"}

    venv_ok = paths.venv_python.is_file()
    venv = {"ok": venv_ok, "dir": str(paths.venv_dir),
            "python": str(paths.venv_python),
            "reason": "" if venv_ok else "neural-venv 尚未创建（安装依赖步骤生成）"}

    missing, corrupt = check_model_files(paths.models_dir)
    models = {"ok": not missing and not corrupt,
              "dir": str(paths.models_dir),
              "missing_files": missing, "corrupt_files": corrupt,
              "total_bytes": TOTAL_DOWNLOAD_BYTES,
              "reason": "" if not missing and not corrupt else
              f"模型未就绪（缺失 {len(missing)}、损坏 {len(corrupt)}），需下载约 4.39GB"}

    source_ok = (paths.source_dir / "musetalk").is_dir()
    source = {"ok": source_ok, "dir": str(paths.source_dir),
              "reason": "" if source_ok else "MuseTalk 源码尚未下载到 neural-engine/"}

    return {
        "gpu": gpu, "disk": disk, "ffmpeg": ffmpeg, "python310": python,
        "venv": venv, "models": models, "source": source,
        "ready_to_install": bool(gpu["ok"] and python["ok"]),
        "ready_to_run": bool(gpu["ok"] and venv_ok and models["ok"] and source_ok),
    }


# ---------------------------------------------------------------------------
# 模型下载器：Range 断点续传 + 校验重下 + 镜像切换
# opener(request, timeout=..) -> response（.status/.headers/.read(n)，上下文管理器）
# ---------------------------------------------------------------------------


def model_url(mf: ModelFile, mirror: str = DEFAULT_MIRROR) -> str:
    base = MIRRORS.get(mirror, mirror).rstrip("/")
    return f"{base}/{mf.repo}/resolve/main/{mf.repo_file}"


def _verify_file(path: Path, size: Optional[int],
                 sha256: Optional[str]) -> bool:
    if not path.is_file():
        return False
    if size is not None and path.stat().st_size != size:
        return False
    if sha256 and sha256_file(path) != sha256:
        return False
    return True


def download_file(url: str, dest: Path, *, size: Optional[int] = None,
                  sha256: Optional[str] = None,
                  progress_cb: Optional[Callable[[dict], None]] = None,
                  cancel: Optional[threading.Event] = None,
                  opener: Callable = urllib.request.urlopen,
                  max_retries: int = 3, chunk_size: int = 1 << 20,
                  label: Optional[str] = None) -> Path:
    """单文件断点续传下载：.part 续传、校验不符重下、可取消。

    已存在且校验通过则直接返回（跳过）。失败抛 DownloadError 说明原因；
    取消抛 JobCancelled 并保留 .part 供下次续传。
    """
    cancel = cancel or threading.Event()
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    label = label or dest.name
    part = dest.with_name(dest.name + ".part")
    if _verify_file(dest, size, sha256):
        # 完整文件已通过校验时清掉遗留的 .part（旧版取消/中断残留会白占磁盘）
        if part.is_file():
            try:
                part.unlink()
            except OSError:
                pass
        if progress_cb:
            progress_cb({"file": label, "downloaded": size or dest.stat().st_size,
                         "total": size, "done": True, "skipped": True})
        return dest
    last_err = ""
    for attempt in range(1, max_retries + 1):
        if cancel.is_set():
            raise JobCancelled(f"下载已取消: {label}（已保留断点，可续传）")
        offset = part.stat().st_size if part.is_file() else 0
        if size is not None and offset > size:
            part.unlink()
            offset = 0
        headers = {"User-Agent": "yunjing-digital-human/neural-downloader"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with opener(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if offset and status == 200:
                    offset = 0          # 服务器不支持 Range，从头下
                elif offset and status not in (206, 416):
                    raise DownloadError(f"续传被拒绝 HTTP {status}: {label}")
                if status == 416:
                    pass                # .part 已完整，直接校验
                else:
                    mode = "ab" if offset else "wb"
                    downloaded = offset
                    with open(part, mode) as f:
                        while True:
                            if cancel.is_set():
                                raise JobCancelled(
                                    f"下载已取消: {label}（已保留断点，可续传）")
                            chunk = resp.read(chunk_size)
                            if not chunk:
                                break
                            f.write(chunk)
                            downloaded += len(chunk)
                            if progress_cb:
                                progress_cb({"file": label,
                                             "downloaded": downloaded,
                                             "total": size, "done": False})
        except JobCancelled:
            raise
        except DownloadError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and part.is_file():
                pass
            else:
                last_err = f"HTTP {exc.code} {exc.reason}"
                continue
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last_err = str(exc)
            continue
        if _verify_file(part, size, sha256):
            os.replace(part, dest)
            if progress_cb:
                progress_cb({"file": label,
                             "downloaded": size or dest.stat().st_size,
                             "total": size, "done": True, "skipped": False})
            return dest
        # 大小/sha256 不符：删掉重下（断点已不可信）
        got = part.stat().st_size if part.is_file() else 0
        last_err = (f"校验不符（大小 {got}"
                    + (f"/{size}" if size else "") + " 或 sha256 不一致）")
        if part.is_file():
            part.unlink()
    raise DownloadError(
        f"下载失败: {label}（{last_err}，已重试 {max_retries} 次）。"
        "可切换镜像（hf-mirror/官方源）或检查网络后重试，精灵口型不受影响")


def download_models(root: str | Path, mirror: str = DEFAULT_MIRROR,
                    progress_cb: Optional[Callable[[dict], None]] = None,
                    log_cb: Optional[Callable[[str], None]] = None,
                    cancel: Optional[threading.Event] = None,
                    opener: Callable = urllib.request.urlopen,
                    manifest: tuple = MODEL_MANIFEST,
                    disk_usage: Callable = shutil.disk_usage,
                    max_retries: int = 3) -> dict:
    """下载全部必需权重到 <root>/models/，逐文件进度+总体进度。"""
    paths = neural_paths(root)
    cancel = cancel or threading.Event()
    if mirror not in MIRRORS and not mirror.startswith("http"):
        raise DownloadError(f"未知镜像: {mirror}（可选 {list(MIRRORS)}）")
    # 磁盘预检：只算尚未下载的字节
    remaining = 0
    for mf in manifest:
        dest = paths.models_dir / mf.rel_path
        if not _verify_file(dest, mf.size, mf.sha256):
            part = dest.with_name(dest.name + ".part")
            have = part.stat().st_size if part.is_file() else 0
            remaining += max(0, mf.size - have)
    try:
        free = int(disk_usage(str(paths.root if paths.root.exists()
                                  else Path.cwd())).free)
    except OSError:
        free = remaining  # 探测失败不阻断
    if free < remaining:
        raise DownloadError(
            f"磁盘空间不足：还需下载 {remaining / 1024 ** 3:.2f}GB，"
            f"可用 {free / 1024 ** 3:.2f}GB。请清理空间后重试")
    total = sum(m.size for m in manifest)
    done_bytes = 0
    results = []
    for mf in manifest:
        if cancel.is_set():
            raise JobCancelled("模型下载已取消（断点已保留，可续传）")
        url = model_url(mf, mirror)
        if log_cb:
            log_cb(f"下载 {mf.rel_path}（{mf.size / 1024 ** 2:.1f}MB）← {url}")
        base = done_bytes

        def _cb(info: dict, _base=base, _mf=mf) -> None:
            if progress_cb:
                overall = _base + (info.get("downloaded") or 0)
                progress_cb({**info, "file": _mf.rel_path,
                             "overall_downloaded": min(overall, total),
                             "overall_total": total,
                             "progress": (min(overall, total) / total) if total else 1.0})

        dest = download_file(url, paths.models_dir / mf.rel_path,
                             size=mf.size, sha256=mf.sha256,
                             progress_cb=_cb, cancel=cancel, opener=opener,
                             max_retries=max_retries, label=mf.rel_path)
        done_bytes += mf.size
        results.append({"file": mf.rel_path, "size": dest.stat().st_size,
                        "verified": True})
        if progress_cb:
            progress_cb({"file": mf.rel_path, "downloaded": mf.size,
                         "total": mf.size, "done": True,
                         "overall_downloaded": done_bytes,
                         "overall_total": total,
                         "progress": done_bytes / total if total else 1.0})
    return {"mirror": mirror, "files": results, "total_bytes": total,
            "models_dir": str(paths.models_dir)}


# ---------------------------------------------------------------------------
# 依赖安装器
# ---------------------------------------------------------------------------


def _venv_tool(paths, name: str) -> str:
    if os.name == "nt":
        return str(paths.venv_dir / "Scripts" / f"{name}.exe")
    return str(paths.venv_dir / "bin" / name)


def download_musetalk_source(root: str | Path,
                             log_cb: Optional[Callable[[str], None]] = None,
                             cancel: Optional[threading.Event] = None,
                             opener: Callable = urllib.request.urlopen,
                             zip_url: str = MUSETALK_ZIP_URL) -> Path:
    """下载 MuseTalk 源码 zip 并解压到 <root>/neural-engine/MuseTalk。"""
    paths = neural_paths(root)
    if (paths.source_dir / "musetalk").is_dir():
        if log_cb:
            log_cb(f"MuseTalk 源码已存在: {paths.source_dir}")
        return paths.source_dir
    zip_path = paths.root / "neural-engine" / "MuseTalk-main.zip"
    if log_cb:
        log_cb(f"下载 MuseTalk 源码 ← {zip_url}")
    download_file(zip_url, zip_path, cancel=cancel, opener=opener,
                  label="MuseTalk 源码 zip")
    extract_dir = paths.root / "neural-engine" / "_extract"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        # 防 zip-slip：拒绝绝对路径与 ..
        for name in zf.namelist():
            if name.startswith(("/", "\\")) or ".." in Path(name).parts:
                raise InstallError(f"源码 zip 含不安全路径: {name}")
        zf.extractall(extract_dir)
    inner = next((p for p in extract_dir.iterdir()
                  if p.is_dir() and (p / "musetalk").is_dir()), None)
    if inner is None:
        raise InstallError("MuseTalk 源码 zip 结构异常（无 musetalk/ 目录），请重试下载")
    if paths.source_dir.exists():
        shutil.rmtree(paths.source_dir)
    shutil.move(str(inner), str(paths.source_dir))
    shutil.rmtree(extract_dir, ignore_errors=True)
    # 保留 MIT 版权声明（LICENSE 随源码解压）；zip 本体删除省空间
    try:
        zip_path.unlink()
    except OSError:
        pass
    if log_cb:
        log_cb(f"MuseTalk 源码已就绪: {paths.source_dir}")
    return paths.source_dir


def install_dependencies(root: str | Path,
                         python310: Optional[str] = None,
                         progress_cb: Optional[Callable[[dict], None]] = None,
                         log_cb: Optional[Callable[[str], None]] = None,
                         cancel: Optional[threading.Event] = None,
                         stream_runner: StreamRunner = default_stream_runner,
                         runner: Runner = default_runner,
                         which: Callable[[str], Optional[str]] = shutil.which,
                         opener: Callable = urllib.request.urlopen) -> dict:
    """建 venv + 装依赖 + 下源码 + 逐项验证。任一步失败抛 InstallError，
    message 指明哪一步、怎么修；主环境零污染。"""
    paths = neural_paths(root)
    cancel = cancel or threading.Event()
    log = log_cb or (lambda _m: None)
    steps_done: list[str] = []

    def progress(step: str, frac: float, message: str = "") -> None:
        if progress_cb:
            progress_cb({"step": step, "progress": frac, "message": message})

    def run_step(step: str, cmd: list, frac: float, hint: str) -> None:
        if cancel.is_set():
            raise JobCancelled(f"安装已取消（步骤: {step}）")
        progress(step, frac, " ".join(str(c) for c in cmd))
        log(f"[{step}] {' '.join(str(c) for c in cmd)}")
        rc = stream_runner(cmd, log, cancel)
        if cancel.is_set() or rc == -2:
            raise JobCancelled(f"安装已取消（步骤: {step}）")
        if rc != 0:
            raise InstallError(
                f"安装步骤失败: {step}（exit={rc}）。{hint}"
                "可重试安装，或继续用精灵口型")
        steps_done.append(step)

    py310 = python310 or find_python310(runner=runner, which=which)
    if not py310:
        raise InstallError(
            "未找到 Python 3.10：神经环境必需（MuseTalk 锁 3.10），"
            "请从 python.org 安装 Python 3.10 64 位版后重试；"
            "云镜主程序（3.11）与精灵口型不受影响")
    venv_py = str(paths.venv_python)
    if not paths.venv_python.is_file():
        run_step("创建 neural-venv", [py310, "-m", "venv", str(paths.venv_dir)],
                 0.05, "确认 Python 3.10 安装完整、磁盘空间充足。")
    else:
        log(f"neural-venv 已存在: {paths.venv_dir}")
        steps_done.append("创建 neural-venv（已存在）")
    pip = [venv_py, "-m", "pip"]
    # setuptools 81+ 移除了 pkg_resources，mmengine 1.x 依赖它；必须锁 <81。
    run_step("升级 pip",
             pip + ["install", "-U", "pip", "wheel", "setuptools<81"],
             0.10, "检查网络/代理。")
    wheels_dir = paths.root / "wheels"
    has_local_wheels = False
    try:
        has_local_wheels = all(
            any(wheels_dir.glob(f"{n}-*+cu118*.whl"))
            for n in ("torch", "torchvision", "torchaudio"))
    except OSError:
        has_local_wheels = False
    if has_local_wheels:
        log(f"检测到本地 torch wheel：{wheels_dir}（离线快装）")
        torch_cmd = pip + ["install", "--no-index", "--find-links",
                           str(wheels_dir), *TORCH_PACKAGES]
    else:
        torch_cmd = pip + ["install", *TORCH_PACKAGES,
                           "--index-url", TORCH_INDEX_URL]
    run_step("安装 torch 2.0.1+cu118", torch_cmd,
             0.35, "torch 约 2.5GB，检查网络与磁盘；驱动需支持 CUDA 11.8。")
    req_file = paths.root / "requirements-neural.txt"
    if req_file.is_file():
        req_cmd = pip + ["install", "-r", str(req_file)]
    else:
        req_cmd = pip + ["install", *NEURAL_REQUIREMENTS]
    run_step("安装 MuseTalk 依赖", req_cmd, 0.55,
             "检查网络；numpy 锁 1.23.5 属正常（与主环境隔离）。")
    run_step("安装 openmim", pip + ["install", "-U", "openmim"], 0.65,
             "检查网络。")
    mim = _venv_tool(paths, "mim")
    for i, pkg in enumerate(MIM_PACKAGES):
        run_step(f"安装 {pkg}", [mim, "install", pkg],
                 0.70 + 0.05 * i,
                 "mmcv/mmdet 需与 torch2.0.1+cu118 匹配的预编译轮子；"
                 "失败可重试，或继续用精灵口型。")
    run_step(f"安装 {MMPOSE_PACKAGE}",
             pip + ["install", "--no-deps", MMPOSE_PACKAGE], 0.85,
             "以 --no-deps 安装 mmpose，避开 chumpy 在 Windows 上编译失败；"
             "运行依赖下一步单独补齐。")
    run_step("补齐 mmpose 运行依赖",
             pip + ["install", *MMPOSE_EXTRA], 0.88,
             "安装 xtcocotools / json-tricks / munkres / matplotlib；"
             "检查网络与镜像。")
    progress("下载 MuseTalk 源码", 0.90)
    download_musetalk_source(root, log_cb=log, cancel=cancel, opener=opener)
    steps_done.append("下载 MuseTalk 源码")

    progress("逐项验证 import", 0.95)
    verified, failed = [], []
    for mod, label in VERIFY_IMPORTS:
        if cancel.is_set():
            raise JobCancelled("安装已取消（验证阶段）")
        rc, out, err = runner(
            [venv_py, "-c",
             f"import {mod};print(getattr({mod},'__version__','ok'))"],
            timeout=120)
        if rc == 0:
            verified.append({"module": mod, "version": out.strip().splitlines()[-1]
                             if out.strip() else "ok"})
            log(f"验证通过: {label} {verified[-1]['version']}")
        else:
            failed.append({"module": mod,
                           "error": (err or out).strip()[-300:]})
            log(f"验证失败: {label}: {failed[-1]['error']}")
    if failed:
        raise InstallError(
            "依赖验证失败: " + ", ".join(f["module"] for f in failed)
            + "。请重试安装（mmcv/mmpose 最常见），或继续用精灵口型")
    progress("完成", 1.0)
    return {"venv_dir": str(paths.venv_dir), "python310": py310,
            "steps": steps_done, "verified": verified,
            "source_dir": str(paths.source_dir)}


# ---------------------------------------------------------------------------
# Job 状态机：idle/running/cancelling/done/failed/cancelled
# ---------------------------------------------------------------------------


class JobManager:
    """单 job 串行执行器：进度、日志尾行、取消、重试。

    fn(progress_cb, log_cb, cancel_event) -> result(dict)
    progress_cb 接受 dict（含 progress 0..1）或 float。
    """

    STATES = ("idle", "running", "cancelling", "done", "failed", "cancelled")

    def __init__(self, log_tail_size: int = 50):
        self._lock = threading.Lock()
        self._state = "idle"
        self._kind: Optional[str] = None
        self._progress: Optional[float] = None
        self._message = ""
        self._log_tail: list[str] = []
        self._log_tail_size = log_tail_size
        self._error: Optional[str] = None
        self._result: Any = None
        self._started_at: Optional[float] = None
        self._finished_at: Optional[float] = None
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_fn: Optional[Callable] = None
        self._last_kind: Optional[str] = None

    @property
    def state(self) -> str:
        return self._state

    @property
    def running(self) -> bool:
        return self._state in ("running", "cancelling")

    def start(self, kind: str, fn: Callable) -> bool:
        """启动 job；已有 job 在跑返回 False（不排队、不打断）。"""
        with self._lock:
            if self.running:
                return False
            self._state = "running"
            self._kind = kind
            self._progress = 0.0
            self._message = ""
            self._error = None
            self._result = None
            self._started_at = time.time()
            self._finished_at = None
            self._cancel = threading.Event()
            self._last_fn = fn
            self._last_kind = kind
            cancel = self._cancel

        def progress_cb(info: Any) -> None:
            with self._lock:
                if isinstance(info, (int, float)):
                    self._progress = float(info)
                elif isinstance(info, dict):
                    if info.get("progress") is not None:
                        self._progress = float(info["progress"])
                    self._message = str(info.get("message")
                                        or info.get("file")
                                        or info.get("step") or self._message)

        def log_cb(message: str) -> None:
            with self._lock:
                self._log_tail.append(str(message))
                self._log_tail = self._log_tail[-self._log_tail_size:]

        def run() -> None:
            try:
                result = fn(progress_cb, log_cb, cancel)
                with self._lock:
                    self._result = result
                    self._progress = 1.0
                    self._state = "cancelled" if cancel.is_set() else "done"
            except JobCancelled as exc:
                with self._lock:
                    self._state = "cancelled"
                    self._error = str(exc)
            except Exception as exc:
                with self._lock:
                    self._state = "cancelled" if cancel.is_set() else "failed"
                    self._error = str(exc)
            finally:
                with self._lock:
                    self._finished_at = time.time()

        self._thread = threading.Thread(target=run, daemon=True,
                                        name=f"neural-job-{kind}")
        self._thread.start()
        return True

    def cancel(self) -> bool:
        with self._lock:
            if not self.running:
                return False
            self._state = "cancelling"
            self._cancel.set()
            return True

    def retry(self) -> bool:
        """重跑上一个 job（failed/cancelled 后）。"""
        if self._last_fn is None or self.running:
            return False
        return self.start(self._last_kind or "retry", self._last_fn)

    def wait(self, timeout: Optional[float] = None) -> bool:
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def status(self) -> dict:
        with self._lock:
            return {
                "state": self._state,
                "kind": self._kind,
                "progress": self._progress,
                "message": self._message,
                "log_tail": list(self._log_tail),
                "error": self._error,
                "result": self._result,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
            }
