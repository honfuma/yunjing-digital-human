#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单独高速下载 MuseTalk 1.5 主权重 musetalkV15/unet.pth（多连接分段 + 断点续传 + SHA256 校验）。

用法（在项目根目录下）：
    python tools\\download_unet_fast.py
    python tools\\download_unet_fast.py --connections 8 --root .
脚本只依赖 Python 标准库，使用主环境的 Python 即可运行，不需要 neural-venv。
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request

TOTAL = 3_400_074_924
SHA256 = "7ebf6c98c181e20838e4c0054e96e944ac60d5d692cc01db42839fe11b787007"
URLS = [
    "https://hf-mirror.com/TMElyralab/MuseTalk/resolve/main/musetalkV15/unet.pth",
    "https://huggingface.co/TMElyralab/MuseTalk/resolve/main/musetalkV15/unet.pth",
]
DEFAULT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_print_lock = threading.Lock()
_SOURCE_LOCK = threading.Lock()
_SOURCE: dict = {"url": None, "time": 0.0}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


def resolve_source(force: bool = False) -> str:
    """向 hf-mirror 解析一次真实下载地址（302 → cas-bridge 签名 URL），所有线程共用，避免并发解析触发 429。"""
    with _SOURCE_LOCK:
        now = time.time()
        if _SOURCE["url"] and not force and now - _SOURCE["time"] < 1500:
            return _SOURCE["url"]
        if _SOURCE["url"] and force and now - _SOURCE["time"] < 8:
            return _SOURCE["url"]
        last = ""
        for base in URLS:
            try:
                req = urllib.request.Request(
                    base,
                    headers={
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) yunjing-unet-downloader/1.0",
                        "Range": "bytes=0-0",
                    },
                )
                opener = urllib.request.build_opener(_NoRedirect)
                try:
                    resp = opener.open(req, timeout=25)
                    # 源站直接返回 200/206，无需跟随重定向
                    _SOURCE.update(url=base, time=now)
                    log(f"下载源就绪：{base.split('/')[2]}（直连）")
                    return base
                except urllib.error.HTTPError as e:
                    loc = e.headers.get("Location") if e.headers else None
                    if e.code in (301, 302, 303, 307, 308) and loc:
                        _SOURCE.update(url=loc, time=now)
                        log(f"下载源就绪：{loc.split('/')[2]}（签名链接已刷新，有效期约 1 小时）")
                        return loc
                    last = f"{base.split('/')[2]} HTTP {e.code}"
            except Exception as ex:  # noqa: BLE001
                last = f"{base.split('/')[2]} {type(ex).__name__}: {str(ex)[:50]}"
        raise RuntimeError(f"无法解析下载地址（{last}）")


def log(msg: str) -> None:
    line = time.strftime("[%H:%M:%S] ") + msg
    with _print_lock:
        print(line, flush=True)


def human(n: float) -> str:
    return f"{n / 1048576:.1f} MB"


def file_size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_segment(idx: int, start: int, end: int, part_path: str,
                     stop: threading.Event, errors: list[str]) -> None:
    """下载 [start, end) 半开区间到 part_path，可断点续传。"""
    seg_len = end - start
    os.makedirs(os.path.dirname(part_path), exist_ok=True)
    attempt = 0
    while not stop.is_set():
        have = file_size(part_path)
        if have == seg_len:
            return
        if have > seg_len:
            os.remove(part_path)
            have = 0
        if have < 0:
            have = 0
        try:
            url = resolve_source(force=attempt > 0)
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) yunjing-unet-downloader/1.0",
                    "Range": f"bytes={start + have}-{end - 1}",
                    "Accept-Encoding": "identity",
                },
            )
            with urllib.request.urlopen(req, timeout=40) as resp:
                status = getattr(resp, "status", 200)
                if status == 200:
                    # 服务器不支持 Range：清空该段，从头下载
                    if have:
                        log(f"分段 {idx:02d} 源返回 200（不支持续传），该段从头下载")
                        os.remove(part_path)
                        have = 0
                    mode = "wb"
                elif status == 206:
                    mode = "ab"
                else:
                    raise urllib.error.HTTPError(url, status, "unexpected status", resp.headers, None)
                with open(part_path, mode) as f:
                    while have < seg_len and not stop.is_set():
                        chunk = resp.read(min(262144, seg_len - have))
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
            attempt = 0
            if have == seg_len:
                return
            time.sleep(0.8)
        except urllib.error.HTTPError as e:
            attempt += 1
            msg = f"分段 {idx:02d} 第 {attempt} 次失败（HTTP {e.code}），稍后续传"
            log(msg)
            if len(errors) < 30:
                errors.append(msg)
            # 401/403/429/410：签名链接或限流问题，刷新签名并退避
            if e.code in (401, 403, 410, 429):
                try:
                    resolve_source(force=True)
                except Exception as ex:  # noqa: BLE001
                    log(f"刷新下载源失败：{type(ex).__name__}: {str(ex)[:80]}")
                time.sleep(min(20.0, 4.0 + attempt * 2.0))
            else:
                time.sleep(min(8.0, 2.0 + attempt * 0.5))
        except Exception as e:  # noqa: BLE001
            attempt += 1
            if attempt % 5 == 0:
                try:
                    resolve_source(force=True)
                except Exception:  # noqa: BLE001
                    pass
            msg = f"分段 {idx:02d} 第 {attempt} 次失败（{type(e).__name__}: {str(e)[:60]}），3 秒后续传"
            log(msg)
            if len(errors) < 30:
                errors.append(msg)
            time.sleep(min(8.0, 2.0 + attempt * 0.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--connections", type=int, default=8)
    ap.add_argument("--segments", type=int, default=8)
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    models = os.path.join(root, "models")
    target_dir = os.path.join(models, "musetalkV15")
    target = os.path.join(target_dir, "unet.pth")
    parts_dir = os.path.join(target_dir, ".unet_dl_parts")
    os.makedirs(target_dir, exist_ok=True)

    if file_size(target) == TOTAL:
        log(f"unet.pth 已存在（{human(TOTAL)}），校验 SHA256 …")
        if sha256_of(target) == SHA256:
            log("SHA256 校验通过，无需下载。")
            return 0
        log("已有 unet.pth 校验不匹配，将重新下载到临时分段后再替换。")

    n = max(1, int(args.segments))
    bounds = [TOTAL * i // n for i in range(n + 1)]
    os.makedirs(parts_dir, exist_ok=True)
    stop = threading.Event()
    errors: list[str] = []

    # 清理上一轮遗留的 .part 占位文件（仅 0 字节时）
    stale = target + ".part"
    try:
        if os.path.exists(stale) and os.path.getsize(stale) == 0:
            os.remove(stale)
    except OSError:
        pass

    log(f"开始下载 musetalkV15/unet.pth，共 {human(TOTAL)}，{args.connections} 线程 / {n} 分段")
    log(f"目标：{target}")
    log(f"分段缓存：{parts_dir}（中断后再次运行本脚本会自动续传）")

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.connections))
    futures = [
        pool.submit(download_segment, i, bounds[i], bounds[i + 1],
                    os.path.join(parts_dir, f"seg_{i:02d}.bin"), stop, errors)
        for i in range(n)
    ]

    t0 = time.time()
    last_report = 0.0
    last_bytes = sum(file_size(os.path.join(parts_dir, f"seg_{i:02d}.bin")) for i in range(n))
    last_t = t0
    while not all(f.done() for f in futures):
        time.sleep(1.0)
        now = time.time()
        if now - last_report >= 10.0:
            done_b = sum(min(file_size(os.path.join(parts_dir, f"seg_{i:02d}.bin")),
                             bounds[i + 1] - bounds[i]) for i in range(n))
            inst_speed = max(0.0, (done_b - last_bytes) / max(now - last_t, 0.1))
            avg_speed = done_b / max(now - t0, 0.1)
            pct = done_b * 100.0 / TOTAL
            eta = (TOTAL - done_b) / avg_speed if avg_speed > 1 else 0
            log(f"进度 {pct:5.1f}%  {human(done_b)} / {human(TOTAL)}  速度 {inst_speed/1048576:.2f} MB/s（平均 {avg_speed/1048576:.2f}）  剩余约 {int(eta//60)}分{int(eta%60):02d}秒")
            last_report = now
            last_bytes = done_b
            last_t = now

    pool.shutdown(wait=False)
    done_b = sum(min(file_size(os.path.join(parts_dir, f"seg_{i:02d}.bin")),
                     bounds[i + 1] - bounds[i]) for i in range(n))
    if done_b != TOTAL:
        log(f"下载未完成：{human(done_b)} / {human(TOTAL)}。再次运行同一脚本会自动续传。")
        for e in errors[-5:]:
            log("  " + e)
        return 2

    log("全部分段下载完，正在合并为 unet.pth（约 3.4 GB，需 1 分钟左右）…")
    tmp = target + ".assembling"
    h = hashlib.sha256()
    with open(tmp, "wb") as out:
        for i in range(n):
            pp = os.path.join(parts_dir, f"seg_{i:02d}.bin")
            with open(pp, "rb") as f:
                while True:
                    b = f.read(8 * 1024 * 1024)
                    if not b:
                        break
                    out.write(b)
                    h.update(b)
        out.flush()
        os.fsync(out.fileno())
    digest = h.hexdigest()
    if file_size(tmp) != TOTAL or digest != SHA256:
        log(f"校验失败：size={file_size(tmp)} sha256={digest[:16]}…，保留临时文件以便排查。")
        return 3
    os.replace(tmp, target)
    try:
        shutil.rmtree(parts_dir)
    except OSError:
        pass
    try:
        if os.path.exists(stale):
            os.remove(stale)
    except OSError:
        pass
    log(f"完成：{target}")
    log(f"SHA256 校验通过：{digest}")
    log("下一步：回到云镜 v2.0.0 →「08 神经口型引擎」→ 校验/下载其余模型（还差约 1GB 小权重）或运行 单独下载安装神经依赖.bat。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n已中断。再次运行同一脚本会从分段断点继续。")
        sys.exit(130)
