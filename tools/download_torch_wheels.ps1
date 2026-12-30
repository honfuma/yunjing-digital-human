# 云镜数字人 · 单独下载并安装 PyTorch cu118 神经引擎依赖
# 用法：先关闭/取消云镜里正在进行的「安装依赖」任务，然后双击根目录的
#       「单独下载安装神经依赖.bat」；中断后再次双击会从断点续传。
param(
    [string]$Root = (Split-Path -Parent $PSScriptRoot),
    [switch]$TorchOnly,
    [switch]$NoRest
)
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Say($m) { Write-Host "[$(Get-Date -Format 'HH:mm:ss')] $m" }

if (-not (Test-Path $Root)) { Write-Host "找不到程序目录：$Root"; exit 1 }
$venvDir = Join-Path $Root "neural-venv"
$venvPy  = Join-Path $venvDir "Scripts\python.exe"
$wheels  = Join-Path $Root "wheels"

# 1) 找 Python 3.10 并建/补 venv
if (-not (Test-Path $venvPy)) {
    $py310 = $null
    foreach ($cand in @(
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python310\python.exe"),
        "C:\Python310\python.exe") ) {
        if (Test-Path $cand) { $py310 = $cand; break }
    }
    if (-not $py310) {
        try { $py310 = (& py -3.10 -c "import sys;print(sys.executable)" 2>$null | Select-Object -Last 1).Trim() } catch {}
    }
    if (-not $py310 -or -not (Test-Path $py310)) {
        Write-Host "未找到 Python 3.10。请先安装 Python 3.10 64 位（python.org）。"; exit 1
    }
    Say "创建 neural-venv ← $py310"
    & $py310 -m venv $venvDir
}

# 2) 下载三个本地 wheel（支持断点续传 + 多镜像）
$files = @(
    @{ Name = "torch-2.0.1+cu118-cp310-cp310-win_amd64.whl";       Size = 2619146901; Url = "torch-2.0.1%2Bcu118-cp310-cp310-win_amd64.whl" },
    @{ Name = "torchvision-0.15.2+cu118-cp310-cp310-win_amd64.whl"; Size = 4947556;    Url = "torchvision-0.15.2%2Bcu118-cp310-cp310-win_amd64.whl" },
    @{ Name = "torchaudio-2.0.2+cu118-cp310-cp310-win_amd64.whl";  Size = 2459856;    Url = "torchaudio-2.0.2%2Bcu118-cp310-cp310-win_amd64.whl" }
)
$bases = @(
    @{ Label = "阿里云镜像"; Base = "https://mirrors.aliyun.com/pytorch-wheels/cu118" },
    @{ Label = "上海交大镜像"; Base = "https://mirror.sjtu.edu.cn/pytorch-wheels/cu118" },
    @{ Label = "PyTorch 官方源"; Base = "https://download.pytorch.org/whl/cu118" }
)

New-Item -ItemType Directory -Force -Path $wheels | Out-Null
$ok = $true
foreach ($f in $files) {
    $out = Join-Path $wheels $f.Name
    $done = $false
    if ((Test-Path $out) -and ((Get-Item $out).Length -eq $f.Size)) {
        Say "$($f.Name) 已下载完整，跳过"
        $done = $true
    }
    if (-not $done) {
        if (Test-Path $out) {
            $have = (Get-Item $out).Length
            if ($have -gt $f.Size) { Remove-Item $out -Force; $have = 0 }
            Say "$($f.Name) 已有 $([math]::Round($have/1MB,1)) MB / $([math]::Round($f.Size/1MB,1)) MB，准备续传"
        }
        foreach ($m in $bases) {
            if ($done) { break }
            $url = "$($m.Base)/$($f.Url)"
            for ($try = 1; $try -le 8 -and -not $done; $try++) {
                $have = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
                Say "从 $($m.Label) 下载 $($f.Name)（第 $try 次，已下 $([math]::Round($have/1MB,1)) MB）"
                & curl.exe -L --fail --progress-bar --connect-timeout 20 --retry 5 --retry-delay 5 --retry-all-errors -C - -o $out $url
                $rc = $LASTEXITCODE
                $now = if (Test-Path $out) { (Get-Item $out).Length } else { 0 }
                if ($now -eq $f.Size) {
                    Say "下载完成：$($f.Name)（$([math]::Round($now/1MB,1)) MB）"
                    $done = $true
                } elseif ($rc -eq 33 -or $now -gt $f.Size) {
                    Say "该镜像不支持断点续传或文件异常（curl=$rc），删除残件重下"
                    Remove-Item $out -Force -ErrorAction SilentlyContinue
                } elseif ($now -lt $have) {
                    Say "进度回退，检查网络后重试"
                } elseif ($rc -ne 0) {
                    Say "curl 退出码 $rc，5 秒后重试"
                    Start-Sleep -Seconds 5
                }
            }
        }
    }
    if (-not (Test-Path $out) -or (Get-Item $out).Length -ne $f.Size) {
        Write-Host "❌ $($f.Name) 尚未下载完整，可稍后再次双击本脚本续传。"; $ok = $false
        break
    }
}
if (-not $ok) { Read-Host "按回车退出"; exit 1 }

# 3) 校验 wheel 可读（zip 目录），安装到 neural-venv（不联网下大包）
Say "校验本地 wheel 并安装 torch 2.0.1+cu118 到 neural-venv ..."
$idx = "https://pypi.tuna.tsinghua.edu.cn/simple"
$env:PIP_INDEX_URL = $idx
$env:PIP_DEFAULT_TIMEOUT = "60"
$pip = @($venvPy, "-m", "pip")
& $venvPy -m pip install -U pip setuptools wheel -i $idx --disable-pip-version-check
& $venvPy -m pip install filelock typing-extensions sympy networkx jinja2 fsspec numpy==1.23.5 pillow==10.3.0 -i $idx --disable-pip-version-check
foreach ($f in $files) {
    $p = Join-Path $wheels $f.Name
    & $venvPy -c "import sys,zipfile; zipfile.ZipFile(sys.argv[1]).close()" $p
    if ($LASTEXITCODE -ne 0) { Write-Host "❌ wheel 损坏：$p"; Read-Host "按回车退出"; exit 1 }
    & $venvPy -m pip install --no-index --no-deps --force-reinstall $p --disable-pip-version-check
    if ($LASTEXITCODE -ne 0) { Write-Host "❌ 安装失败：$($f.Name)"; Read-Host "按回车退出"; exit 1 }
}

# 4) 验证 torch + CUDA
Say "验证 torch / CUDA ..."
& $venvPy -c "import torch,sys; print('torch',torch.__version__,'cuda',torch.version.cuda,'available',torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
if ($LASTEXITCODE -ne 0) { Write-Host "❌ torch 导入失败"; Read-Host "按回车退出"; exit 1 }

if ($TorchOnly) { Write-Host "`n✅ torch 已单独安装完成。"; Read-Host "按回车退出"; exit 0 }
if ($NoRest) { Read-Host "按回车退出"; exit 0 }

# 5) 继续装 MuseTalk 其余依赖（小包，走清华源）
Say "安装 requirements-neural.txt ..."
$req = Join-Path $Root "requirements-neural.txt"
if (Test-Path $req) {
    & $venvPy -m pip install -r $req -i $idx --disable-pip-version-check
} else {
    Say "缺少 $req，跳过其余依赖"
}
Say "安装 openmim ..."
& $venvPy -m pip install -U openmim -i $idx --disable-pip-version-check
$mim = Join-Path $venvDir "Scripts\mim.exe"
if (Test-Path $mim) {
    foreach ($pkg in @("mmengine", "mmcv==2.0.1", "mmdet==3.1.0", "mmpose==1.1.0")) {
        Say "mim install $pkg ..."
        & $mim install $pkg
    }
}
Say "逐项验证 import ..."
& $venvPy -c @"
mods = ['torch','torchvision','torchaudio','cv2','numpy','diffusers','transformers','librosa','mmcv','mmdet','mmpose']
bad = []
for m in mods:
    try:
        __import__(m); print('OK  ', m)
    except Exception as e:
        print('FAIL', m, type(e).__name__, e); bad.append(m)
print('RESULT', 'ALL_OK' if not bad else ('MISSING ' + ','.join(bad)))
"@
Write-Host "`n完成。回到云镜「08 神经口型引擎」点「重新检测」，再点「下载模型」补齐剩余权重即可。"
Read-Host "按回车退出"