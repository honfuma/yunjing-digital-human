#requires -Version 5.1
<#
  安装「云镜数字人摄像头」虚拟摄像头（仅写入当前用户注册表，无需管理员权限）
  用法：powershell -NoProfile -ExecutionPolicy Bypass -File tools\install_virtual_camera.ps1 [-Quiet]
#>
param([switch]$Quiet)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$vendor = Join-Path $root 'vendor\obs-virtualcam'
$dll64 = Join-Path $vendor 'obs-virtualcam-module64.dll'
$dll32 = Join-Path $vendor 'obs-virtualcam-module32.dll'
$camName = '云镜数字人摄像头'
$clsid = '{A3FCE0F5-3493-419F-958A-ABA1250EC20B}'
$cat = '{860BB310-5D01-11d0-BD3B-00A0C911CE86}'
$filterHex = '02000000000020000100000000000000307069330800000000000000010000000000000000000000307479330000000038000000480000007669647300001000800000AA00389B714E56313200001000800000AA00389B71'
$filterBytes = [byte[]]::new($filterHex.Length / 2)
for ($i = 0; $i -lt $filterBytes.Length; $i++) { $filterBytes[$i] = [Convert]::ToByte($filterHex.Substring($i * 2, 2), 16) }

function Say($msg, $color = 'Gray') { if (-not $Quiet) { Write-Host $msg -ForegroundColor $color } }

if (-not (Test-Path -LiteralPath $dll64)) {
    Write-Host "[错误] 缺少虚拟摄像头驱动文件：$dll64" -ForegroundColor Red
    Write-Host "请确认项目文件夹完整解压，vendor\obs-virtualcam 下应包含 module64.dll。" -ForegroundColor Red
    exit 1
}

function Register-Camera([string]$base, [string]$dllPath) {
    $clsidKey = "HKCU:\$base\CLSID\$clsid"
    $inproc = "$clsidKey\InprocServer32"
    New-Item -Path $inproc -Force | Out-Null
    Set-Item -Path $clsidKey -Value $camName
    Set-Item -Path $inproc -Value $dllPath
    New-ItemProperty -Path $inproc -Name 'ThreadingModel' -Value 'Both' -PropertyType String -Force | Out-Null

    $alias = "HKCU:\$base\OBSVirtualCamVideo"
    New-Item -Path "$alias\CLSID" -Force | Out-Null
    Set-Item -Path $alias -Value 'OBS Virtual Camera'
    Set-Item -Path "$alias\CLSID" -Value $clsid

    $inst = "HKCU:\$base\CLSID\$cat\Instance\$clsid"
    New-Item -Path $inst -Force | Out-Null
    New-ItemProperty -Path $inst -Name 'FriendlyName' -Value $camName -PropertyType String -Force | Out-Null
    New-ItemProperty -Path $inst -Name 'CLSID' -Value $clsid -PropertyType String -Force | Out-Null
    New-ItemProperty -Path $inst -Name 'FilterData' -PropertyType Binary -Value $filterBytes -Force | Out-Null
}

try {
    Register-Camera 'Software\Classes' $dll64
    Say "  [OK] 已注册 64 位虚拟摄像头驱动" 'Green'
    if (Test-Path -LiteralPath $dll32) {
        Register-Camera 'Software\Classes\WOW6432Node' $dll32
        Say "  [OK] 已注册 32 位虚拟摄像头驱动（兼容 32 位直播软件）" 'Green'
    } else {
        Say "  [提示] 未找到 32 位驱动，已跳过（64 位直播伴侣不受影响）" 'Yellow'
    }
    Say ""
    Say "  「$camName」安装完成！" 'Green'
    Say "  · 现在可以在直播伴侣的「添加摄像头」里看到该设备" 'Gray'
    Say "  · 如果直播伴侣已经打开，请重启直播伴侣后查看" 'Gray'
    exit 0
} catch {
    Write-Host "[错误] 注册表写入失败：$($_.Exception.Message)" -ForegroundColor Red
    exit 1
}