#requires -Version 5.1
<#
  卸载「云镜数字人摄像头」虚拟摄像头（仅清理当前用户注册表中的本软件条目）
  用法：powershell -NoProfile -ExecutionPolicy Bypass -File tools\uninstall_virtual_camera.ps1 [-Quiet]
#>
param([switch]$Quiet)

$ErrorActionPreference = 'SilentlyContinue'
$clsid = '{A3FCE0F5-3493-419F-958A-ABA1250EC20B}'
$cat = '{860BB310-5D01-11d0-BD3B-00A0C911CE86}'

function Say($msg, $color = 'Gray') { if (-not $Quiet) { Write-Host $msg -ForegroundColor $color } }

$removed = 0
foreach ($base in @('Software\Classes', 'Software\Classes\WOW6432Node')) {
    foreach ($rel in @("CLSID\$clsid", "CLSID\$cat\Instance\$clsid")) {
        $p = "HKCU:\$base\$rel"
        if (Test-Path -LiteralPath $p) {
            Remove-Item -LiteralPath $p -Recurse -Force
            $removed++
        }
    }
    # 只删除指向本摄像头 CLSID 的别名，避免影响用户另行安装的 OBS
    $alias = "HKCU:\$base\OBSVirtualCamVideo"
    $cur = (Get-ItemProperty -LiteralPath "$alias\CLSID" -Name '(default)').'(default)'
    if ($cur -eq $clsid) {
        Remove-Item -LiteralPath $alias -Recurse -Force
        $removed++
    }
}

if ("$removed" -ne "0") {
    Say ""
    Say "  「云镜数字人摄像头」已卸载（清理了 $removed 项注册表条目）。" 'Green'
    Say "  已打开的直播伴侣需要重启才能刷新设备列表。" 'Gray'
} else {
    Say "  未发现已安装的「云镜数字人摄像头」，无需卸载。" 'Yellow'
}
exit 0