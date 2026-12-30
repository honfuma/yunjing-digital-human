@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

set "PY="
if exist "%ROOT%\neural-venv\Scripts\python.exe" set "PY=%ROOT%\neural-venv\Scripts\python.exe"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined PY (
  for /f "delims=" %%i in ('where py 2^>nul') do if not defined PY set "PY=%%i"
)
if not defined PY (
  echo 未找到 Python，请先确认已安装 Python 3.10 或 3.11。
  pause
  exit /b 1
)

echo ============================================================
echo  云镜数字人 · 单独下载 musetalkV15\unet.pth（约 3.4 GB）
echo  多连接分段、断点续传、完成后自动校验 SHA256
echo  目标：%ROOT%\models\musetalkV15\unet.pth
echo  中断后再次双击本脚本会自动续传。
echo ============================================================
echo.
"%PY%" "%ROOT%\tools\download_unet_fast.py" --root "%ROOT%" --connections 8 --segments 8
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
  echo 下载并校验完成，可以回到云镜 v2.0.0 的「08 神经口型引擎」继续补齐其余模型。
) else (
  echo 下载未完成（退出码 %RC%），再次双击本脚本即可断点续传。
)
pause
exit /b %RC%
