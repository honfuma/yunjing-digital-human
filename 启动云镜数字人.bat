@echo off
chcp 936 >nul
title 云镜数字人直播助手
cd /d "%~dp0"

set "PY_CMD="
where py >nul 2>nul
if not errorlevel 1 (
  py -3.11 -c "import numpy, cv2, PIL, pyvirtualcam, sounddevice" >nul 2>nul
  if not errorlevel 1 set "PY_CMD=py"
)
if not defined PY_CMD (
  python -c "import numpy, cv2, PIL, pyvirtualcam, sounddevice" >nul 2>nul
  if not errorlevel 1 set "PY_CMD=python"
)
if not defined PY_CMD (
  echo.
  echo  [错误] 未找到可用的 Python 3.11 运行环境，或缺少依赖库。
  echo.
  echo  请在项目目录下执行一次：
  echo    py -3.11 -m pip install -r requirements.txt
  echo.
  pause
  exit /b 1
)

rem 每次启动都刷新一次虚拟摄像头注册（写入当前用户注册表，无需管理员权限，约 0.3 秒）
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\install_virtual_camera.ps1" -Quiet >nul 2>nul

if "%PY_CMD%"=="py" (
  start "" pyw -3.11 "%~dp0app.py"
) else (
  start "" pythonw "%~dp0app.py"
)
exit /b 0