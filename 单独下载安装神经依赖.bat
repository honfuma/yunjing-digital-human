@echo off
chcp 65001 >nul
setlocal
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
where pwsh >nul 2>nul
if not errorlevel 1 (
  pwsh -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\tools\download_torch_wheels.ps1" -Root "%ROOT%"
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\tools\download_torch_wheels.ps1" -Root "%ROOT%"
)