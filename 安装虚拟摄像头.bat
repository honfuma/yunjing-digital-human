@echo off
chcp 936 >nul
title °²×°ÔÆ¾µĞéÄâÉãÏñÍ·
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\install_virtual_camera.ps1"
echo.
pause