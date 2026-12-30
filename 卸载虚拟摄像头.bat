@echo off
chcp 936 >nul
title Ğ¶ÔØÔÆ¾µĞéÄâÉãÏñÍ·
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\uninstall_virtual_camera.ps1"
echo.
pause