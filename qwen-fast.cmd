@echo off
chcp 65001 >nul

where pwsh >nul 2>nul
if not errorlevel 1 (
    pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0qwen-fast.ps1" %*
) else (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0qwen-fast.ps1" %*
)

if errorlevel 1 pause
