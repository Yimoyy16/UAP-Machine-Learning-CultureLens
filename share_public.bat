@echo off
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0share_public.ps1"
if errorlevel 1 (
    echo.
    echo Gagal membuka link publik.
    pause
)
