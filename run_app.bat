@echo off
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_app.ps1"
if errorlevel 1 (
    echo.
    echo Gagal menjalankan CulturaLens AI.
    pause
)
