@echo off
title BROHUHA AI Resume Analyzer
setlocal

if not exist "%~dp0venvapp\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at venvapp\Scripts\python.exe
    echo Please create venvapp and install App\requirements.txt first.
    pause
    exit /b 1
)

echo Starting BROHUHA AI Resume Analyzer (loading AI models, please wait)...
pushd "%~dp0App"
start "" powershell -NoProfile -WindowStyle Hidden -Command "while ($true) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8000'; break } } catch {}; Start-Sleep -Seconds 1 }"
"%~dp0venvapp\Scripts\python.exe" App.py
popd
pause
