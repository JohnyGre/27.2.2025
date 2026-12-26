@echo off
setlocal
cd /d "%~dp0"
set "PY=.gesta\Scripts\python.exe"
if exist "%PY%" goto check
set "V2=%USERPROFILE%\Downloads\27.2.2025-test-gesta-mediapipe-v2\27.2.2025-test-gesta-mediapipe-v2"
if exist "%V2%\.gesta\Scripts\python.exe" (
  set "PY=%V2%\.gesta\Scripts\python.exe"
  goto check
)
python -m venv .gesta
if errorlevel 1 goto failed
:check
"%PY%" -c "import cv2, mediapipe, numpy" 2>nul
if not errorlevel 1 goto start
python -m venv .gesta
if errorlevel 1 goto failed
set "PY=.gesta\Scripts\python.exe"
"%PY%" -m pip install mediapipe==0.10.32 opencv-contrib-python
if errorlevel 1 goto failed
:start
"%PY%" kurzor_v3.py
if not errorlevel 1 exit /b 0
:failed
pause
