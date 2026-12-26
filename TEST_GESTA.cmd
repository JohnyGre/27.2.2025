@echo off
cd /d "%~dp0"
if not exist ".gesta\Scripts\python.exe" python -m venv .gesta
if errorlevel 1 goto chyba
".gesta\Scripts\python.exe" -m pip install mediapipe==0.10.32 opencv-contrib-python
if errorlevel 1 goto chyba
set "GESTA_CAMERA=0"
set /p "GESTA_CAMERA=Cislo kamery (Enter = 0, externa casto 1): "
".gesta\Scripts\python.exe" gesta.py
if not errorlevel 1 exit /b 0
:chyba
pause
