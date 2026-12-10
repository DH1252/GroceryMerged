@echo off
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
"%~dp0.venv\Scripts\python.exe" -m src.gui
