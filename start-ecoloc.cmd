@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Starting ECoLoc local workbench on http://127.0.0.1:8080/ ...
echo Keep this window open while using ECoLoc (press Ctrl+C to stop).
echo.
pixi run --locked --no-install import-case --port 8080
if errorlevel 1 (
  echo.
  echo ECoLoc exited with an error.
  pause
)
