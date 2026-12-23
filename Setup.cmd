@echo off
setlocal
title DouZero Table - source setup
pushd "%~dp0" || exit /b 1
set "PYTHONHOME="
set "PYTHONPATH="
if exist runtime\python.exe (
  echo Offline version detected. Run Start.cmd directly.
  popd
  exit /b 0
)
if not exist .venv\Scripts\python.exe (
  py -3.12 -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements.txt || goto fail
"%PY%" -B tests\smoke.py || goto fail
echo Setup complete. Double-click Start.cmd to play.
pause
popd
exit /b 0
:fail
echo Setup failed. Check Python 3.12 x64, network access and README.md.
pause
popd
exit /b 1
