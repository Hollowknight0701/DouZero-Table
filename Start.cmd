@echo off
setlocal
title DouZero Table
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONIOENCODING=utf-8"
set "PY=runtime\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo This is the source tree. Download DouZero-Table-Windows-x64.zip from Releases
  echo or install Python 3.12 x64 and run Setup.cmd first.
  goto fail
)
"%PY%" -B -s src\table\launch.py
if errorlevel 1 goto fail
popd
exit /b 0
:fail
echo Check README.md and data\startup.log for details.
pause
popd
exit /b 1
