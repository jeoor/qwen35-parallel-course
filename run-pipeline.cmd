@echo off
setlocal
cd /d "%~dp0"
python -u run-pipeline.py
if errorlevel 1 echo Benchmark failed. Please share the error or the failed ZIP.
pause
