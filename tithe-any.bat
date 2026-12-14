@echo off
setlocal
set PYTHONIOENCODING=utf-8
set "PYTHONPATH=%~dp0"
python -X utf8 -m tany %*
if "%~2"=="" pause
