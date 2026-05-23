@echo off
REM Same as DynamicsJm.bat but keeps the console open and shows tracebacks.
cd /d "%~dp0\.."
python "%~dp0\desktop.py"
pause
