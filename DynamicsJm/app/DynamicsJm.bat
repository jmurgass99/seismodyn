@echo off
REM Launch the DynamicsJm desktop UI (Tkinter).
REM Double-click this file to start. No browser, no server.
cd /d "%~dp0\.."
start "" pythonw "%~dp0\desktop.py"
