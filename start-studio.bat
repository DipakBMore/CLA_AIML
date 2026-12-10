@echo off
rem Opens the ML Learning Studio through a small local web server.
rem Needs Python 3 (https://www.python.org/downloads/). Keep this file next to index.html.
cd /d "%~dp0"
start "" http://localhost:8000/index.html
python -m http.server 8000
if errorlevel 1 py -m http.server 8000
pause
