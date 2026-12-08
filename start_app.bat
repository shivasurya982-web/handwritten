@echo off
title Handwritten Digit Recognizer Launcher
cd /d "%~dp0"

echo Starting Flask Backend (port 5000)...
start "DigitCNN Backend" cmd /k "cd /d "%~dp0backend" && .\.venv\Scripts\python.exe app.py"

timeout /t 2 /nobreak >nul

echo Starting Vite Frontend (port 5173)...
start "DigitCNN Frontend" cmd /k "cd /d "%~dp0frontend" && npm run dev"

echo.
echo Both servers are launching in separate windows.
echo Open http://localhost:5173 in your browser.
