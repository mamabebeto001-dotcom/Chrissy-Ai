@echo off
setlocal EnableExtensions
title Chrissy AI - Local Launcher
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python 3.11 or newer is required.
  echo Install Python and enable "Add Python to PATH".
  pause
  exit /b 1
)
where node >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Node.js 20 or newer is required.
  echo Install the LTS release of Node.js, then reopen this script.
  pause
  exit /b 1
)
where npm >nul 2>nul
if errorlevel 1 (
  echo [ERROR] npm was not found. Reinstall Node.js LTS with npm included.
  pause
  exit /b 1
)

if not exist "backend\.venv\Scripts\python.exe" (
  echo [1/6] Creating Python virtual environment...
  python -m venv backend\.venv
  if errorlevel 1 goto :failed
)
echo [2/6] Installing backend dependencies...
call backend\.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto :failed
call backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
if errorlevel 1 goto :failed

if not exist "backend\.env" (
  echo [3/6] Creating backend environment file...
  copy "backend\.env.example" "backend\.env" >nul
)
if not exist "frontend\.env.local" (
  echo [4/6] Creating frontend environment file...
  copy "frontend\.env.example" "frontend\.env.local" >nul
)

echo [5/6] Applying database migrations...
pushd backend
call .venv\Scripts\python.exe -m alembic upgrade head
if errorlevel 1 (
  popd
  goto :failed
)
popd

echo [6/6] Installing frontend dependencies if needed...
if not exist "frontend\node_modules" (
  pushd frontend
  call npm install
  if errorlevel 1 (
    popd
    goto :failed
  )
  popd
)

echo Starting Chrissy AI API and web app...
start "Chrissy AI API" cmd /k "cd /d ""%~dp0backend"" && .venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
timeout /t 3 /nobreak >nul
start "Chrissy AI Web" cmd /k "cd /d ""%~dp0frontend"" && npm run dev -- --host 127.0.0.1"
timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:5173"
echo.
echo Chrissy AI is starting.
echo Web app: http://127.0.0.1:5173
echo API docs: http://127.0.0.1:8000/docs
echo Note: chat uses ChrissyGPT only after you install a trained native checkpoint.
echo Keep both terminal windows open while using the app.
exit /b 0

:failed
echo.
echo [ERROR] Setup did not finish. Read the error above, fix it, and run this file again.
pause
exit /b 1
