@echo off
REM One-click launcher (Windows).
REM 1. Creates a Python venv and installs dependencies on first run.
REM 2. Auto-installs Ollama, starts it, and pulls the Gemma 4 model (best-effort).
REM 3. Launches the app; your browser opens automatically.
setlocal
cd /d "%~dp0"

if "%F1_AI_MODEL%"=="" set "F1_AI_MODEL=gemma4:e4b"

where python >nul 2>nul
if errorlevel 1 (
  echo [!] Python 3.10+ is required. Install it from https://www.python.org/downloads/ then re-run.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo First run: creating virtual environment and installing dependencies. This may take a few minutes...
  python -m venv .venv
  call ".venv\Scripts\activate.bat"
  python -m pip install --upgrade pip >nul
  pip install -r requirements.txt
) else (
  call ".venv\Scripts\activate.bat"
)

if "%F1_SKIP_AI%"=="1" goto run

echo Setting up the local open-source AI model (%F1_AI_MODEL% via Ollama)...
where ollama >nul 2>nul
if errorlevel 1 (
  echo   Installing Ollama via winget...
  winget install --id Ollama.Ollama -e --silent --accept-package-agreements --accept-source-agreements
  if errorlevel 1 (
    echo   [!] Automatic install failed. Get Ollama from https://ollama.com/download then re-run.
    echo       The app will still run without the AI layer.
    goto run
  )
)

REM Start the server in the background (harmless if a service is already running).
start "" /b ollama serve >nul 2>nul

REM Wait up to ~30s for the server to respond.
set /a tries=0
:waitloop
curl -s -o nul http://localhost:11434/api/version
if not errorlevel 1 goto pull
set /a tries+=1
if %tries% geq 30 (
  echo   [!] Ollama server did not start. The app will run without the AI layer.
  goto run
)
timeout /t 1 >nul
goto waitloop

:pull
echo   Pulling %F1_AI_MODEL% (first time only; this can take a few minutes)...
ollama pull %F1_AI_MODEL%
if errorlevel 1 echo   [!] Model pull failed. The app will run without the AI layer.

:run
echo Launching F1 Race Predictor (your browser will open automatically)...
streamlit run app.py
endlocal
