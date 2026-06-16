#!/usr/bin/env bash
# One-click launcher (macOS / Linux).
# 1. Creates a Python venv and installs dependencies on first run.
# 2. Auto-installs Ollama, starts it, and pulls the Gemma 4 model (best-effort).
# 3. Launches the app; your browser opens automatically.
set -u
cd "$(dirname "$0")"

OS="$(uname -s)"
AI_MODEL="${F1_AI_MODEL:-gemma4:e4b}"

# ----------------------------------------------------------------------------
# Python environment
# ----------------------------------------------------------------------------
PY="$(command -v python3 || true)"
if [ -z "$PY" ]; then
  echo "[!] Python 3.10+ is required. Install it from https://www.python.org/downloads/ then re-run."
  exit 1
fi
if [ ! -x ".venv/bin/python" ]; then
  echo "First run: creating virtual environment and installing dependencies. This may take a few minutes..."
  "$PY" -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  python -m pip install --upgrade pip >/dev/null
  pip install -r requirements.txt
else
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

# ----------------------------------------------------------------------------
# AI model setup (open-source, local). Best-effort: never blocks the app.
# ----------------------------------------------------------------------------
ollama_up() { curl -s -o /dev/null http://localhost:11434/api/version 2>/dev/null; }

setup_ai() {
  echo "Setting up the local open-source AI model ($AI_MODEL via Ollama)..."
  if ! command -v ollama >/dev/null 2>&1; then
    echo "  Installing Ollama..."
    if [ "$OS" = "Darwin" ]; then
      if command -v brew >/dev/null 2>&1; then
        brew install ollama >/dev/null 2>&1 || { echo "  [!] brew install failed."; return 1; }
      else
        echo "  [!] Homebrew not found. Install Ollama from https://ollama.com/download then re-run."
        echo "      (The app will still run without the AI layer.)"
        return 1
      fi
    else  # Linux
      curl -fsSL https://ollama.com/install.sh | sh || { echo "  [!] Ollama install failed."; return 1; }
    fi
  fi

  # Start the server if it isn't already responding.
  if ! ollama_up; then
    echo "  Starting Ollama server..."
    nohup ollama serve >/dev/null 2>&1 &
    for _ in $(seq 1 30); do ollama_up && break; sleep 1; done
  fi
  if ! ollama_up; then
    echo "  [!] Ollama server did not start. The app will run without the AI layer."
    return 1
  fi

  echo "  Pulling $AI_MODEL (first time only; this can take a few minutes)..."
  ollama pull "$AI_MODEL" || { echo "  [!] Model pull failed. The app will run without the AI layer."; return 1; }
  echo "  AI model ready."
}

# Run AI setup unless explicitly disabled.
if [ "${F1_SKIP_AI:-0}" != "1" ]; then
  setup_ai || true
fi
export F1_AI_MODEL="$AI_MODEL"

# ----------------------------------------------------------------------------
# Launch
# ----------------------------------------------------------------------------
echo "Launching F1 Race Predictor (your browser will open automatically)..."
streamlit run app.py
