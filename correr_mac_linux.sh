#!/usr/bin/env bash
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "Preparando el entorno, la primera vez tarda unos minutos..."
  python3 -m venv .venv
  source .venv/bin/activate
  pip install --upgrade pip
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt
else
  source .venv/bin/activate
fi
streamlit run app.py
