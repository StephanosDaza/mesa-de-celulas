@echo off
cd /d "%~dp0"
if not exist .venv (
  echo Preparando el entorno, la primera vez tarda unos minutos...
  python -m venv .venv
  call .venv\Scripts\activate
  python -m pip install --upgrade pip
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate
)
streamlit run app.py
pause
