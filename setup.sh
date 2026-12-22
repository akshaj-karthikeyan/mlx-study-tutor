#!/bin/bash
set -e

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Error: This project requires an Apple Silicon Mac (M1 or newer) to run MLX."
  exit 1
fi

echo "==> Creating isolated Python virtual environment (.venv)..."
python3 -m venv .venv
source .venv/bin/activate

echo "==> Installing dependencies (mlx-lm & streamlit)..."
pip install --upgrade pip
pip install -r requirements.txt

echo "==> Validating and splitting dataset..."
python3 prepare_dataset.py

echo "==> Setup complete! Launching Streamlit UI..."
streamlit run app.py
