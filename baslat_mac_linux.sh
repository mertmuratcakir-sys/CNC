#!/usr/bin/env bash
# CNC Simulator — macOS / Linux başlatıcı
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "İlk kurulum: sanal ortam ve paketler (bir kez)..."
  python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/python -m pip install -r requirements.txt || { echo "Kurulum başarısız"; exit 1; }
fi
HOST=127.0.0.1 OPEN_BROWSER=1 .venv/bin/python app.py
