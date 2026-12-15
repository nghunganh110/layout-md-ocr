#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

export PYTHONPATH="${PYTHONPATH:-/app/src}:$(pwd)/src"
APP_WORKERS="${APP_WORKERS:-1}"
APP_BIND="${APP_BIND:-0.0.0.0}"
APP_PORT="${APP_PORT:-8000}"

exec uvicorn layout_md_ocr.main:app \
  --host "${APP_BIND}" \
  --port "${APP_PORT}" \
  --workers "${APP_WORKERS}" \
  --log-level info
