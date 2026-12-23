#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-systemd}"
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$APP_DIR/.venv}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
USE_MIRROR="${USE_MIRROR:-true}"

cd "$APP_DIR"

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created $APP_DIR/.env from .env.example. Set DEEPSEEK_API_KEY before starting the service."
fi

if [ "$MODE" = "docker" ]; then
  docker compose up -d --build
  echo "EvoHyper Docker service started on port $PORT."
  exit 0
fi

if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

PIP_ARGS=()
if [ "$USE_MIRROR" = "true" ]; then
  PIP_ARGS=(-i https://pypi.tuna.tsinghua.edu.cn/simple)
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  export USE_MODELSCOPE=true
fi

pip install --upgrade pip "${PIP_ARGS[@]}"
pip install -r requirements.txt "${PIP_ARGS[@]}"
pip install -e . --no-deps

if [ "$MODE" = "systemd" ]; then
  SERVICE_SRC="$APP_DIR/deploy/evohyper.service"
  SERVICE_DST="/etc/systemd/system/evohyper.service"
  sed "s|/opt/EvoHyper|$APP_DIR|g" "$SERVICE_SRC" | sudo tee "$SERVICE_DST" >/dev/null
  sudo systemctl daemon-reload
  sudo systemctl enable --now "evohyper.service"
  sudo systemctl status "evohyper.service" --no-pager || true
  echo "EvoHyper systemd service installed and started on $HOST:$PORT."
elif [ "$MODE" = "foreground" ]; then
  exec "$VENV_DIR/bin/evohyper" serve --host "$HOST" --port "$PORT"
else
  nohup "$VENV_DIR/bin/evohyper" serve --host "$HOST" --port "$PORT" > "$APP_DIR/evohyper_server.log" 2>&1 < /dev/null &
  echo "EvoHyper background service started (PID=$!) on $HOST:$PORT."
fi
