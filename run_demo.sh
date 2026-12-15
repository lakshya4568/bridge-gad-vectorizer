#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export GAD_DEMO_HOST="${GAD_DEMO_HOST:-127.0.0.1}"
export GAD_DEMO_PORT="${GAD_DEMO_PORT:-7860}"
echo "Starting Railway Bridge GAD -> AutoCAD DXF Executive Demo..."
echo "Open in browser: http://${GAD_DEMO_HOST}:${GAD_DEMO_PORT}"
exec "$ROOT/.venv_demo/bin/python" "$ROOT/gad_hybrid/demo_app.py"
