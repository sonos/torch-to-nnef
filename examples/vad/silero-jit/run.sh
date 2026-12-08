#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Set up an isolated venv with pinned deps (idempotent).
source ../../bootstrap-uv.sh
source .venv/bin/activate

echo "[vad/silero-jit] Exporting silero_vad.jit to NNEF..."
python export.py
echo "[vad/silero-jit] Checking streaming parity and measuring runtime..."
python streaming.py --benchmark --report streaming_report.json
echo "[vad/silero-jit] Done. See generated .nnef.tgz and streaming_report.json."
