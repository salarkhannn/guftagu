#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f models/guftagu-v4-F/model.safetensors ]]; then
  OMP_NUM_THREADS=5 .venv/bin/python pipeline.py export F
  mv models/merged-F models/guftagu-v4-F
fi
exec .venv/bin/python demo.py --model models/guftagu-v4-F --port "${PORT:-7863}"
