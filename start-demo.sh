#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f models/guftagu-v4/model.safetensors ]]; then
  OMP_NUM_THREADS=5 .venv/bin/python release_eval.py export
fi
exec .venv/bin/python demo.py --model models/guftagu-v4 --port "${PORT:-7862}"
