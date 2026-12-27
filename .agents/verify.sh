#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
python -m unittest discover -s tests -v
ruff check --select E9,F .
python -m compileall -q *.py
