#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Rebuild the data in a clean checkout with private/*.txt and models/{base,instruct}.
python data.py
mkdir -p private/v3
cp -r prepared private/v3/
python v4_data.py
cmp private/v4/prepared/manifest.json evidence/v4/manifest.json
mkdir -p private/fresh/climb
cp demo_ppl.py pipeline.py evaluation.py experiment.py refine.py release_eval.py optimize.py hill.py recovery.py chat-patterns.json extra-probes.tsv dialogue.tsv conversations.tsv final-check.tsv prompts.jsonl private/fresh/
cp climb/dev.tsv climb/holdout.tsv private/fresh/climb/
cp -r private/v4/prepared private/fresh/
cd private/fresh
python -m zipfile -c ../v4-core.zip *.py *.tsv *.jsonl chat-patterns.json climb prepared
