#!/bin/bash
set -euo pipefail

project_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_root"
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: bash scripts/extract-video-data.sh INPUT_FILE_OR_FOLDER [OUTPUT_FOLDER]" >&2
    exit 2
fi
if [ ! -x .local-data/ml-env/bin/python ]; then
    echo "Run scripts/setup-ml.sh once to prepare the local environment and models." >&2
    exit 2
fi
ml_input="$1"
ml_output="${2:-.local-data/results/study}"
exec .local-data/ml-env/bin/python -m pilot_features run "$ml_input" \
    --out "$ml_output" --profile full --roles all --whisper-model small.en --workers 2 --resume
