#!/bin/bash
set -euo pipefail

project_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_root"
ml_python="${ML_PYTHON:-python3.12}"
if ! command -v "$ml_python" >/dev/null 2>&1; then
    echo "Provide Python 3.12 with ML_PYTHON=/absolute/path/to/python3.12 bash scripts/setup-ml.sh" >&2
    exit 1
fi
"$ml_python" -c 'import sys; assert sys.version_info[:2] == (3,12), "Use Python 3.12 for the tested environment"'
mkdir -p .local-data
"$ml_python" -m venv .local-data/ml-env
.local-data/ml-env/bin/python -m pip install --disable-pip-version-check --cache-dir .local-data/pip-cache -r analysis/requirements-lock-macos-arm64.txt
.local-data/ml-env/bin/python -m pip install --disable-pip-version-check --cache-dir .local-data/pip-cache --no-deps -r analysis/requirements-openface-inference.txt
.local-data/ml-env/bin/python -m pip install --disable-pip-version-check --cache-dir .local-data/pip-cache --no-build-isolation -e analysis
.local-data/ml-env/bin/python -m pilot_features setup-models --models .local-data/models --whisper-model small.en
.local-data/ml-env/bin/python -m pilot_features doctor

