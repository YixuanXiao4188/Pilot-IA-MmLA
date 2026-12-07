#!/bin/bash
set -euo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_root"
if [ "$#" -ne 2 ]; then
    echo "Usage: bash scripts/extract-research-features.sh EXISTING_EXTRACTION_ROOT NEW_OUTPUT_FOLDER" >&2
    exit 2
fi
exec .local-data/ml-env/bin/python -m pilot_features research-features "$1" --out "$2"
