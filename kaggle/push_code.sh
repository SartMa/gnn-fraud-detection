#!/usr/bin/env bash
# Upload the current gnnfraud/ code as a new version of the private Kaggle dataset
# sartma/gnnfraud-code, so the next notebook run uses it.
set -euo pipefail
cd "$(dirname "$0")/.."
cp gnnfraud/*.py kaggle/code_dataset/
kaggle datasets version -p kaggle/code_dataset -m "${1:-update code}"
echo "Wait until 'kaggle datasets status sartma/gnnfraud-code' says ready, then push a notebook."
