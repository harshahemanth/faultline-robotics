#!/usr/bin/env bash
# Run from a clean checkout in a dedicated Python environment. Nothing is published.
set -euo pipefail
if [[ -e dist || -L dist ]]; then
  echo "Use a clean checkout or move the existing dist directory before building." >&2
  exit 1
fi
python -m pip install 'build>=1.3,<2' 'twine>=6.2,<8'
python -m build
python -m twine check --strict dist/*
python scripts/check_distribution.py
