#!/usr/bin/env bash
# Creates a virtual environment (Python >= 3.10 preferred), installs packages and registers the "stat467" kernel.
# Usage (macOS / Linux):  bash setup_kernel.sh
set -e
cd "$(dirname "$0")"

if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -r requirements.txt
else
    PY=""
    for cand in python3.13 python3.12 python3.11 python3.10 python3; do
        if command -v "$cand" >/dev/null 2>&1; then
            PY="$cand"
            break
        fi
    done
    "$PY" -m venv .venv
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
fi

.venv/bin/python -m ipykernel install --user --name stat467 --display-name "Python 3 (stat467)"
echo "Done ($(.venv/bin/python --version)). Open any notebook and pick the kernel 'Python 3 (stat467)'."


