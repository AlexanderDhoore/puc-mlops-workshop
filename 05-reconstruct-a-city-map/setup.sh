#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
uv="${UV:-$HOME/.local/bin/uv}"
if ! test -x "$uv"; then uv=uv; fi
backend=cpu
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then backend=cu128; fi
"$uv" venv --allow-existing --python 3.12 .venv
"$uv" pip install --python .venv/bin/python --index "https://download.pytorch.org/whl/$backend" --default-index https://pypi.org/simple "torch==2.7.1+$backend" numpy==2.2.6 pandas==2.2.3 duckdb==1.3.2 fastapi==0.115.12 uvicorn==0.34.3 matplotlib==3.10.8
