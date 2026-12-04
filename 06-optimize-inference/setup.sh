#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
lab=../05-reconstruct-a-city-map
if ! test -f "$lab/state/denoiser.pt" || ! test -f "$lab/state/panel.npz" || ! test -x "$lab/.venv/bin/python"; then
    echo "Complete assignment 5 in this checkout first (setup.sh, city.py and train.py)." >&2
    exit 1
fi
uv="${UV:-$HOME/.local/bin/uv}"
if ! test -x "$uv"; then uv=uv; fi
"$uv" pip install --python "$lab/.venv/bin/python" onnx==1.17.0 onnxruntime==1.22.1
