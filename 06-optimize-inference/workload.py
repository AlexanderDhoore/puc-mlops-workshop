"""The four model inputs for one hour on the assignment 5 map."""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
LAB5 = HERE.parent / "05-reconstruct-a-city-map"
sys.path.insert(0, str(LAB5))
from city import City, CHECKPOINT
from model import load_checkpoint

STATE = HERE / "state"
FP32 = STATE / "city-fp32.onnx"
INT8 = STATE / "city-int8.onnx"
NAMES = ("visible", "hidden", "baseline", "clock")


def map_inputs(city, hour):
    n = len(city.zones)
    hidden = np.eye(n, dtype=bool)
    # Row j has the observed count for zone j covered up.
    visible = np.where(hidden, np.float32(0), city.counts[hour])
    history = np.tile(city.baseline[hour], (n, 1))
    clock = np.tile(city.clock[hour], (n, 1))
    return dict(zip(NAMES, (visible, hidden, history, clock)))


def session(path):
    if not path.is_file():
        raise SystemExit(f"Missing {path.name}. Follow the export and quantization steps first.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
