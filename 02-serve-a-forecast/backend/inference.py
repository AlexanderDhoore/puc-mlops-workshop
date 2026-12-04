import json
from functools import lru_cache

import numpy as np
import onnxruntime as ort
import torch

from backend.data import FEATURES
from model import STATE, load_torch


@lru_cache(maxsize=3)
def bundle(version, runtime):
    folder = STATE / "models" / version
    spec = json.loads((folder / "features.json").read_text())
    if spec["features"] != FEATURES:
        raise ValueError("Unexpected feature contract")
    if runtime == "pytorch":
        engine = load_torch(folder)
    elif runtime == "onnx":
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        engine = ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])
    else:
        raise ValueError("Unknown runtime")
    return spec, engine


def tensor_for(rows, spec):
    return ((rows[spec["features"]].to_numpy(dtype="float32") - np.asarray(spec["mean"], dtype="float32"))
            / np.asarray(spec["scale"], dtype="float32"))


def predict(version, runtime, rows):
    spec, engine = bundle(version, runtime)
    batch = tensor_for(rows, spec)
    if runtime == "pytorch":
        with torch.inference_mode():
            result = engine(torch.from_numpy(batch)).numpy()
    else:
        result = engine.run(None, {"features": batch})[0]
    return result.flatten() * spec["y_scale"]
