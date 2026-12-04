"""Serve the existing map with a selected ONNX Runtime model."""
import os

from fastapi import FastAPI, HTTPException

from workload import FP32, INT8, map_inputs, session
from app import app as map_app, city, test_hours

variant = os.environ.get("MAP_MODEL", "fp32")
if variant not in ("fp32", "int8"):
    raise SystemExit("Set MAP_MODEL to fp32 or int8.")
runtime = session({"fp32": FP32, "int8": INT8}[variant])
app = FastAPI(title=f"NYC pickup anomalies · ONNX {variant.upper()}")


@app.get("/anomalies")
def anomalies(hour: str):
    if hour not in test_hours:
        raise HTTPException(422, "Choose an hour in the held-out period.")
    i = test_hours[hour]
    estimates = runtime.run(["expected"], map_inputs(city, i))[0].diagonal()
    return dict(runtime=variant, zones=city.zones.tolist(), expected=estimates.tolist(),
                actual=city.counts[i].tolist(), baseline=city.baseline[i].tolist())


# Reuse assignment 5's map and its read-only zone and hour endpoints.
app.mount("/", map_app)
