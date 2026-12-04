"""Run one hour through the export and inspect a single hidden zone."""
import argparse

import numpy as np
import pandas as pd

from workload import City, FP32, INT8, map_inputs, session


def run_hour(runtime, inputs):
    # Assignment: ask the session for the output named "expected".
    # Return its first output array (one row per hidden zone).
    raise NotImplementedError("Complete run_hour() using the hint in the README.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["fp32", "int8"], default="fp32")
    parser.add_argument("--hour", default="2024-12-31T22:00")
    parser.add_argument("--zone", type=int, default=230)
    args = parser.parse_args()
    city = City()
    hour = pd.Timestamp(args.hour)
    if hour not in city.hours[city.test] or args.zone not in city.zones:
        parser.error("Choose a held-out hour and a mapped taxi zone.")
    row = city.hours.get_loc(hour)
    zone = city.zones.tolist().index(args.zone)
    runtime = session(FP32 if args.model == "fp32" else INT8)
    inputs = map_inputs(city, row)
    predictions = run_hour(runtime, inputs)
    if not isinstance(predictions, np.ndarray) or predictions.shape != inputs["hidden"].shape:
        raise SystemExit("Expected one 263 × 263 array. Check which value run_hour() returns.")
    expected = predictions[zone, zone]
    actual = city.counts[row, zone]
    print(f"{hour} · zone {args.zone} · {args.model.upper()}")
    print(f"{actual:.0f} recorded − {expected:.2f} expected = {actual - expected:+.2f} pickups")
