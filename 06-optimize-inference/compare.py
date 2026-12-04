"""Evaluate the complete held-out maps, then time only warmed-up inference."""
import argparse
import csv
from time import perf_counter_ns

import numpy as np
import torch

from workload import CHECKPOINT, FP32, INT8, NAMES, STATE, City, load_checkpoint, map_inputs, session


@torch.inference_mode()
def compare(include_int8):
    torch.set_num_threads(1)
    city = City()
    model, _ = load_checkpoint(city.zones)
    paths = {"PyTorch": CHECKPOINT, "ONNX FP32": FP32}
    if include_int8:
        paths["ONNX INT8"] = INT8

    def pytorch(batch):
        return model(*(torch.from_numpy(batch[key]) for key in NAMES)).numpy()

    runners = {"PyTorch": pytorch}
    for name, path in list(paths.items())[1:]:
        runtime = session(path)
        runners[name] = lambda batch, rt=runtime: rt.run(["expected"], batch)[0]

    errors = dict.fromkeys(runners, 0.0)
    drift = dict.fromkeys(runners, 0.0)
    largest_int8_change = None
    for hour in city.test:
        batch = map_inputs(city, hour)
        reference = pytorch(batch).diagonal()
        for name, run in runners.items():
            prediction = reference if name == "PyTorch" else run(batch).diagonal()
            if name == "ONNX FP32":
                np.testing.assert_allclose(prediction, reference, rtol=1e-4, atol=1e-3)
            errors[name] += np.abs(prediction - city.counts[hour]).sum(dtype=np.float64)
            difference = np.abs(prediction - reference)
            zone = int(difference.argmax())
            if difference[zone] > drift[name]:
                drift[name] = float(difference[zone])
                if name == "ONNX INT8":
                    largest_int8_change = (city.hours[hour], city.zones[zone], reference[zone], prediction[zone])

    sample = map_inputs(city, city.test[len(city.test)//2])
    measurements = []
    for size in [1, len(city.zones)]:
        batch = {key: value[:size] for key, value in sample.items()}
        for run in runners.values():
            for _ in range(10):
                run(batch)
        latency = {name: [] for name in runners}
        for _ in range(100):
            for name, run in runners.items():
                start = perf_counter_ns()
                run(batch)
                latency[name].append((perf_counter_ns() - start) / 1e6)
        for name in runners:
            measurements.append(dict(runtime=name, batch=size, KiB=paths[name].stat().st_size/1024,
                                     median_ms=np.median(latency[name]), p95_ms=np.percentile(latency[name], 95),
                                     MAE=errors[name]/(len(city.test)*len(city.zones)), max_drift=drift[name]))
    print(f"{len(city.test)} test hours × {len(city.zones)} zones · CPU, one thread · latency in ms")
    print("Runtime       Batch      KiB    Median      P95      MAE   Max drift")
    for row in measurements:
        print("{runtime:12} {batch:6d} {KiB:8.1f} {median_ms:9.3f} {p95_ms:8.3f} {MAE:8.3f} {max_drift:11.4f}".format(**row))
    if largest_int8_change:
        hour, zone, original, quantized = largest_int8_change
        print(f"Largest INT8 shift: {hour}, zone {zone}, PyTorch {original:.2f} -> INT8 {quantized:.2f} pickups")
    with (STATE / "benchmark.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=measurements[0].keys())
        writer.writeheader()
        writer.writerows(measurements)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--int8", action="store_true", help="Include the quantized export")
    compare(parser.parse_args().int8)
