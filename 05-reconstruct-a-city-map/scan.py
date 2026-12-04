"""Rank individual zone-hours across the entire held-out period."""
import json
import numpy as np
import pandas as pd
import torch

from city import City, GEOMETRY, STATE
from model import load_checkpoint, reconstruct_zone


@torch.inference_mode()
def scan():
    city = City()
    net, _ = load_checkpoint(city.zones)
    torch.set_num_threads(2)
    rows = city.test
    actual, past, clock = [torch.from_numpy(a[rows]) for a in (city.counts, city.baseline, city.clock)]
    expected = torch.empty_like(actual)
    # Each pass hides the same zone across all test hours.
    for zone in range(len(city.zones)):
        expected[:, zone] = reconstruct_zone(net, actual, past, clock, zone)

    gap = (actual - expected).numpy()
    order = np.argsort(-np.abs(gap).ravel(), kind="stable")[:5]
    hour, zone = np.unravel_index(order, gap.shape)
    names = {int(f["id"]): f["properties"]["name"] for f in json.loads(GEOMETRY.read_text())["features"]}
    result = pd.DataFrame({"hour": city.hours[rows[hour]], "zone": city.zones[zone],
                           "name": [names[i] for i in city.zones[zone]],
                           "recorded": actual.numpy()[hour, zone].astype(int),
                           "expected": expected.numpy()[hour, zone], "gap": gap[hour, zone]})
    print(f"Ranked {gap.size:,} zone-hours by absolute pickup gap.")
    print(result.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    result.to_csv(STATE / "top-five.csv", index=False)


if __name__ == "__main__":
    scan()
