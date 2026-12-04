from functools import lru_cache

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from city import CHECKPOINT, GEOMETRY, HERE, City
from model import load_checkpoint

app = FastAPI(title="NYC pickup anomalies")
city = City()
test_hours = {city.hours[i].isoformat(timespec="minutes"): int(i) for i in city.test}
torch.set_num_threads(2)


@lru_cache(maxsize=1)
def checkpoint(timestamp):
    net, saved = load_checkpoint(city.zones)
    return net, saved["metrics"]


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/map.js")
def script():
    return FileResponse(HERE / "map.js", media_type="text/javascript")


@app.get("/zones")
def zones():
    return FileResponse(GEOMETRY, media_type="application/json")


@app.get("/hours")
def hours():
    return list(test_hours)


@app.get("/anomalies")
def anomalies(hour: str):
    if hour not in test_hours:
        raise HTTPException(422, "Choose a whole hour in the held-out period.")
    if not CHECKPOINT.exists():
        raise HTTPException(409, "Train your model with python train.py first.")
    net, metrics = checkpoint(CHECKPOINT.stat().st_mtime_ns)
    i = test_hours[hour]
    actual, past, clock = [torch.from_numpy(a[i:i+1]) for a in (city.counts, city.baseline, city.clock)]
    # One row per zone. In row j only zone j is hidden.
    n = actual.shape[1]
    hidden = torch.eye(n, dtype=torch.bool)
    with torch.inference_mode():
        estimates = net(actual.expand(n, -1).masked_fill(hidden, 0), hidden,
                        past.expand(n, -1), clock.expand(n, -1))
        expected = estimates.diagonal()
    return {"zones": city.zones.tolist(), "actual": actual[0].tolist(), "baseline": past[0].tolist(),
            "expected": expected.tolist(), "metrics": metrics}
