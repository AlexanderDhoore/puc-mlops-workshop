"""One row per local hour, one column per mapped taxi zone."""
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GEOMETRY = HERE.parent / "01-explore-trips/images/taxi-zones.geojson"
STATE = HERE / "state"
PANEL = STATE / "panel.npz"
CHECKPOINT = STATE / "denoiser.pt"


def prepare():
    zones = sorted({int(f["id"]) for f in json.loads(GEOMETRY.read_text())["features"]})
    paths = [HERE.parent / "data/raw" / f"fhvhv_tripdata_2024-{m:02}.parquet" for m in range(1, 13)]
    if not all(p.is_file() for p in paths):
        raise SystemExit("Expected all twelve 2024 trip files in ../data/raw/")
    with duckdb.connect(config={"threads": 3}) as db:
        counts = db.execute("""
            SELECT date_trunc('hour', pickup_datetime) AS h, PULocationID AS zone, count(*) AS n
            FROM read_parquet(?) WHERE pickup_datetime >= '2024-01-01' AND pickup_datetime < '2025-01-01'
            GROUP BY 1, 2
        """, [[str(p) for p in paths]]).df()
    times = pd.date_range("2024-01-01", "2024-12-31 23:00", freq="h")
    frame = counts.pivot(index="h", columns="zone", values="n").reindex(index=times, columns=zones).fillna(0)
    STATE.mkdir(exist_ok=True)
    np.savez_compressed(PANEL, hours=times.to_numpy(), zones=zones, counts=frame.to_numpy(dtype="int32"))
    print(f"Prepared {len(times):,} hourly maps of {len(zones)} zones in {PANEL.name}.")


class City:
    def __init__(self):
        if not PANEL.exists():
            raise SystemExit("Run python city.py first.")
        with np.load(PANEL) as data:
            self.zones = data["zones"]
            all_hours = pd.DatetimeIndex(data["hours"])
            frame = pd.DataFrame(data["counts"], index=all_hours, dtype="float32")
        # Naive New York timestamps skip one spring hour and repeat one autumn hour.
        frame.loc[["2024-03-10 02:00", "2024-11-03 01:00"]] = np.nan
        eligible = (all_hours >= all_hours[8 * 168]) & frame.iloc[:, 0].notna()
        self.hours = all_hours[eligible]
        self.counts = frame.loc[eligible].to_numpy()
        history = [frame.shift(168 * k).loc[eligible].to_numpy() for k in range(1, 9)]
        self.baseline = np.nanmedian(np.stack(history), axis=0)
        angles = [self.hours.hour.to_numpy() * 2*np.pi/24, self.hours.dayofweek.to_numpy() * 2*np.pi/7]
        self.clock = np.column_stack([fn(a) for a in angles for fn in (np.sin, np.cos)]).astype("float32")
        self.train = np.flatnonzero(self.hours < "2024-10-01")
        self.validation = np.flatnonzero((self.hours >= "2024-10-01") & (self.hours < "2024-11-01"))
        self.test = np.flatnonzero(self.hours >= "2024-11-01")


if __name__ == "__main__":
    prepare()
