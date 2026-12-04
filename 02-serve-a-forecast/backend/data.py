from functools import lru_cache

import numpy as np
import pandas as pd

# Fixed before inspecting held-out performance. Zone 132 is JFK.
ZONES = [61, 76, 79, 132, 138, 161, 162, 170, 230, 249]
FEATURES = ["zone", "hour_sin", "hour_cos", "weekday", "previous_hour", "previous_week"]


@lru_cache(maxsize=1)
def frame():
    counts = pd.read_parquet("/data/hours.parquet")
    hours = pd.date_range("2024-01-01", "2024-12-31 23:00", freq="h")
    grid = pd.MultiIndex.from_product([ZONES, hours], names=["zone", "hour"])
    # Treat a missing group in a complete month as zero reported trips.
    table = counts.set_index(["zone", "hour"]).reindex(grid, fill_value=0).reset_index()
    groups = table.groupby("zone")["pickups"]
    table["previous_hour"] = groups.shift(1)
    table["previous_week"] = groups.shift(168)
    table["hour_sin"] = np.sin(2 * np.pi * table.hour.dt.hour / 24)
    table["hour_cos"] = np.cos(2 * np.pi * table.hour.dt.hour / 24)
    table["weekday"] = table.hour.dt.dayofweek
    return table.dropna().reset_index(drop=True)


def split():
    rows = frame()
    return rows[rows.hour < "2024-11-01"], rows[rows.hour >= "2024-11-01"]
