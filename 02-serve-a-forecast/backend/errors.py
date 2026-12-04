"""A starting point for investigating errors by zone or time."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.data import split
from backend.inference import predict
from model import STATE

_, rows = split()
rows = rows.copy()
active = json.loads((STATE / "active.json").read_text())
rows["forecast"] = predict(active["version"], active["runtime"], rows)
rows["error"] = rows.forecast - rows.pickups
rows["absolute_error"] = rows.error.abs()
summary = rows.groupby("zone").agg(mae=("absolute_error", "mean"), bias=("error", "mean"),
                                    hours=("hour", "size"))
print(summary.sort_values("mae", ascending=False).round(2))
ax = summary.mae.plot.bar(ylabel="MAE (pickups per zone-hour)", title="Held-out forecast errors")
plt.tight_layout()
plt.savefig(STATE / "errors.png")
