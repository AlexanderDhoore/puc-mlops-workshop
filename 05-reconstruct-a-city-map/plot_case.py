"""Plot the same held-out observations against history and a masked reconstruction."""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from city import GEOMETRY, STATE, City
from model import load_checkpoint, reconstruct_zone


def plot_day(ax, city, net, names, zone_id, date, focus):
    zone = list(city.zones).index(zone_id)
    rows = city.test[city.hours[city.test].normalize() == pd.Timestamp(date)]
    if not len(rows):
        raise SystemExit("Choose a date in November or December 2024.")
    actual, history, clock = [torch.from_numpy(a[rows]) for a in (city.counts, city.baseline, city.clock)]
    estimate = reconstruct_zone(net, actual, history, clock, zone).numpy()

    times = city.hours[rows]
    observed = actual[:, zone].numpy()
    median = history[:, zone].numpy()
    ax.plot(times, median, "--", color="#80643b", label="Historical median")
    ax.plot(times, estimate, color="#d55a29", linewidth=2, label="Autoencoder")
    ax.plot(times, observed, "o-", color="#164a63", markersize=3, label="Recorded")
    ax.set(title=f"{names[zone_id]} · {date}", ylabel="Pickups / hour", ylim=(0,None))
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0,4,8,12,16,20,23]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Hh"))
    ax.set_xlim(times[0], times[-1])
    ax.grid(axis="y", alpha=.18)
    if focus is not None:
        i = list(times.hour).index(focus)
        ax.axvline(times[i], color="#59686e", linewidth=1, alpha=.5)
        print(f"{names[zone_id]} at {focus}:00: recorded {observed[i]:.0f}, history {median[i]:.1f}, model {estimate[i]:.1f}")
    for label, prediction in [("history",median), ("model",estimate)]:
        print(f"  {date} · {label} daily MAE {np.abs(observed - prediction).mean():.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zone", type=int)
    parser.add_argument("--date")
    args = parser.parse_args()
    if (args.zone is None) != (args.date is None):
        parser.error("Provide --zone and --date together.")
    city = City()
    names = {int(f["id"]): f["properties"]["name"] for f in json.loads(GEOMETRY.read_text())["features"]}
    if args.zone is not None and args.zone not in names:
        parser.error("Unknown taxi zone ID.")
    cases = [(231, "2024-12-25", 21), (61, "2024-12-31", 22), (230, "2024-12-31", 22)]
    output = "holiday-reconstructions.png"
    if args.zone is not None:
        cases = [(args.zone, args.date, None)]
        output = f"pickup-investigation-zone-{args.zone}.png"

    net, saved = load_checkpoint(city.zones)
    fig, axes = plt.subplots(len(cases), 1, figsize=(9, 3 * len(cases)), squeeze=False, constrained_layout=True)
    for ax, case in zip(axes[:, 0], cases):
        plot_day(ax, city, net, names, *case)
    axes[0, 0].legend(loc="upper left", ncol=3, fontsize=9)
    axes[-1, 0].set_xlabel("New York local hour")
    fig.savefig(STATE / output, dpi=145)
    plt.close(fig)
    print(f"Open state/{output} in VS Code.")

    curve = pd.read_csv(STATE / f"validation-width-{saved['width']}.csv")
    fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
    ax.plot(curve.epoch, curve.validation_mae)
    best = curve.loc[curve.validation_mae.idxmin()]
    ax.scatter(best.epoch, best.validation_mae, color="#d55a29")
    ax.set(title="Checkpoint selection", xlabel="Epoch", ylabel="October MAE (pickups)")
    fig.savefig(STATE / "training-curve.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
