import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SOURCE = Path("results/task2c/raw.csv")
SUMMARY = Path("results/task2c/summary.csv")
OUT = Path("plots/task2c")
OUT.mkdir(parents=True, exist_ok=True)

CONFIG_ORDER = [
    ("row", "NA", "untiled"),
    ("tile", "16", "16x16"),
    ("tile", "32", "32x32"),
    ("tile", "64", "64x64"),
]
GRIDS = (1024, 2048)

groups = defaultdict(list)
seen = defaultdict(int)

with SOURCE.open() as f:
    for row in csv.DictReader(f):
        if row["run"] == "0":
            continue
        key = (int(row["rows"]), row["version"], row["tile"])
        seen[key] += 1
        if (
            row["status"] == "ok"
            and row["ok"] == "1"
            and float(row["max_error"]) <= 1e-10
            and row["K_actual"] == "100"
            and row["rows"] == row["cols"]
        ):
            groups[key].append(float(row["time_s"]))

summary = []
for g in GRIDS:
    updates = (g - 2) * (g - 2) * 100
    for version, tile, label in CONFIG_ORDER:
        key = (g, version, tile)
        times = groups[key]
        if seen[key] != 3 or len(times) != 3:
            raise SystemExit(f"Need 3 valid measured runs for G={g}, {label}")

        rates = [updates / (1e6 * t) for t in times]
        summary.append({
            "G": g,
            "version": version,
            "tile": tile,
            "label": label,
            "time_median": statistics.median(times),
            "time_min": min(times),
            "time_max": max(times),
            "MLUPS_median": statistics.median(rates),
            "MLUPS_min": min(rates),
            "MLUPS_max": max(rates),
        })

with SUMMARY.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

labels = [x[2] for x in CONFIG_ORDER]
x = list(range(len(labels)))
width = 0.36

for metric, ylabel, filename in (
    ("time", "Execution time (s)", "execution_time.png"),
    ("MLUPS", "Performance (MLUPS)", "mlups.png"),
):
    fig, ax = plt.subplots(figsize=(8, 4.8))

    for idx, g in enumerate(GRIDS):
        rows = [next(r for r in summary if r["G"] == g and r["label"] == label) for label in labels]
        med = [r[f"{metric}_median"] for r in rows]
        low = [r[f"{metric}_median"] - r[f"{metric}_min"] for r in rows]
        high = [r[f"{metric}_max"] - r[f"{metric}_median"] for r in rows]
        offset = (idx - 0.5) * width
        ax.bar(
            [v + offset for v in x], med, width,
            yerr=[low, high], capsize=4, label=f"G={g}"
        )

    ax.set_xticks(x, labels)
    ax.set_xlabel("Version / tile size")
    ax.set_ylabel(ylabel)
    ax.set_title("Task 2c: K=100, N=H, static block scheduling")
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=200)
    plt.close(fig)

for g in GRIDS:
    tiled = [r for r in summary if r["G"] == g and r["version"] == "tile"]
    best = min(tiled, key=lambda r: r["time_median"])
    untiled = next(r for r in summary if r["G"] == g and r["version"] == "row")
    ratio = untiled["time_median"] / best["time_median"]
    print(
        f"G={g}: best tile={best['label']}, "
        f"tile median={best['time_median']:.9f}s, "
        f"untiled/tile={ratio:.4f}"
    )

print(f"Saved: {SUMMARY}")
print(f"Saved plots in: {OUT}")
