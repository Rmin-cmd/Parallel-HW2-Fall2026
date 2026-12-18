import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SOURCE = Path("results/task2b/raw.csv")
SUMMARY = Path("results/task2b/summary.csv")
OUT = Path("plots/task2b")
OUT.mkdir(parents=True, exist_ok=True)

ORDER = [
    ("static", "NA", "static"),
    ("static", "1", "static,1"),
    ("dynamic", "1", "dynamic,1"),
    ("dynamic", "16", "dynamic,16"),
    ("guided", "1", "guided,1"),
]

groups = defaultdict(list)
seen = defaultdict(int)

with SOURCE.open() as f:
    for row in csv.DictReader(f):
        if row["run"] == "0":
            continue
        key = (row["schedule"], row["chunk"])
        seen[key] += 1
        if (
            row["status"] == "ok"
            and row["ok"] == "1"
            and float(row["max_error"]) <= 1e-10
            and row["K_actual"] == "100"
            and row["rows"] == "1024"
            and row["cols"] == "1024"
        ):
            groups[key].append(float(row["time_s"]))

summary = []
updates = 1022 * 1022 * 100

for schedule, chunk, label in ORDER:
    key = (schedule, chunk)
    times = groups[key]
    if seen[key] != 3 or len(times) != 3:
        raise SystemExit(f"Need 3 valid measured runs for {label}")

    rates = [updates / (1e6 * t) for t in times]
    summary.append({
        "schedule": schedule,
        "chunk": chunk,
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

for metric, ylabel, filename in (
    ("time", "Execution time (s)", "execution_time.png"),
    ("MLUPS", "Performance (MLUPS)", "mlups.png"),
):
    labels = [r["label"] for r in summary]
    med = [r[f"{metric}_median"] for r in summary]
    low = [r[f"{metric}_median"] - r[f"{metric}_min"] for r in summary]
    high = [r[f"{metric}_max"] - r[f"{metric}_median"] for r in summary]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(labels, med, yerr=[low, high], capsize=4)
    ax.set_xlabel("OpenMP schedule")
    ax.set_ylabel(ylabel)
    ax.set_title("Task 2b: G=1024, K=100, N=H")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=200)
    plt.close(fig)

best = min(summary, key=lambda r: r["time_median"])
print(f"Best median schedule: {best['label']} ({best['time_median']:.9f} s)")
print(f"Saved: {SUMMARY}")
print(f"Saved plots in: {OUT}")
