
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

SOURCE = Path("results/task2a/raw.csv")
OUT = Path("plots/task2a")
SUMMARY = Path("results/task2a/summary.csv")

OUT.mkdir(parents=True, exist_ok=True)

groups = defaultdict(list)
counts = defaultdict(int)

with SOURCE.open() as f:
    for row in csv.DictReader(f):

        if row["run"] == "0":
            continue

        key = (row["version"], int(row["N_requested"]))
        counts[key] += 1

        if row["status"] != "ok" or row["ok"] != "1":
            continue

        if float(row["max_error"]) > 1e-10:
            continue

        if row["N_actual"] != row["N_requested"]:
            continue

        if row["K_actual"] != row["K_requested"]:
            continue

        if (row["rows"], row["cols"], row["K_actual"]) != (
            "1024", "1024", "100"
        ):
            continue

        groups[key].append(float(row["time_s"]))

threads = sorted({n for _, n in counts})

if len(threads) != 2 or threads[0] != 2:
    raise SystemExit("Unexpected thread-count configurations.")

expected = {
    (version, n)
    for version in ("row", "column")
    for n in threads
}

if set(counts) != expected:
    raise SystemExit("Missing or unexpected configurations.")

UPDATES = 1022 * 1022 * 100

summary = []

for version, n in sorted(expected):

    times = groups[(version, n)]

    if len(times) != 3 or counts[(version, n)] != 3:
        raise SystemExit(
            f"Incomplete valid runs: {version}, N={n}"
        )

    rates = [UPDATES / (1e6 * t) for t in times]

    summary.append({
        "version": version,
        "N": n,
        "time_median": statistics.median(times),
        "time_min": min(times),
        "time_max": max(times),
        "MLUPS_median": statistics.median(rates),
        "MLUPS_min": min(rates),
        "MLUPS_max": max(rates)
    })

with SUMMARY.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys())
    writer.writeheader()
    writer.writerows(summary)

x = np.arange(len(threads))
width = 0.35

for metric, ylabel, filename in [
    ("time", "Execution time (s)", "execution_time.png"),
    ("MLUPS", "Performance (MLUPS)", "mlups.png")
]:

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for idx, version in enumerate(("row", "column")):

        rows = [
            next(
                r for r in summary
                if r["version"] == version and r["N"] == n
            )
            for n in threads
        ]

        median = [r[f"{metric}_median"] for r in rows]
        lower = [
            r[f"{metric}_median"] - r[f"{metric}_min"]
            for r in rows
        ]
        upper = [
            r[f"{metric}_max"] - r[f"{metric}_median"]
            for r in rows
        ]

        ax.bar(
            x + (idx - 0.5) * width,
            median,
            width,
            yerr=[lower, upper],
            capsize=4,
            label=version.capitalize()
        )

    ax.set_xticks(x, [str(n) for n in threads])
    ax.set_xlabel("Number of threads")
    ax.set_ylabel(ylabel)
    ax.set_title("Task 2a: G=1024, K=100")
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=200)
    plt.close(fig)

print(f"Saved: {SUMMARY}")

for n in threads:
    row = next(
        r for r in summary
        if r["version"] == "row" and r["N"] == n
    )

    column = next(
        r for r in summary
        if r["version"] == "column" and r["N"] == n
    )

    ratio = column["time_median"] / row["time_median"]

    print(f"N={n}: T_column / T_row = {ratio:.4f}")

print(f"Plots saved in {OUT}")

