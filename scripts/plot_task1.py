#!/usr/bin/env python3

import csv
import statistics
from collections import defaultdict
import matplotlib.pyplot as plt

INPUT = "results/task1_timing.csv"
SUMMARY = "results/task1_summary.csv"

SPEEDUP_PLOT = "plots/task1_speedup.png"
EFFICIENCY_PLOT = "plots/task1_efficiency.png"


rows = []

with open(INPUT, newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        if row["status"] != "ok":
            continue

        if row["ok"] != "1":
            continue

        rows.append(row)


serial_times = [
    float(row["time_s"])
    for row in rows
    if row["version"] == "serial"
]

if len(serial_times) != 3:
    raise RuntimeError(
        f"Expected 3 valid serial runs, found {len(serial_times)}"
    )

serial_min = min(serial_times)
serial_median = statistics.median(serial_times)
serial_max = max(serial_times)


parallel_times = defaultdict(list)

for row in rows:
    if row["version"] != "omp-basic":
        continue

    n = int(row["N_actual"])
    parallel_times[n].append(float(row["time_s"]))


summary_rows = []

summary_rows.append({
    "version": "serial",
    "N": "NA",
    "min_s": serial_min,
    "median_s": serial_median,
    "max_s": serial_max,
    "speedup": 1.0,
    "efficiency": "NA",
})


thread_counts = []
speedups = []
efficiencies = []


for n in sorted(parallel_times):
    times = parallel_times[n]

    if len(times) != 3:
        raise RuntimeError(
            f"Expected 3 valid runs for N={n}, found {len(times)}"
        )

    minimum = min(times)
    median = statistics.median(times)
    maximum = max(times)

    speedup = serial_median / median
    efficiency = speedup / n

    thread_counts.append(n)
    speedups.append(speedup)
    efficiencies.append(efficiency)

    summary_rows.append({
        "version": "omp-basic",
        "N": n,
        "min_s": minimum,
        "median_s": median,
        "max_s": maximum,
        "speedup": speedup,
        "efficiency": efficiency,
    })


with open(SUMMARY, "w", newline="") as f:
    fieldnames = [
        "version",
        "N",
        "min_s",
        "median_s",
        "max_s",
        "speedup",
        "efficiency",
    ]

    writer = csv.DictWriter(f, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(summary_rows)


print()
print("Task 1 summary")
print("==============")

print(
    f"Serial: "
    f"min={serial_min:.9f} s, "
    f"median={serial_median:.9f} s, "
    f"max={serial_max:.9f} s"
)

for row in summary_rows[1:]:
    print(
        f"N={row['N']}: "
        f"min={row['min_s']:.9f} s, "
        f"median={row['median_s']:.9f} s, "
        f"max={row['max_s']:.9f} s, "
        f"speedup={row['speedup']:.4f}, "
        f"efficiency={row['efficiency']:.4f}"
    )


plt.figure()

plt.plot(
    thread_counts,
    speedups,
    marker="o",
    label="Basic OpenMP"
)

plt.xlabel("OpenMP threads N")
plt.ylabel("Speedup S(N)")
plt.title("Task 1b: Basic OpenMP Speedup")
plt.xticks(thread_counts)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(SPEEDUP_PLOT, dpi=200)

plt.close()


plt.figure()

plt.plot(
    thread_counts,
    efficiencies,
    marker="o",
    label="Basic OpenMP"
)

plt.xlabel("OpenMP threads N")
plt.ylabel("Efficiency E(N)")
plt.title("Task 1b: Basic OpenMP Efficiency")
plt.xticks(thread_counts)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(EFFICIENCY_PLOT, dpi=200)

plt.close()


print()
print(f"Saved {SUMMARY}")
print(f"Saved {SPEEDUP_PLOT}")
print(f"Saved {EFFICIENCY_PLOT}")
