#!/usr/bin/env python3

import csv
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEAT = ROOT / "heat"
OUTDIR = ROOT / "results" / "optional_residual_cost"
RAW_CSV = OUTDIR / "raw.csv"
SUMMARY_CSV = OUTDIR / "summary.csv"

G = 256
K = 2000
MEASURED_RUNS = 3

def available_threads():
    return len(os.sched_getaffinity(0))

def parse_output(text):
    result = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key.strip()] = value.strip()
    return result

def run_heat(version, n, measured_run):
    cmd = [
        str(HEAT),
        version,
        str(G),
        str(G),
        str(K),
        str(n),
    ]

    completed = subprocess.run(
        cmd,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    if completed.returncode != 0:
        print("ERROR: command failed:", " ".join(cmd), file=sys.stderr)
        if completed.stdout:
            print(completed.stdout, file=sys.stderr)
        if completed.stderr:
            print(completed.stderr, file=sys.stderr)
        sys.exit(1)

    data = parse_output(completed.stdout)

    required = [
        "version",
        "rows",
        "cols",
        "K_requested",
        "K_actual",
        "N_requested",
        "N_actual",
        "time_s",
        "max_error",
        "checksum",
        "ok",
        "status",
        "mode",
    ]

    missing = [key for key in required if key not in data]
    if missing:
        print(
            f"ERROR: {version} N={n} output is missing fields: {missing}",
            file=sys.stderr,
        )
        print(completed.stdout, file=sys.stderr)
        sys.exit(1)

    if data["ok"] != "1" or data["status"] != "ok":
        print(
            f"ERROR: validation failed for {version} N={n}",
            file=sys.stderr,
        )
        print(completed.stdout, file=sys.stderr)
        sys.exit(1)

    if int(data["K_actual"]) != K:
        print(
            f"ERROR: {version} N={n} executed K_actual={data['K_actual']}, "
            f"expected {K}",
            file=sys.stderr,
        )
        sys.exit(1)

    if int(data["N_actual"]) != n:
        print(
            f"ERROR: {version} requested N={n}, got N_actual={data['N_actual']}",
            file=sys.stderr,
        )
        sys.exit(1)

    if data["mode"] != "fixed-work":
        print(
            f"ERROR: expected mode=fixed-work, got {data['mode']}",
            file=sys.stderr,
        )
        sys.exit(1)

    return {
        "version": version,
        "G": G,
        "K": K,
        "N_requested": n,
        "N_actual": int(data["N_actual"]),
        "run": measured_run,
        "time_s": float(data["time_s"]),
        "MLUPS": float(data.get("MLUPS", "0")),
        "max_error": float(data["max_error"]),
        "checksum": float(data["checksum"]),
        "final_residual": data.get("final_residual", "NA"),
        "ok": int(data["ok"]),
        "status": data["status"],
    }

def main():
    if not HEAT.exists():
        print(
            f"ERROR: {HEAT} does not exist. Run 'make' first.",
            file=sys.stderr,
        )
        return 1

    h = available_threads()

    requested = [1, 2, h]

    # De-duplicate while preserving order.
    thread_counts = []
    for n in requested:
        if n not in thread_counts:
            thread_counts.append(n)

    versions = ["fixed-stencil", "fixed-residual"]

    OUTDIR.mkdir(parents=True, exist_ok=True)

    print(f"Optional residual-cost experiment")
    print(f"G={G}, K={K}")
    print(f"H={h}")
    print(f"thread counts={thread_counts}")
    print(f"versions={versions}")
    print(f"1 warm-up + {MEASURED_RUNS} measured runs per configuration")
    print()

    raw_rows = []

    for n in thread_counts:
        print(f"=== N={n} ===")

        # Warm up both versions first.
        for version in versions:
            print(f"Warm-up: {version}, N={n}")
            run_heat(version, n, measured_run=0)

        # Measured runs are interleaved by run number to reduce
        # long-term drift bias between the two versions.
        for run in range(1, MEASURED_RUNS + 1):
            for version in versions:
                row = run_heat(version, n, measured_run=run)
                raw_rows.append(row)

                print(
                    f"{version:14s} "
                    f"N={n:2d} "
                    f"run={run} "
                    f"time={row['time_s']:.9f}s "
                    f"max_error={row['max_error']:.3e}"
                )

        print()

    raw_fields = [
        "version",
        "G",
        "K",
        "N_requested",
        "N_actual",
        "run",
        "time_s",
        "MLUPS",
        "max_error",
        "checksum",
        "final_residual",
        "ok",
        "status",
    ]

    with RAW_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=raw_fields)
        writer.writeheader()
        writer.writerows(raw_rows)

    summary_rows = []

    for n in thread_counts:
        stencil_times = [
            row["time_s"]
            for row in raw_rows
            if row["version"] == "fixed-stencil"
            and row["N_actual"] == n
        ]

        residual_times = [
            row["time_s"]
            for row in raw_rows
            if row["version"] == "fixed-residual"
            and row["N_actual"] == n
        ]

        if len(stencil_times) != MEASURED_RUNS:
            raise RuntimeError(
                f"Expected {MEASURED_RUNS} stencil runs for N={n}"
            )

        if len(residual_times) != MEASURED_RUNS:
            raise RuntimeError(
                f"Expected {MEASURED_RUNS} residual runs for N={n}"
            )

        stencil_median = statistics.median(stencil_times)
        residual_median = statistics.median(residual_times)

        slowdown = residual_median / stencil_median
        overhead_percent = (
            (residual_median - stencil_median)
            / stencil_median
            * 100.0
        )

        summary_rows.append({
            "G": G,
            "K": K,
            "N_actual": n,
            "stencil_min_s": min(stencil_times),
            "stencil_median_s": stencil_median,
            "stencil_max_s": max(stencil_times),
            "residual_min_s": min(residual_times),
            "residual_median_s": residual_median,
            "residual_max_s": max(residual_times),
            "slowdown": slowdown,
            "overhead_percent": overhead_percent,
        })

    summary_fields = [
        "G",
        "K",
        "N_actual",
        "stencil_min_s",
        "stencil_median_s",
        "stencil_max_s",
        "residual_min_s",
        "residual_median_s",
        "residual_max_s",
        "slowdown",
        "overhead_percent",
    ]

    with SUMMARY_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Wrote {RAW_CSV}")
    print(f"Wrote {SUMMARY_CSV}")
    print()
    print("Summary:")
    print(
        "N   stencil_median(s)  residual_median(s)  slowdown  overhead(%)"
    )

    for row in summary_rows:
        print(
            f"{row['N_actual']:2d}  "
            f"{row['stencil_median_s']:.9f}         "
            f"{row['residual_median_s']:.9f}          "
            f"{row['slowdown']:.4f}    "
            f"{row['overhead_percent']:+.2f}"
        )

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
