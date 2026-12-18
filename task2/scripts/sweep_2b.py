import csv
import os
import subprocess
from pathlib import Path

BASE_ENV = os.environ.copy()
BASE_ENV["OMP_DYNAMIC"] = "FALSE"
BASE_ENV["OMP_PROC_BIND"] = "close"
BASE_ENV["OMP_PLACES"] = "cores"

H = len(os.sched_getaffinity(0))
G = 1024
K = 100

CONFIGS = [
    ("static", "static", "NA"),
    ("static,1", "static", "1"),
    ("dynamic,1", "dynamic", "1"),
    ("dynamic,16", "dynamic", "16"),
    ("guided,1", "guided", "1"),
]

OUT = Path("results/task2b/raw.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "version", "rows", "cols", "K_requested", "K_actual",
    "N_requested", "N_actual", "schedule", "chunk", "tile",
    "repeat", "run", "time_s", "MLUPS", "max_error", "checksum",
    "ok", "mode", "status"
]


def execute(omp_schedule, schedule, chunk, run):
    data = {field: "NA" for field in FIELDS}
    data.update({
        "version": "rowsched",
        "rows": G,
        "cols": G,
        "K_requested": K,
        "N_requested": H,
        "schedule": schedule,
        "chunk": chunk,
        "tile": "NA",
        "repeat": 1,
        "run": run,
        "mode": "fixed",
        "ok": 0,
        "status": "failed",
    })

    env = BASE_ENV.copy()
    env["OMP_SCHEDULE"] = omp_schedule

    try:
        result = subprocess.run(
            ["./heat", "rowsched", str(G), str(G), str(K), str(H)],
            capture_output=True, text=True, timeout=60, env=env
        )
    except subprocess.TimeoutExpired:
        data["status"] = "timeout"
        return data

    for line in result.stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key in FIELDS and key not in {"schedule", "chunk", "run"}:
            data[key] = value

    try:
        valid = (
            result.returncode == 0
            and data["ok"] == "1"
            and float(data["max_error"]) <= 1e-10
            and int(data["N_actual"]) == H
            and int(data["K_actual"]) == K
            and float(data["time_s"]) > 0.0
        )
    except (ValueError, TypeError):
        valid = False

    if not valid:
        data["ok"] = 0
        data["status"] = "failed"
        name = f"{schedule}_chunk{chunk}_run{run}.log".replace("NA", "none")
        (OUT.parent / name).write_text(result.stdout + "\n" + result.stderr)

    return data


print(f"H = {H}")
print("Task 2b configurations = 5")

with OUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()

    for omp_schedule, schedule, chunk in CONFIGS:
        row = execute(omp_schedule, schedule, chunk, 0)
        writer.writerow(row)
        f.flush()
        print(f"warm-up {omp_schedule:10s}: {row['status']}")
        if row["status"] != "ok":
            raise SystemExit("Warm-up failed; sweep stopped.")

    for run in range(1, 4):
        order = CONFIGS if run % 2 else list(reversed(CONFIGS))
        for omp_schedule, schedule, chunk in order:
            row = execute(omp_schedule, schedule, chunk, run)
            writer.writerow(row)
            f.flush()
            print(
                f"{omp_schedule:10s} run={run} "
                f"time={row['time_s']} status={row['status']}"
            )

print(f"Saved: {OUT}")
