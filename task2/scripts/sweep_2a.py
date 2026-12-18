
import csv
import os
import subprocess
from pathlib import Path

os.environ["OMP_DYNAMIC"] = "FALSE"
os.environ["OMP_PROC_BIND"] = "close"
os.environ["OMP_PLACES"] = "cores"

H = len(os.sched_getaffinity(0))

G = 1024
K = 100
THREADS = sorted({2, H})
VERSIONS = ("row", "column")

OUT = Path("results/task2a/raw.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "version", "rows", "cols",
    "K_requested", "K_actual",
    "N_requested", "N_actual",
    "schedule", "chunk", "tile",
    "repeat", "run", "time_s",
    "MLUPS", "max_error", "checksum",
    "ok", "mode", "status"
]

if H < 2:
    raise SystemExit("At least two available CPUs required.")


def execute(version, n, run):
    data = {key: "NA" for key in FIELDS}

    data.update({
        "version": version,
        "rows": G,
        "cols": G,
        "K_requested": K,
        "N_requested": n,
        "schedule": "static",
        "repeat": 1,
        "run": run,
        "mode": "fixed",
        "ok": 0,
        "status": "failed"
    })

    cmd = [
        "./heat", version, str(G),
        str(G), str(K), str(n)
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60
        )

    except subprocess.TimeoutExpired:
        data["status"] = "timeout"
        return data

    for line in result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)

            if key in FIELDS and key != "run":
                data[key] = value

    try:
        valid = (
            result.returncode == 0
            and data["ok"] == "1"
            and float(data["max_error"]) <= 1e-10
            and int(data["N_actual"]) == n
            and int(data["K_actual"]) == K
            and float(data["time_s"]) > 0
        )
    except (ValueError, TypeError):
        valid = False

    if not valid:
        data["ok"] = 0
        data["status"] = "failed"

        log = OUT.parent / f"{version}_N{n}_run{run}.log"
        log.write_text(result.stdout + "\n" + result.stderr)

    return data


configs = [
    (version, n)
    for n in THREADS
    for version in VERSIONS
]

print(f"H = {H}")
print(f"Configurations = {len(configs)}")

with OUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()

    # Warm up every configuration.
    for version, n in configs:
        row = execute(version, n, 0)
        writer.writerow(row)
        f.flush()

        print(f"Warm-up: {version}, N={n}: {row['status']}")

        if row["status"] != "ok":
            raise SystemExit("Warm-up failed. Sweep stopped.")

    # Interleave configurations to reduce order bias.
    for run in range(1, 4):
        order = configs if run % 2 else configs[::-1]

        for version, n in order:
            row = execute(version, n, run)

            writer.writerow(row)
            f.flush()

            print(
                f"{version:6s} N={n:2d} "
                f"run={run} time={row['time_s']} "
                f"status={row['status']}"
            )

print(f"Saved: {OUT}")

