import csv
import os
import subprocess
from pathlib import Path

ENV = os.environ.copy()
ENV["OMP_DYNAMIC"] = "FALSE"
ENV["OMP_PROC_BIND"] = "close"
ENV["OMP_PLACES"] = "cores"

H = len(os.sched_getaffinity(0))
K = 100
GRIDS = (1024, 2048)
TILES = (16, 32, 64)

OUT = Path("results/task2c/raw.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

FIELDS = [
    "version", "rows", "cols", "K_requested", "K_actual",
    "N_requested", "N_actual", "schedule", "chunk", "tile",
    "repeat", "run", "time_s", "MLUPS", "max_error", "checksum",
    "ok", "mode", "status"
]

CONFIGS = []
for g in GRIDS:
    CONFIGS.append(("row", g, "NA"))
    for tile in TILES:
        CONFIGS.append(("tile", g, str(tile)))


def execute(version, g, tile, run):
    data = {field: "NA" for field in FIELDS}
    data.update({
        "version": version,
        "rows": g,
        "cols": g,
        "K_requested": K,
        "N_requested": H,
        "schedule": "static",
        "chunk": "NA",
        "tile": tile,
        "repeat": 1,
        "run": run,
        "mode": "fixed",
        "ok": 0,
        "status": "failed",
    })

    cmd = ["./heat", version, str(g), str(g), str(K), str(H)]
    if version == "tile":
        cmd.append(tile)

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=60, env=ENV
        )
    except subprocess.TimeoutExpired:
        data["status"] = "timeout"
        return data

    for line in result.stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key in FIELDS and key != "run":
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
        label = "untiled" if version == "row" else f"tile{tile}"
        (OUT.parent / f"G{g}_{label}_run{run}.log").write_text(
            result.stdout + "\n" + result.stderr
        )

    return data


print(f"H = {H}")
print(f"Task 2c configurations = {len(CONFIGS)}")

with OUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()

    for version, g, tile in CONFIGS:
        row = execute(version, g, tile, 0)
        writer.writerow(row)
        f.flush()
        label = "untiled" if version == "row" else f"tile={tile}"
        print(f"warm-up G={g} {label}: {row['status']}")
        if row["status"] != "ok":
            raise SystemExit("Warm-up failed; sweep stopped.")

    for run in range(1, 4):
        order = CONFIGS if run % 2 else list(reversed(CONFIGS))
        for version, g, tile in order:
            row = execute(version, g, tile, run)
            writer.writerow(row)
            f.flush()
            label = "untiled" if version == "row" else f"tile={tile}"
            print(
                f"G={g} {label:10s} run={run} "
                f"time={row['time_s']} status={row['status']}"
            )

print(f"Saved: {OUT}")
