import csv
import os
import subprocess
from pathlib import Path

ENV = os.environ.copy()
ENV["OMP_DYNAMIC"] = "FALSE"
ENV["OMP_PROC_BIND"] = "close"
ENV["OMP_PLACES"] = "cores"

H = len(os.sched_getaffinity(0))
G = 2048
K = 100
SUMMARY = Path("results/task2c/summary.csv")
OUT = Path("perf/task2c")
OUT.mkdir(parents=True, exist_ok=True)

if not SUMMARY.exists():
    raise SystemExit("Missing results/task2c/summary.csv; run make plots-2c first.")

rows = list(csv.DictReader(SUMMARY.open()))
tiled = [r for r in rows if r["G"] == str(G) and r["version"] == "tile"]
if len(tiled) != 3:
    raise SystemExit("Expected three G=2048 tiled summary rows.")

best = min(tiled, key=lambda r: float(r["time_median"]))
best_tile = int(best["tile"])

EVENTS = "task-clock,context-switches,cycles,instructions,cache-misses,L1-dcache-load-misses"

(OUT / "config.txt").write_text(
    f"H={H}\nG={G}\nK={K}\nbest_tile={best_tile}\nevents={EVENTS}\n"
)

configs = [
    ("untiled", ["./heat", "row", str(G), str(G), str(K), str(H)]),
    (f"tile{best_tile}", ["./heat", "tile", str(G), str(G), str(K), str(H), str(best_tile)]),
]

for label, cmd in configs:
    print(f"Validating {label}")
    validation = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=ENV)
    (OUT / f"{label}_validation.txt").write_text(validation.stdout + "\n" + validation.stderr)
    if validation.returncode != 0:
        raise SystemExit(f"Validation failed for {label}")

    profile_cmd = cmd + ["--profile"]
    for run in range(1, 4):
        perf_file = OUT / f"{label}_run{run}.txt"
        stdout_file = OUT / f"{label}_run{run}_stdout.txt"
        stderr_file = OUT / f"{label}_run{run}_stderr.txt"

        full = ["perf", "stat", "-e", EVENTS, "-o", str(perf_file), "--"] + profile_cmd
        print(f"Profiling {label}, run {run}")

        try:
            result = subprocess.run(full, capture_output=True, text=True, timeout=60, env=ENV)
            stdout_file.write_text(result.stdout)
            stderr_file.write_text(result.stderr)
            status = "ok" if result.returncode == 0 else f"failed exit={result.returncode}"
        except subprocess.TimeoutExpired as e:
            stdout_file.write_text(e.stdout or "")
            stderr_file.write_text(e.stderr or "")
            status = "timeout"

        (OUT / f"{label}_run{run}_status.txt").write_text(status + "\n")
        print(f"  {status}")

print(f"Best G=2048 tile selected from sweep: {best_tile}x{best_tile}")
print(f"Saved perf logs in: {OUT}")
