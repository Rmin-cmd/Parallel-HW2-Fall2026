
import csv
import os
import subprocess
from pathlib import Path

os.environ["OMP_DYNAMIC"] = "FALSE"
os.environ["OMP_PROC_BIND"] = "close"
os.environ["OMP_PLACES"] = "cores"

OUT = Path("results/correctness/task2a.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

TOL = 1e-10
H = len(os.sched_getaffinity(0))

if H < 4:
    raise SystemExit("Required tests need at least 4 CPUs.")

records = []


def run(version, r, c, k, n, expected=None):
    cmd = [
        "./heat", version, str(r), str(c),
        str(k), str(n)
    ]

    result = subprocess.run(
        cmd, capture_output=True,
        text=True, timeout=60
    )

    data = {}
    grid = []

    for line in result.stdout.splitlines():
        if "=" not in line:
            continue

        key, value = line.split("=", 1)

        if key == "grid":
            grid.append([float(x) for x in value.split(",")])
        else:
            data[key] = value

    passed = (
        result.returncode == 0
        and data.get("ok") == "1"
        and float(data.get("max_error", "inf")) <= TOL
        and data.get("N_actual") == str(n)
        and data.get("K_actual") == str(k)
    )

    if expected is not None:
        interior = [row[1:-1] for row in grid[1:-1]]

        passed = (
            passed
            and len(interior) == len(expected)
            and all(
                len(a) == len(b)
                and all(abs(x-y) <= TOL for x, y in zip(a, b))
                for a, b in zip(interior, expected)
            )
        )

    records.append({
        "version": version,
        "rows": r,
        "cols": c,
        "K": k,
        "N": n,
        "max_error": data.get("max_error", "NA"),
        "ok": int(passed),
        "status": "ok" if passed else "failed"
    })

    print(
        f"{version:6s} {r}x{c} K={k} N={n}: "
        f"{'PASS' if passed else 'FAIL'}"
    )

    if not passed:
        print(result.stderr)
        print(result.stdout)


# Exact-value tests.
for version in ("serial", "row", "column"):

    for k in (0, 1, 2, 7):
        run(version, 3, 3, k, 1,
            [[0.0 if k == 0 else 25.0]])

    run(version, 5, 5, 0, 1, [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0]
    ])

    run(version, 5, 5, 1, 1, [
        [25, 25, 25],
        [0, 0, 0],
        [0, 0, 0]
    ])

    run(version, 5, 5, 2, 1, [
        [31.25, 37.5, 31.25],
        [6.25, 6.25, 6.25],
        [0, 0, 0]
    ])


# Rectangular full-grid comparisons.
for version in ("row", "column"):
    for r, c in ((5, 7), (35, 37)):
        for k in (1, 2, 7):
            for n in (1, 2, 4):
                run(version, r, c, k, n)


# Validate actual benchmark configurations.
for version in ("row", "column"):
    for n in sorted({2, H}):
        run(version, 1024, 1024, 100, n)


with OUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

passed = sum(row["ok"] for row in records)

print(f"\nPassed {passed}/{len(records)} tests")
print(f"Saved: {OUT}")

if passed != len(records):
    raise SystemExit(1)

