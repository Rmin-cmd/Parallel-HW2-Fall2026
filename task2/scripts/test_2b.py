import os
import subprocess

BASE_ENV = os.environ.copy()
BASE_ENV["OMP_DYNAMIC"] = "FALSE"
BASE_ENV["OMP_PROC_BIND"] = "close"
BASE_ENV["OMP_PLACES"] = "cores"

SCHEDULES = [
    ("static", "static", "NA"),
    ("static,1", "static", "1"),
    ("dynamic,1", "dynamic", "1"),
    ("dynamic,16", "dynamic", "16"),
    ("guided,1", "guided", "1"),
]

TOL = 1e-10
failures = 0
runs = 0

for omp_schedule, label, chunk in SCHEDULES:
    for r, c in ((5, 7), (35, 37)):
        for k in (1, 2, 7):
            for n in (1, 2, 4):
                env = BASE_ENV.copy()
                env["OMP_SCHEDULE"] = omp_schedule

                result = subprocess.run(
                    ["./heat", "rowsched", str(r), str(c), str(k), str(n)],
                    capture_output=True, text=True, timeout=60, env=env
                )

                data = {}
                for line in result.stdout.splitlines():
                    if "=" in line:
                        key, value = line.split("=", 1)
                        data[key] = value

                runs += 1
                ok = (
                    result.returncode == 0
                    and data.get("ok") == "1"
                    and float(data.get("max_error", "inf")) <= TOL
                    and data.get("K_actual") == str(k)
                    and data.get("N_actual") == str(n)
                )

                status = "PASS" if ok else "FAIL"
                print(
                    f"{label:7s} chunk={chunk:>2s} "
                    f"{r}x{c} K={k} N={n}: {status}"
                )

                if not ok:
                    failures += 1
                    print(result.stdout)
                    print(result.stderr)

print(f"\nTask 2b: {runs - failures}/{runs} tests passed")
if failures:
    raise SystemExit(1)
