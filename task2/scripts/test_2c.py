import os
import subprocess

ENV = os.environ.copy()
ENV["OMP_DYNAMIC"] = "FALSE"
ENV["OMP_PROC_BIND"] = "close"
ENV["OMP_PLACES"] = "cores"

TILES = (16, 32, 64)
TOL = 1e-10
runs = 0
failures = 0

for tile in TILES:
    for r, c in ((5, 7), (35, 37)):
        for k in (1, 2, 7):
            for n in (1, 2, 4):
                result = subprocess.run(
                    ["./heat", "tile", str(r), str(c), str(k), str(n), str(tile)],
                    capture_output=True, text=True, timeout=60, env=ENV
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
                    and data.get("tile") == str(tile)
                )

                print(
                    f"tile={tile:2d} {r}x{c} K={k} N={n}: "
                    f"{'PASS' if ok else 'FAIL'}"
                )

                if not ok:
                    failures += 1
                    print(result.stdout)
                    print(result.stderr)

print(f"\nTask 2c: {runs - failures}/{runs} tests passed")
if failures:
    raise SystemExit(1)
