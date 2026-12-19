#!/usr/bin/env python3
import csv
import math
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ.update(OMP_DYNAMIC='FALSE', OMP_PROC_BIND='close', OMP_PLACES='cores')
H = len(os.sched_getaffinity(0))
VERSIONS = ['serial-conv', 'critical-conv', 'reduction-conv']
PAR_THREADS = [n for n in (1, 2, 4) if n <= H]
FIELDS = [
    'version','rows','cols','tol','N_requested','N_actual','K_actual',
    'final_residual','converged','max_error','ok','status'
]

def parse_output(text):
    out = {}
    for line in text.splitlines():
        if '=' in line:
            k, v = line.split('=', 1)
            out[k] = v
    return out

def read_grid(path):
    with open(path, newline='') as f:
        return [[float(x) for x in row] for row in csv.reader(f)]

def run(version, rows, cols, tol, threads):
    with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as tmp:
        dump = tmp.name
    try:
        q = subprocess.run(
            ['./heat', version, str(rows), str(cols), str(tol), str(threads), '--dump', dump],
            capture_output=True, text=True, timeout=60
        )
        d = parse_output(q.stdout)
        grid = read_grid(dump) if Path(dump).exists() and Path(dump).stat().st_size else []
        if q.returncode != 0:
            raise RuntimeError(f'{version} {rows}x{cols} tol={tol} N={threads} failed\n{q.stdout}\n{q.stderr}')
        return d, grid
    finally:
        Path(dump).unlink(missing_ok=True)

def max_error(a, b):
    return max(abs(x-y) for ra, rb in zip(a,b) for x,y in zip(ra,rb))

def check_boundaries(grid):
    r, c = len(grid), len(grid[0])
    for i in range(r):
        for j in range(c):
            v = grid[i][j]
            assert math.isfinite(v)
            assert -1e-10 <= v <= 100.0 + 1e-10
            if i in (0, r-1) or j in (0, c-1):
                expected = 100.0 if i == 0 and 0 < j < c-1 else 0.0
                assert v == expected, (i, j, v, expected)

def main():
    rows_out = []
    failures = []

    # Exact 3x3 sanity check for both required tolerances.
    for tol in (0.1, 0.01):
        for version in VERSIONS:
            threads_list = [1] if version == 'serial-conv' else PAR_THREADS
            for n in threads_list:
                d, grid = run(version, 3, 3, tol, n)
                try:
                    assert int(d['K_actual']) == 2
                    assert float(d['final_residual']) == 0.0
                    assert int(d['converged']) == 1
                    assert grid[1][1] == 25.0
                    check_boundaries(grid)
                except AssertionError as e:
                    failures.append(f'3x3 exact failed: {version}, tol={tol}, N={n}: {e}')
                rows_out.append({k:d.get(k,'NA') for k in FIELDS})

    # Required rectangular comparisons against serial.
    for r, c in ((5,7), (35,37)):
        for tol in (0.1, 0.01):
            ref, ref_grid = run('serial-conv', r, c, tol, 1)
            check_boundaries(ref_grid)
            rows_out.append({k:ref.get(k,'NA') for k in FIELDS})
            for version in ('critical-conv', 'reduction-conv'):
                for n in PAR_THREADS:
                    d, grid = run(version, r, c, tol, n)
                    err = max_error(grid, ref_grid)
                    try:
                        assert int(d['K_actual']) == int(ref['K_actual'])
                        assert int(d['converged']) == int(ref['converged'])
                        assert abs(float(d['final_residual']) - float(ref['final_residual'])) <= 1e-10
                        assert err <= 1e-10
                        assert int(d['ok']) == 1
                        check_boundaries(grid)
                    except AssertionError as e:
                        failures.append(f'rectangular failed: {version}, {r}x{c}, tol={tol}, N={n}, err={err}: {e}')
                    row = {k:d.get(k,'NA') for k in FIELDS}
                    row['max_error'] = f'{err:.17g}'
                    rows_out.append(row)

    # Robustness: odd rectangular grid and unseen tolerance.
    ref, ref_grid = run('serial-conv', 17, 23, 0.037, 1)
    rows_out.append({k:ref.get(k,'NA') for k in FIELDS})
    for version in ('critical-conv','reduction-conv'):
        for n in PAR_THREADS:
            d, grid = run(version, 17, 23, 0.037, n)
            err = max_error(grid, ref_grid)
            if int(d['K_actual']) != int(ref['K_actual']) or err > 1e-10:
                failures.append(f'robustness failed: {version}, N={n}, err={err}')
            row = {k:d.get(k,'NA') for k in FIELDS}
            row['max_error'] = f'{err:.17g}'
            rows_out.append(row)

    out = ROOT/'results/correctness/task4.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader(); w.writerows(rows_out)

    if failures:
        print('\n'.join(failures))
        raise SystemExit('Correctness FAILED; do not benchmark.')
    print(f'PASS: {len(rows_out)} Task 4 correctness cases. H={H}.')
    print(f'Wrote {out}')

if __name__ == '__main__':
    main()
