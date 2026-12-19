# Task 6 — Functional Parallelism with OpenMP Sections

This directory is isolated from Tasks 1–5. It generates timestep-99 and timestep-100 grids with exactly 100 **serial Jacobi** steps, then compares three separate diagnostic passes: average, maximum, and total change.

## Build and validate
```bash
export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=close
export OMP_PLACES=cores
make
make test
```
Do not benchmark unless `make test` passes.

## Experiments
```bash
make sweep
make instrument
make profile
make plots
```
`make sweep` writes raw and summary CSVs. `make plots` reads saved CSV only and never reruns benchmarks.

## Versions
- `sequential`: three serial diagnostic passes; speedup baseline.
- `data-parallel`: three ordered passes, each using `omp parallel for schedule(static)` and a reduction.
- `functional-parallel`: one `omp parallel sections` region with exactly three sections; each section calls one serial diagnostic function.

The 100-step heat simulation, allocation, validation, printing, and CSV writing are excluded from the diagnostic wall-time reported by `heat`.

## CLI
```bash
./heat sequential ROWS COLS THREADS [--repeat R]
./heat data-parallel ROWS COLS THREADS [--repeat R]
./heat functional-parallel ROWS COLS THREADS [--repeat R]
./heat instrument ROWS COLS THREADS
./heat prepare-input ROWS COLS OUTFILE
./heat profile-file VERSION THREADS INPUTFILE [--repeat R]
```

## Outputs
- `results/correctness/task6.csv`: correctness checks.
- `results/functional/functional.csv`: all 3 measured runs per configuration.
- `results/functional/summary.csv`: min/median/max, speedup, efficiency.
- `results/instrumentation/sections.csv`: section thread IDs and durations.
- `results/profiling/*.txt`: raw `perf stat` logs.
- `results/environment.txt`: affinity/compiler/CPU environment.
- `plots/*.png`: figures generated from saved CSV only.

No MLUPS is reported because Task 6 times diagnostics, not lattice updates.
