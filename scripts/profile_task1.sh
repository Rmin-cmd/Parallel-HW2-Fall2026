#!/usr/bin/env bash

set -u

mkdir -p results/perf

export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=close
export OMP_PLACES=cores

G=1024
K=100

H=$(nproc)

echo "Profiling Task 1"
echo "G=$G"
echo "K=$K"
echo "H=$H"

EVENTS="task-clock,context-switches,cycles,instructions,cache-misses,L1-dcache-load-misses"

echo
echo "Profiling serial..."

perf stat \
    -e "$EVENTS" \
    -o results/perf/task1_serial.txt \
    ./heat serial "$G" "$G" "$K"

echo
echo "Profiling omp-basic at H=$H..."

OMP_NUM_THREADS=$H \
perf stat \
    -e "$EVENTS" \
    -o results/perf/task1_omp_H.txt \
    ./heat omp-basic "$G" "$G" "$K"

echo
echo "Profiling finished."
echo "Logs:"
echo "  results/perf/task1_serial.txt"
echo "  results/perf/task1_omp_H.txt"
