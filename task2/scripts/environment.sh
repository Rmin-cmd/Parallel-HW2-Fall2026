
#!/usr/bin/env bash

set -euo pipefail

mkdir -p results/task2a

{
    echo "=== Date ==="
    date --iso-8601=seconds

    echo
    echo "=== Operating system ==="
    uname -a

    echo
    echo "=== Compiler ==="
    gcc --version

    echo
    echo "=== CPU information ==="
    lscpu

    echo
    echo "=== CPU affinity ==="
    taskset -pc $$

    echo
    echo "=== Available hardware threads ==="
    python3 -c 'import os; print(len(os.sched_getaffinity(0)))'

    echo
    echo "=== Cache line size ==="
    cat /sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size

    echo
    echo "=== OpenMP environment ==="
    env | sort | grep '^OMP_' || true

    echo
    echo "=== Compiler flags ==="
    echo "-std=c11 -O2 -fopenmp -ffp-contract=off -Wall -Wextra -lm"

    echo
    echo "=== Perf version ==="
    perf --version

    echo
    echo "=== Source checksum ==="
    sha256sum heat.c Makefile

} | tee results/task2a/environment.txt

