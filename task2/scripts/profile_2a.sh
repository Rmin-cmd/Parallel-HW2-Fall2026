
#!/usr/bin/env bash

set -euo pipefail

export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=close
export OMP_PLACES=cores

H=$(python3 -c 'import os; print(len(os.sched_getaffinity(0)))')

G=1024
K=100

OUT=perf/task2a

mkdir -p "$OUT"

EVENTS="task-clock,context-switches,cycles,instructions,cache-misses,L1-dcache-load-misses"

echo "H=$H" | tee "$OUT/config.txt"
echo "G=$G" | tee -a "$OUT/config.txt"
echo "K=$K" | tee -a "$OUT/config.txt"
echo "events=$EVENTS" | tee -a "$OUT/config.txt"

for version in row column; do

    echo "Validating $version at N=$H"

    timeout 60 ./heat "$version" "$G" "$G" "$K" "$H" \
        > "$OUT/${version}_validation.txt"

    echo "Profiling $version at N=$H"

    for run in 1 2 3; do

        if timeout 60 perf stat \
            -e "$EVENTS" \
            -o "$OUT/${version}_run${run}.txt" \
            -- ./heat "$version" "$G" "$G" "$K" "$H" --profile \
            > "$OUT/${version}_run${run}_stdout.txt" \
            2> "$OUT/${version}_run${run}_stderr.txt"
        then
            echo "run=$run status=ok"
        else
            rc=$?
            status=failed

            if [ "$rc" -eq 124 ]; then
                status=timeout
            fi

            echo "run=$run status=$status exit=$rc" \
                | tee "$OUT/${version}_run${run}_status.txt"
        fi

    done
done

