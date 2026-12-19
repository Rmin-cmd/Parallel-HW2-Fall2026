#!/usr/bin/env bash

set -euo pipefail

export OMP_DYNAMIC=FALSE

mkdir -p results

OUT="results/task1b_correctness.csv"

echo "rows,cols,K,N_requested,validation_output" > "$OUT"

for dims in "5 7" "35 37"
do
    read -r rows cols <<< "$dims"

    for K in 1 2 7
    do
        for N in 1 2 4
        do
            echo "Testing ${rows}x${cols}, K=${K}, N=${N}"

            line=$(
                OMP_NUM_THREADS=$N \
                ./heat validate-basic \
                "$rows" "$cols" "$K"
            )

            printf '%s,%s,%s,%s,"%s"\n' \
                "$rows" \
                "$cols" \
                "$K" \
                "$N" \
                "$line" \
                >> "$OUT"
        done
    done
done

echo
echo "All Task 1b correctness cases passed."
echo "Saved to $OUT"
