#!/usr/bin/env bash

set -euo pipefail

export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=close
export OMP_PLACES=cores

G=1024
K=100

CSV="results/task1_timing.csv"

# Determine H from CPUs available to this process.
H=$(nproc)

# Required unique thread counts from {1,2,4,8,H}, <= H.
THREADS=()

for N in 1 2 4 8
do
    if [ "$N" -le "$H" ]; then
        THREADS+=("$N")
    fi
done

already_present=0

for N in "${THREADS[@]}"
do
    if [ "$N" -eq "$H" ]; then
        already_present=1
    fi
done

if [ "$already_present" -eq 0 ]; then
    THREADS+=("$H")
fi


echo "Detected H=$H"
echo "Task 1 thread counts: ${THREADS[*]}"


echo \
"version,rows,cols,K_requested,K_actual,N_requested,N_actual,schedule,chunk,run,time_s,max_error,ok,mode,status" \
> "$CSV"


extract_field()
{
    local text="$1"
    local key="$2"

    printf '%s\n' "$text" |
        awk -F= -v key="$key" '$1 == key {print $2}'
}


echo
echo "========================================="
echo "SERIAL WARM-UP"
echo "========================================="

./heat serial "$G" "$G" "$K" > /dev/null


echo
echo "========================================="
echo "SERIAL MEASURED RUNS"
echo "========================================="

for RUN in 1 2 3
do
    echo "Serial run $RUN"

    OUTPUT=$(./heat serial "$G" "$G" "$K")

    TIME=$(extract_field "$OUTPUT" "time_s")
    KACTUAL=$(extract_field "$OUTPUT" "K_actual")

    FINITE=$(extract_field "$OUTPUT" "finite_range")
    BOUNDARY=$(extract_field "$OUTPUT" "boundaries")

    OK=0

    if [ "$FINITE" = "PASS" ] &&
       [ "$BOUNDARY" = "PASS" ]; then
        OK=1
    fi

    echo \
"serial,$G,$G,$K,$KACTUAL,NA,1,NA,NA,$RUN,$TIME,0,$OK,fixed,ok" \
>> "$CSV"
done


for N in "${THREADS[@]}"
do

    echo
    echo "========================================="
    echo "VALIDATING OPENMP N=$N"
    echo "========================================="

    VALIDATION=$(
        OMP_NUM_THREADS=$N \
        ./heat validate-basic "$G" "$G" "$K"
    )

    VALID_OK=$(extract_field "$VALIDATION" "ok")
    MAX_ERROR=$(extract_field "$VALIDATION" "max_error")
    VALID_ACTUAL=$(extract_field "$VALIDATION" "N_actual")

    if [ "$VALID_OK" != "1" ]; then
        echo "ERROR: validation failed for N=$N"
        printf '%s\n' "$VALIDATION"
        exit 1
    fi

    echo "Validation passed."
    echo "Requested N=$N"
    echo "Actual N=$VALID_ACTUAL"
    echo "max_error=$MAX_ERROR"


    echo
    echo "OpenMP warm-up N=$N"

    OMP_NUM_THREADS=$N \
        ./heat omp-basic "$G" "$G" "$K" \
        > /dev/null


    echo "Measured runs N=$N"

    for RUN in 1 2 3
    do
        echo "  run $RUN"

        OUTPUT=$(
            OMP_NUM_THREADS=$N \
            ./heat omp-basic "$G" "$G" "$K"
        )

        TIME=$(extract_field "$OUTPUT" "time_s")
        KACTUAL=$(extract_field "$OUTPUT" "K_actual")
        NACTUAL=$(extract_field "$OUTPUT" "N_actual")
        FINITE=$(extract_field "$OUTPUT" "finite_range")
        BOUNDARY=$(extract_field "$OUTPUT" "boundaries")

        OK=0

        if [ "$FINITE" = "PASS" ] &&
           [ "$BOUNDARY" = "PASS" ] &&
           [ "$VALID_OK" = "1" ]; then
            OK=1
        fi

        echo \
"omp-basic,$G,$G,$K,$KACTUAL,$N,$NACTUAL,static,default,$RUN,$TIME,$MAX_ERROR,$OK,fixed,ok" \
>> "$CSV"
    done
done


echo
echo "========================================="
echo "TASK 1 SWEEP COMPLETE"
echo "========================================="
echo "Raw results:"
echo "$CSV"
