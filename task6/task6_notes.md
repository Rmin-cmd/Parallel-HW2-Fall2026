# Task 6 Notes

## Semantics
`omp for` is data parallelism: one operation is split across many loop iterations. `omp sections` is functional parallelism: independent functions/blocks are assigned to team threads.

There are exactly three functional sections, so at most three threads can do useful section work simultaneously. With N>3, extra threads have no section to execute. OpenMP does not guarantee which thread runs which section.

## Input-grid retention
Both buffers are initialized as timestep 0. Each Jacobi step computes `new` from read-only `old`, then swaps pointers. After step 100, `old` points to timestep 100 (`current`) and `new` points to timestep 99 (`previous`). Both are then read-only for diagnostics.

## Diagnostics
For L=(R-2)(C-2) interior cells:
- average: sum(current)/L
- maximum: max(current)
- total change: sum(abs(current-previous))

Total change is a **sum**, not Task 4's maximum residual. Required comparisons keep three separate full passes for fairness.

## Synchronization
The functional version has one `parallel sections` construct and an implicit barrier at its end. Each section writes a different result variable, so no critical/atomic/lock is required. Results are read only after the barrier.

## Load imbalance
If one section is slower, threads that finish the other sections wait at the implicit barrier. Ideal functional runtime is bounded roughly by the longest section plus OpenMP overhead, not by the sum of section durations.

## Timing
Only the complete three-diagnostic operation is timed. Input generation, allocation, validation, printing, CSV writing and plotting are outside the timed diagnostic region. Short operations are repeated and the per-operation time is reported. The same repeat is used for directly compared versions at each G.

## Functional timeline
```text
                 omp parallel sections begins

THREAD ?                 THREAD ?                  THREAD ?
   |                         |                         |
average section          max section             total-change section
serial function          serial function          serial function
   |                         |                         |
   +----------- finish -----+-------------------------+
                             |
                    implicit sections barrier
                             |
                      results may be read
```
Actual thread IDs are runtime-controlled.

With N=2:
```text
time --->
Thread A: [ section 1 ][ section 3 ]
Thread B: [ section 2 ].....wait.....
                         | barrier |
```
The exact assignment/order is not guaranteed.

Load imbalance example:
```text
time --->
Thread A: [ average   ]........wait........
Thread B: [ maximum ]..........wait........
Thread C: [       total change        ]
                                      | barrier |
```

## Questions that require real measurements
Do not answer yet: which implementation is fastest; whether N=3 is optimal; measured section imbalance; measured profiling/caching behavior; bandwidth conclusions; comparison with original predictions.
