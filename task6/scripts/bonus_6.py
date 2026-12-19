#!/usr/bin/env python3
import statistics

from common import (
    ROOT,
    H,
    thread_counts,
    run_heat,
    choose_repeat,
    write_csv,
    write_environment,
)

GRIDS = [256, 1024, 2048]
VERSIONS = ['data-parallel', 'fused-data-parallel']
RUNS = 3


def timeout_row(version, G, n, repeat, run):
    return dict(
        version=version,
        G=G,
        N_requested=n,
        N_actual='NA',
        repeat=repeat,
        run=run,
        time_s='NA',
        avg='NA',
        max_temp='NA',
        total_change='NA',
        max_error='NA',
        ok=0,
        status='timeout',
    )


h = H()
ns = thread_counts(h)
write_environment()
raw = []

for G in GRIDS:
    # Reuse Task 6's repeat-selection policy so the complete diagnostic
    # operation accumulates roughly >= 0.1 s when practical.
    repeat = choose_repeat(G, ns)
    print(f'BONUS G={G}: H={h}, P6={ns}, repeat={repeat}')

    for version in VERSIONS:
        for n in ns:
            for run in range(1, RUNS + 1):
                try:
                    d = run_heat(version, G, G, n, repeat)
                except TimeoutError:
                    raw.append(timeout_row(version, G, n, repeat, run))
                    print(f'TIMEOUT: {version}, G={G}, N={n}, run={run}')
                    continue

                if d.get('ok') != '1':
                    raw.append(
                        dict(
                            version=version,
                            G=G,
                            N_requested=n,
                            N_actual=d.get('N_actual', 'NA'),
                            repeat=repeat,
                            run=run,
                            time_s=d.get('time_s', 'NA'),
                            avg=d.get('avg', 'NA'),
                            max_temp=d.get('max_temp', 'NA'),
                            total_change=d.get('total_change', 'NA'),
                            max_error=d.get('max_error', 'NA'),
                            ok=0,
                            status=d.get('status', 'FAIL'),
                        )
                    )
                    print(f'FAILED: {version}, G={G}, N={n}, run={run}')
                    continue

                raw.append(
                    dict(
                        version=version,
                        G=G,
                        N_requested=n,
                        N_actual=d['N_actual'],
                        repeat=repeat,
                        run=run,
                        time_s=float(d['time_s']),
                        avg=float(d['avg']),
                        max_temp=float(d['max_temp']),
                        total_change=float(d['total_change']),
                        max_error=float(d['max_error']),
                        ok=1,
                        status=d['status'],
                    )
                )

fields = [
    'version', 'G', 'N_requested', 'N_actual', 'repeat', 'run',
    'time_s', 'avg', 'max_temp', 'total_change', 'max_error', 'ok', 'status'
]
write_csv(ROOT / 'results/bonus/fused.csv', raw, fields)

summary = []
for G in GRIDS:
    for n in ns:
        three_pass = [
            r for r in raw
            if r['G'] == G
            and r['N_requested'] == n
            and r['version'] == 'data-parallel'
            and r['ok'] == 1
            and str(r['status']).upper() == 'OK'
        ]
        fused = [
            r for r in raw
            if r['G'] == G
            and r['N_requested'] == n
            and r['version'] == 'fused-data-parallel'
            and r['ok'] == 1
            and str(r['status']).upper() == 'OK'
        ]

        if not three_pass or not fused:
            continue

        three_times = [float(r['time_s']) for r in three_pass]
        fused_times = [float(r['time_s']) for r in fused]
        three_med = statistics.median(three_times)
        fused_med = statistics.median(fused_times)

        summary.append(
            dict(
                G=G,
                N=n,
                repeat=three_pass[0]['repeat'],
                n_runs_three_pass=len(three_times),
                n_runs_fused=len(fused_times),
                three_pass_min_s=min(three_times),
                three_pass_median_s=three_med,
                three_pass_max_s=max(three_times),
                fused_min_s=min(fused_times),
                fused_median_s=fused_med,
                fused_max_s=max(fused_times),
                fusion_gain=three_med / fused_med,
            )
        )

summary_fields = [
    'G', 'N', 'repeat', 'n_runs_three_pass', 'n_runs_fused',
    'three_pass_min_s', 'three_pass_median_s', 'three_pass_max_s',
    'fused_min_s', 'fused_median_s', 'fused_max_s', 'fusion_gain'
]
write_csv(ROOT / 'results/bonus/fused_summary.csv', summary, summary_fields)

print(
    f'Wrote {len(raw)} bonus raw runs and {len(summary)} valid '
    f'three-pass-vs-fused comparisons.'
)
