#!/usr/bin/env python3
import math
from common import ROOT, H, thread_counts, run_heat, write_csv

rows = []
h = H()
ns = thread_counts(h)

for R, C in [(5, 7), (35, 37)]:
    ref = run_heat('sequential', R, C, 1, 1)
    refs = {k: float(ref[k]) for k in ['avg', 'max_temp', 'total_change']}

    for version in [
        'sequential',
        'data-parallel',
        'functional-parallel',
        'fused-data-parallel',
    ]:
        test_ns = [1] if version == 'sequential' else ns

        for n in test_ns:
            d = run_heat(version, R, C, n, 1)
            vals = {k: float(d[k]) for k in refs}
            errors = {k: abs(vals[k] - refs[k]) for k in refs}
            limits = {k: 1e-10 * max(1.0, abs(refs[k])) for k in refs}

            assert all(math.isfinite(vals[k]) for k in vals)
            assert all(errors[k] <= limits[k] for k in errors), (
                version, R, C, n, errors, limits
            )
            assert d['inputs_unchanged'] == '1'
            assert d['boundaries_ok'] == '1'
            assert d['ok'] == '1'

            rows.append(
                dict(
                    test='diagnostics',
                    version=version,
                    rows=R,
                    cols=C,
                    N=n,
                    avg=vals['avg'],
                    max_temp=vals['max_temp'],
                    total_change=vals['total_change'],
                    avg_error=errors['avg'],
                    max_error=errors['max_temp'],
                    change_error=errors['total_change'],
                    ok=1,
                )
            )

write_csv(
    ROOT / 'results/correctness/task6.csv',
    rows,
    [
        'test', 'version', 'rows', 'cols', 'N',
        'avg', 'max_temp', 'total_change',
        'avg_error', 'max_error', 'change_error', 'ok'
    ],
)

print(
    f'PASS: {len(rows)} Task 6 correctness configurations '
    f'(including fused bonus); H={h}, P6={ns}'
)
