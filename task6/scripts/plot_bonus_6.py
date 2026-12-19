#!/usr/bin/env python3
import csv
import matplotlib.pyplot as plt
from common import ROOT

summary_path = ROOT / 'results/bonus/fused_summary.csv'
if not summary_path.exists():
    raise SystemExit('Missing results/bonus/fused_summary.csv; run make bonus first.')

with summary_path.open() as f:
    rows = list(csv.DictReader(f))

out = ROOT / 'plots'
out.mkdir(exist_ok=True)

for G in [256, 1024, 2048]:
    rg = sorted(
        [r for r in rows if int(r['G']) == G],
        key=lambda r: int(r['N']),
    )
    if not rg:
        continue

    xs = [int(r['N']) for r in rg]
    three_pass = [float(r['three_pass_median_s']) for r in rg]
    fused = [float(r['fused_median_s']) for r in rg]
    gains = [float(r['fusion_gain']) for r in rg]

    fig, ax = plt.subplots()
    ax.plot(xs, three_pass, marker='o', label='three-pass data-parallel')
    ax.plot(xs, fused, marker='o', label='fused data-parallel')
    ax.set_xlabel('Threads N')
    ax.set_ylabel('Median diagnostic time (s)')
    ax.set_title(f'Task 6 bonus execution time — G={G}')
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / f'bonus_time_G{G}.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.plot(xs, gains, marker='o', label='fusion gain')
    ax.axhline(1.0, linestyle='--', label='equal performance')
    ax.set_xlabel('Threads N')
    ax.set_ylabel('Three-pass median / fused median')
    ax.set_title(f'Task 6 bonus fusion gain — G={G}')
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / f'bonus_fusion_gain_G{G}.png', dpi=160)
    plt.close(fig)

print('Bonus plots regenerated from saved bonus CSV files only.')
