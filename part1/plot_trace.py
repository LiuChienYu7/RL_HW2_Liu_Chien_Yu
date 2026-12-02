#!/usr/bin/env python3
"""
plot_trace.py -- plot one or more per-step traces written by fly_straight.py --trace
or run_baseline.py --trace-dir (figures for Part 1 / Appendix A).

    python3 plot_trace.py traces/run_001.csv --target 3.19 0.51 2.72 --out fig_run001.png
    python3 plot_trace.py kp05.csv kp30.csv --labels "Kp=0.5" "Kp=3.0" --target 0 0 3 --out fig_kp.png
"""

import argparse
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('traces', nargs='+')
    ap.add_argument('--labels', nargs='+', default=None)
    ap.add_argument('--target', type=float, nargs=3, default=None)
    ap.add_argument('--out', default='trace.png')
    args = ap.parse_args()
    labels = args.labels or args.traces

    fig, axes = plt.subplots(5, 1, figsize=(8, 10), sharex=True)
    names = ['x', 'y', 'z', 'yaw_deg', 'dist']
    ylab = ['x [m]', 'y [m]', 'z [m]', 'yaw [deg]', 'distance to target [m]']
    for path, lab in zip(args.traces, labels):
        d = load(path)
        for ax, n in zip(axes, names):
            ax.plot(d['t'], d[n], lw=1.5, label=lab)
    if args.target:
        for ax, v in zip(axes[:3], args.target):
            ax.axhline(v, color='k', ls='--', lw=1)
    axes[4].axhline(0.3, color='r', ls=':', lw=1, label='0.3 m')
    for ax, yl in zip(axes, ylab):
        ax.set_ylabel(yl)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[4].legend(fontsize=8)
    axes[-1].set_xlabel('time [s]')
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
