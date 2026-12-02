"""Figures for the report that are built purely from log files (no simulator needed).

  python make_report_figs.py            # writes logs/fig_yaw_drift.png and logs/fig_hacking.png
"""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, 'logs')
BASELINE = os.path.join(HERE, '..', 'part1', 'baseline_results.csv')


def rolling(x, n):
    x = np.asarray(x, dtype=float)
    if len(x) < n:
        return x
    k = np.ones(n) / n
    return np.convolve(x, k, mode='valid')


def fig_yaw_drift():
    rows = list(csv.DictReader(open(BASELINE)))
    runs = [int(r['run']) for r in rows]
    herr = [float(r['final_heading_err_deg']) for r in rows]
    zerr = [float(r['mean_abs_z_err_last10s']) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].bar(runs, herr, color='tab:red')
    ax[0].axhline(10, color='k', ls='--', lw=1, label='Task A tolerance (10 deg)')
    ax[0].set_xlabel('run'); ax[0].set_ylabel('final heading error [deg]')
    ax[0].set_title('fly_straight.py, reference disturbance')
    ax[0].legend(fontsize=8)
    ax[1].bar(runs, zerr, color='tab:blue')
    ax[1].axhline(0.3, color='k', ls='--', lw=1, label='position tolerance (0.3 m)')
    ax[1].set_xlabel('run'); ax[1].set_ylabel('mean |z error|, last 10 s [m]')
    ax[1].set_title('altitude hold')
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(LOGS, 'fig_yaw_drift.png')
    fig.savefig(out, dpi=150)
    print('wrote', out)


def fig_hacking():
    rows = list(csv.DictReader(open(os.path.join(LOGS, 'hack_naive', 'progress.csv'))))
    t = np.array([int(r['timestep']) for r in rows]) / 1000.0
    ln = np.array([float(r['ep_len']) for r in rows])
    crash = np.array([1.0 if r['failure'] else 0.0 for r in rows])
    w = 50
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(t[w - 1:], rolling(ln, w), color='tab:red')
    ax[0].axhline(300, color='k', ls='--', lw=1, label='full episode (300 steps)')
    ax[0].set_xlabel('environment timestep [k]'); ax[0].set_ylabel('episode length (rolling 50)')
    ax[0].set_title('naive reward: episodes get shorter'); ax[0].legend(fontsize=8)
    ax[1].plot(t[w - 1:], rolling(crash, w), color='tab:purple')
    ax[1].set_xlabel('environment timestep [k]'); ax[1].set_ylabel('fraction ended by a failure (rolling 50)')
    ax[1].set_title('naive reward: policy learns to crash'); ax[1].set_ylim(0, 1)
    fig.tight_layout()
    out = os.path.join(LOGS, 'fig_hacking.png')
    fig.savefig(out, dpi=150)
    print('wrote', out)


if __name__ == '__main__':
    fig_yaw_drift()
    fig_hacking()
