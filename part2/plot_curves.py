#!/usr/bin/env python3
"""
plot_curves.py -- training curves (episode reward and success rate vs timestep).

    python plot_curves.py --runs logs/pretrain logs/finetune --out logs/training_curve.png
    # ablation (bonus a): one curve per run, labelled
    python plot_curves.py --runs logs/abl_dqn logs/abl_double logs/abl_dueling logs/pretrain \
        --labels DQN "Double DQN" "Dueling DQN" "Double+Dueling" --out logs/ablation.png

Runs listed together without --labels are treated as consecutive stages
(e.g. surrogate pre-training followed by Gazebo fine-tuning): their timesteps
are concatenated and a dashed line marks the switch.
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402


def load(run_dir):
    with open(os.path.join(run_dir, 'progress.csv')) as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r['timestep']) for r in rows])
    rew = np.array([float(r['ep_reward']) for r in rows])
    succ = np.array([float(r['success']) for r in rows])
    ev = None
    ep = os.path.join(run_dir, 'eval.csv')
    if os.path.exists(ep):
        with open(ep) as f:
            er = list(csv.DictReader(f))
        if er:
            ev = (np.array([float(r['timestep']) for r in er]),
                  np.array([float(r['success_rate']) for r in er]))
    return t, rew, succ, ev


def rolling(x, w):
    if len(x) == 0:
        return x
    w = max(1, min(w, len(x)))
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty(len(x))
    for i in range(len(x)):
        lo = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--labels', nargs='+', default=None)
    ap.add_argument('--window', type=int, default=50, help='rolling window (episodes)')
    ap.add_argument('--out', default='training_curve.png')
    ap.add_argument('--title', default='Task A - DQN training')
    args = ap.parse_args()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    if args.labels:                          # independent runs (ablation)
        for run, lab in zip(args.runs, args.labels):
            t, rew, succ, ev = load(run)
            ax1.plot(t, rolling(rew, args.window), label=lab, lw=1.6)
            line, = ax2.plot(t, rolling(succ, args.window), label=f'{lab} (training)', lw=1.6)
            if ev is not None:
                ax2.plot(ev[0], ev[1], 'o--', color=line.get_color(), ms=3, lw=1,
                         label=f'{lab} (greedy eval)')
    else:                                    # consecutive stages
        offset = 0.0
        for k, run in enumerate(args.runs):
            t, rew, succ, ev = load(run)
            name = os.path.basename(os.path.normpath(run))
            if k > 0:
                for ax in (ax1, ax2):
                    ax.axvline(offset, color='grey', ls='--', lw=1)
            ax1.plot(t + offset, rew, '.', ms=2, alpha=0.25, color=f'C{k}')
            ax1.plot(t + offset, rolling(rew, args.window), lw=1.8, color=f'C{k}', label=name)
            ax2.plot(t + offset, rolling(succ, args.window), lw=1.8, color=f'C{k}',
                     label=f'{name} (training, rolling {args.window} ep)')
            if ev is not None:
                ax2.plot(ev[0] + offset, ev[1], 'o--', ms=3, lw=1, color=f'C{k}', alpha=0.7,
                         label=f'{name} (greedy eval)')
            offset += t[-1] if len(t) else 0.0
    ax1.set_ylabel('episode reward')
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.set_ylabel('success rate')
    ax2.set_xlabel('environment timestep')
    ax2.set_ylim(-0.02, 1.02)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.suptitle(args.title)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
