#!/usr/bin/env python3
"""
test.py -- deterministic evaluation for HW2 Task A (Precision Hover under Disturbance).

    python test.py --model models/dqn_hover_final.pth --episodes 100 --seed 42

Protocol (HW2 Rev. 2, section 4.3 + errata):
  * the TAs start the simulator BEFORE this script (headless, obstacle-free world);
    this script never launches it and does not assume the drone has taken off
  * every episode starts with the official reset procedure (drone_interface.py)
  * 10 Hz, exactly one cmd_vel per 0.1 s of elapsed time
  * 300 steps per episode; only a failure ends an episode early
  * success = within 0.3 m and 10 deg for each of the final 30 steps
  * targets x, y ~ U[-3, 5] m, z ~ U[1, 3] m, heading ~ U[-180, 180) deg
  * greedy policy, no exploration noise

Determinism: for a given --seed the target/heading sequence, the policy, the
seeds of Python `random`, NumPy, PyTorch and the environment, the number of
episodes and the episode length are fixed.  Success rates can still differ
between runs because the plugin's disturbance is not seeded.
"""

import argparse
import csv
import math
import os
import random
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dqn import DQNAgent                  # noqa: E402
from drone_env import TaskAHoverEnv       # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description='Deterministic evaluation of a Task A DQN model')
    p.add_argument('--model', required=True, help='path to the .pth model')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--csv', default=None, help='optional per-episode CSV output')
    p.add_argument('--backend', choices=['gazebo', 'surrogate'], default='gazebo',
                   help='gazebo (official protocol, default) or surrogate (offline sanity check)')
    return p.parse_args()


def main():
    args = parse_args()

    # ---- seed every RNG we use --------------------------------------------
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    agent, extra = DQNAgent.load(args.model, device='cpu')
    agent.q.eval()

    if args.backend == 'gazebo':
        from drone_interface import GazeboDroneInterface
        backend = GazeboDroneInterface(node_name='hw2_test')
    else:
        from surrogate import SurrogateDrone
        backend = SurrogateDrone(seed=args.seed, randomize=False)
    env = TaskAHoverEnv(backend)

    print('=' * 72)
    print(f'Task A evaluation | model={args.model} | episodes={args.episodes} | '
          f'seed={args.seed} | backend={args.backend}')
    print('=' * 72)

    writer, fcsv = None, None
    if args.csv:
        fcsv = open(args.csv, 'w', newline='')
        writer = csv.writer(fcsv)
        writer.writerow(['episode', 'target_x', 'target_y', 'target_z', 'target_yaw_deg',
                         'success', 'reward', 'steps', 'failure', 'final_dist',
                         'final_heading_err_deg', 'tol_streak'])

    successes, rewards = [], []
    try:
        for ep in range(args.episodes):
            # Seed the environment once; the following targets come from env.np_random.
            obs, info0 = env.reset(seed=args.seed if ep == 0 else None)
            ep_ret, done = 0.0, False
            while not done:
                action = agent.greedy(obs)
                obs, r, term, trunc, info = env.step(action)
                ep_ret += r
                done = term or trunc
            successes.append(int(info['success']))
            rewards.append(ep_ret)
            tgt = info0['target']
            print(f'ep {ep + 1:3d}/{args.episodes} target=({tgt[0]:5.2f},{tgt[1]:5.2f},{tgt[2]:4.2f}) '
                  f'yaw={math.degrees(info0["target_yaw"]):7.1f} | '
                  f'{"SUCCESS" if info["success"] else "fail   "} R={ep_ret:8.2f} '
                  f'steps={info["steps"]:3d} d={info["distance"]:.3f} m '
                  f'psi={info["heading_err_deg"]:5.1f} deg'
                  + (f' [{info["failure"]}]' if info['failure'] else ''), flush=True)
            if writer:
                writer.writerow([ep + 1, *np.round(tgt, 3), round(math.degrees(info0['target_yaw']), 2),
                                 int(info['success']), round(ep_ret, 3), info['steps'],
                                 info['failure'] or '', round(info['distance'], 4),
                                 round(info['heading_err_deg'], 3), info['tol_streak']])
                fcsv.flush()
    finally:
        env.close()
        backend.close()
        if fcsv:
            fcsv.close()

    n = len(successes)
    if n:
        print('=' * 72)
        print(f'Episodes evaluated : {n}')
        print(f'Success rate       : {100.0 * np.mean(successes):.1f} %  ({sum(successes)}/{n})')
        print(f'Mean episode reward: {np.mean(rewards):.2f}  (std {np.std(rewards):.2f})')
        if getattr(backend, 'n_ticks', 0):
            print(f'Control ticks      : {backend.n_ticks}, late ticks (>5 ms): {backend.overruns}')
        print('=' * 72)


if __name__ == '__main__':
    main()
