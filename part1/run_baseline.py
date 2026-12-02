#!/usr/bin/env python3
"""
run_baseline.py -- automate the Part 1 classical baseline (and re-score it for Task A).

For each run:
  1. sample a target   x, y ~ U[-3, 5] m, z ~ U[1, 3] m   and a heading ~ U[-180, 180) deg
     (same generator and order as drone_env.TaskAHoverEnv, so --seed s gives the SAME
     targets as `test.py --seed s`)
  2. official reset procedure (HW2 Rev. 2, 4.2 item 8)
  3. fly with the unchanged fly_straight.py P controller for 30 s (300 steps, 10 Hz)
  4. score it with
       * Part 1 criterion : within 0.3 m for ANY 3 consecutive seconds within 30 s
       * Task A criterion : within 0.3 m AND 10 deg for the FINAL 30 steps, no failure
         (failure = |x|,|y| > 10, z > 6, z < 0.2, roll/pitch > 60 deg)
       * Task A position-only (same, ignoring heading) -- extra diagnostic, because
         fly_straight.py never commands yaw

Part 1 deliverable (reference disturbance profile enabled in drone.yaml):
    python3 run_baseline.py --runs 20 --seed 42 --out baseline_results.csv --trace-dir traces
Comparison with the RL agent under the SAME protocol (section 4.4):
    python3 run_baseline.py --runs 100 --seed 42 --out baseline_taskA_seed42.csv
Bonus (b): repeat with drone.yaml scaled 0.5x / 1x / 2x and pass --profile 0.5x etc.
"""

import argparse
import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'part2'))

from drone_interface import wrap_angle                      # noqa: E402
from drone_env import (TARGET_LOW, TARGET_HIGH, POS_TOL, YAW_TOL, HOLD_STEPS, MAX_STEPS,
                       XY_LIMIT, Z_MIN, Z_MAX, ATT_LIMIT)       # noqa: E402
from fly_straight import p_control                          # noqa: E402


def failure_of(snap, armed):
    x, y, z = snap.pos
    if abs(x) > XY_LIMIT or abs(y) > XY_LIMIT:
        return 'out_of_bounds_xy'
    if z > Z_MAX:
        return 'out_of_bounds_z_high'
    if armed and z < Z_MIN:
        return 'out_of_bounds_z_low'
    if abs(snap.roll) > ATT_LIMIT or abs(snap.pitch) > ATT_LIMIT:
        return 'loss_of_attitude'
    return None


def run_one(drone, target, target_yaw, args, trace_path=None):
    snap = drone.official_reset()
    yaw0 = snap.yaw
    armed = snap.pos[2] >= Z_MIN
    streak = 0
    hold_start = hold_done = None
    failure = None
    dists, psis, zerr = [], [], []
    rows = []
    for step in range(1, MAX_STEPS + 1):
        err = target - snap.pos
        cmd, _ = p_control(err, args.kp, args.max_speed, args.tolerance)
        if args.yaw_compensate:   # diagnostic only: rotate world command into the heading frame
            c, s = math.cos(snap.yaw), math.sin(snap.yaw)
            cmd = (c * cmd[0] + s * cmd[1], -s * cmd[0] + c * cmd[1], cmd[2])
        snap = drone.step_command(cmd[0], cmd[1], cmd[2], 0.0)
        armed = armed or snap.pos[2] >= Z_MIN
        d = float(np.linalg.norm(target - snap.pos))
        psi = abs(wrap_angle(target_yaw - snap.yaw))
        dists.append(d)
        psis.append(psi)
        zerr.append(float(target[2] - snap.pos[2]))
        streak = streak + 1 if d < POS_TOL else 0
        if streak >= HOLD_STEPS and hold_done is None:
            hold_done = step * drone.control_dt
            hold_start = hold_done - HOLD_STEPS * drone.control_dt
        if failure is None:
            failure = failure_of(snap, armed)
        if trace_path:
            rows.append([round(step * drone.control_dt, 2), *np.round(snap.pos, 4),
                         round(math.degrees(snap.yaw), 2), *np.round(snap.vel, 4),
                         *np.round(cmd, 4), round(d, 4)])
    if trace_path:
        with open(trace_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t', 'x', 'y', 'z', 'yaw_deg', 'vx', 'vy', 'vz', 'cmd_x', 'cmd_y', 'cmd_z', 'dist'])
            w.writerows(rows)

    last_d = np.array(dists[-HOLD_STEPS:])
    last_psi = np.array(psis[-HOLD_STEPS:])
    pos_ok = bool((last_d < POS_TOL).all())
    task_a = failure is None and pos_ok and bool((last_psi < YAW_TOL).all())
    return dict(
        part1_success=int(hold_done is not None),
        time_to_hold_start=hold_start, time_to_hold_done=hold_done,
        taskA_success=int(task_a), taskA_pos_only_success=int(failure is None and pos_ok),
        failure=failure or '', min_dist=min(dists), final_dist=dists[-1],
        final_heading_err_deg=math.degrees(psis[-1]),
        yaw_drift_deg=math.degrees(wrap_angle(snap.yaw - yaw0)),
        mean_abs_z_err_last10s=float(np.mean(np.abs(zerr[-100:]))),
    )


def main():
    ap = argparse.ArgumentParser(description='Automated fly_straight.py baseline runs')
    ap.add_argument('--runs', type=int, default=20)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--kp', type=float, default=0.5)
    ap.add_argument('--max-speed', type=float, default=1.0)
    ap.add_argument('--tolerance', type=float, default=0.2)
    ap.add_argument('--out', default='baseline_results.csv')
    ap.add_argument('--trace-dir', default=None, help='save a per-step CSV for every run')
    ap.add_argument('--profile', default='1x', help='label of the disturbance profile in drone.yaml')
    ap.add_argument('--yaw-compensate', action='store_true',
                    help='diagnostic variant: rotate commands into the heading frame')
    ap.add_argument('--backend', choices=['gazebo', 'surrogate'], default='gazebo')
    args = ap.parse_args()

    if args.backend == 'gazebo':
        from drone_interface import GazeboDroneInterface
        drone = GazeboDroneInterface(node_name='run_baseline')
    else:
        from surrogate import SurrogateDrone
        drone = SurrogateDrone(seed=args.seed, randomize=False)

    rng = np.random.default_rng(args.seed)      # same generator/order as the Gym env
    if args.trace_dir:
        os.makedirs(args.trace_dir, exist_ok=True)

    fields = ['run', 'profile', 'target_x', 'target_y', 'target_z', 'target_yaw_deg',
              'part1_success', 'time_to_hold_start', 'time_to_hold_done',
              'taskA_success', 'taskA_pos_only_success', 'failure', 'min_dist', 'final_dist',
              'final_heading_err_deg', 'yaw_drift_deg', 'mean_abs_z_err_last10s']
    results = []
    try:
        with open(args.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for i in range(1, args.runs + 1):
                target = rng.uniform(TARGET_LOW, TARGET_HIGH)
                target_yaw = rng.uniform(-math.pi, math.pi)
                tp = os.path.join(args.trace_dir, f'run_{i:03d}.csv') if args.trace_dir else None
                r = run_one(drone, target, target_yaw, args, tp)
                row = dict(run=i, profile=args.profile,
                           target_x=round(target[0], 3), target_y=round(target[1], 3),
                           target_z=round(target[2], 3),
                           target_yaw_deg=round(math.degrees(target_yaw), 2), **r)
                for k, v in row.items():
                    if isinstance(v, float):
                        row[k] = round(v, 3)
                w.writerow(row)
                f.flush()
                results.append(row)
                print(f'run {i:3d} target=({target[0]:5.2f},{target[1]:5.2f},{target[2]:4.2f}) '
                      f'Part1={"OK  " if r["part1_success"] else "FAIL"} '
                      f'hold@{"%.1fs" % r["time_to_hold_done"] if r["time_to_hold_done"] else "-"} '
                      f'TaskA={"OK" if r["taskA_success"] else "FAIL"} '
                      f'(pos-only {"OK" if r["taskA_pos_only_success"] else "FAIL"}) '
                      f'final_d={r["final_dist"]:.2f} yaw_drift={r["yaw_drift_deg"]:.1f}deg '
                      f'{r["failure"]}', flush=True)
    finally:
        drone.close()

    n = len(results)
    if n:
        p1 = sum(r['part1_success'] for r in results)
        ta = sum(r['taskA_success'] for r in results)
        tp = sum(r['taskA_pos_only_success'] for r in results)
        print('=' * 72)
        print(f'Profile {args.profile}, seed {args.seed}, {n} runs')
        print(f'Part 1 criterion (any 3 s within 0.3 m) : {p1}/{n} = {100 * p1 / n:.1f} %')
        print(f'Task A criterion (final 3 s, 0.3 m+10deg): {ta}/{n} = {100 * ta / n:.1f} %')
        print(f'Task A position-only                     : {tp}/{n} = {100 * tp / n:.1f} %')
        print(f'Results written to {args.out}')


if __name__ == '__main__':
    main()
