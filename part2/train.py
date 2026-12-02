#!/usr/bin/env python3
"""
train.py -- train a (Double / Dueling) DQN agent on HW2 Task A.

Two-stage recipe used for the submitted model
---------------------------------------------
Stage 1  pre-train in the surrogate simulator (minutes, no ROS needed):
    python train.py --backend surrogate --timesteps 1000000 --run-name pretrain --seed 0

Stage 2  fine-tune in Gazebo, real time, reference disturbance profile
         (start the simulator first, headless, obstacle-free world):
    python train.py --backend gazebo --init-model models/pretrain_final.pth \
        --timesteps 150000 --eps-start 0.10 --eps-end 0.02 --eps-fraction 0.3 \
        --learning-starts 3000 --run-name finetune --seed 1

Training from scratch in Gazebo also works (--backend gazebo without
--init-model) but needs far more wall-clock time.

Every run writes
    logs/<run>/progress.csv   one row per episode (reward, success, ...)
    logs/<run>/eval.csv       periodic greedy evaluation (surrogate only)
    logs/<run>/config.json    all arguments
    models/<run>_latest.pth   checkpoint (+ replay buffer .npz) every --checkpoint-freq steps
    models/<run>_final.pth    final model
Interrupt with Ctrl+C at any time: a checkpoint is written and the run can be
continued with --resume models/<run>_latest.pth.
"""

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import deque

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dqn import DQNAgent                       # noqa: E402
from drone_env import TaskAHoverEnv            # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--backend', choices=['surrogate', 'gazebo'], default='surrogate')
    p.add_argument('--timesteps', type=int, default=1_000_000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--run-name', default=None)
    p.add_argument('--log-dir', default=os.path.join(HERE, 'logs'))
    p.add_argument('--save-dir', default=os.path.join(HERE, 'models'))
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--threads', type=int, default=0, help='torch CPU threads (0 = torch default)')
    # initialisation
    p.add_argument('--init-model', default=None, help='start from these weights (fine-tuning)')
    p.add_argument('--resume', default=None, help='continue a run from a *_latest.pth checkpoint')
    # DQN
    p.add_argument('--no-double', action='store_true', help='plain DQN target (ablation)')
    p.add_argument('--no-dueling', action='store_true', help='plain Q head (ablation)')
    p.add_argument('--hidden', type=int, nargs='+', default=[256, 256])
    p.add_argument('--gamma', type=float, default=0.98)
    p.add_argument('--lr', type=float, default=2.5e-4)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--buffer-size', type=int, default=300_000)
    p.add_argument('--tau', type=float, default=0.0, help='>0: Polyak update instead of hard copies')
    p.add_argument('--target-update', type=int, default=1000, help='hard target copy every N updates')
    p.add_argument('--reward-scale', type=float, default=0.1,
                   help='rewards are multiplied by this before entering the replay buffer')
    p.add_argument('--learning-starts', type=int, default=10_000)
    p.add_argument('--train-freq', type=int, default=1)
    p.add_argument('--gradient-steps', type=int, default=1)
    p.add_argument('--eps-start', type=float, default=1.0)
    p.add_argument('--eps-end', type=float, default=0.03)
    p.add_argument('--eps-fraction', type=float, default=0.25,
                   help='fraction of --timesteps over which epsilon decays linearly')
    p.add_argument('--n-step', type=int, default=3, help='n-step return length')
    p.add_argument('--teacher-start', type=float, default=0.5,
                   help='initial probability of taking the PD teacher action (guided exploration)')
    p.add_argument('--teacher-fraction', type=float, default=0.3,
                   help='fraction of --timesteps over which the teacher probability decays to 0')
    # logging
    p.add_argument('--checkpoint-freq', type=int, default=20_000)
    p.add_argument('--eval-freq', type=int, default=50_000, help='surrogate only; 0 disables')
    p.add_argument('--eval-episodes', type=int, default=30)
    p.add_argument('--reward-preset', choices=['default', 'naive'], default='default',
                   help="'naive' = deliberately flawed reward for the reward-hacking demonstration")
    # surrogate options
    p.add_argument('--no-randomize', action='store_true', help='disable domain randomisation')
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_backend(kind, seed, randomize=True):
    if kind == 'surrogate':
        from surrogate import SurrogateDrone
        return SurrogateDrone(seed=seed, randomize=randomize)
    from drone_interface import GazeboDroneInterface
    return GazeboDroneInterface()


def greedy_eval(agent, episodes, seed):
    """Greedy evaluation on the NON-randomised surrogate with the reference profile."""
    from surrogate import SurrogateDrone
    env = TaskAHoverEnv(SurrogateDrone(seed=seed + 12345, randomize=False))
    succ, rets = 0, []
    obs, _ = env.reset(seed=seed + 999)
    for _ in range(episodes):
        ret, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(agent.greedy(obs))
            ret += r
            done = term or trunc
        succ += int(info['success'])
        rets.append(ret)
        obs, _ = env.reset()
    return succ / episodes, float(np.mean(rets))


def main():
    args = parse_args()
    set_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    run = args.run_name or f'dqn_{args.backend}_{time.strftime("%m%d_%H%M")}'
    log_dir = os.path.join(args.log_dir, run)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)
    with open(os.path.join(log_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    backend = make_backend(args.backend, args.seed + 1, randomize=not args.no_randomize)
    if args.reward_preset == 'naive':
        from drone_env import NAIVE_REWARD
        env = TaskAHoverEnv(backend, reward_cfg=NAIVE_REWARD)
    else:
        env = TaskAHoverEnv(backend)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    start_t, episode = 0, 0
    if args.resume:
        agent, extra = DQNAgent.load(args.resume, device=args.device)
        start_t, episode = extra.get('timestep', 0), extra.get('episode', 0)
        buf = args.resume.replace('.pth', '.buffer.npz')
        if os.path.exists(buf):
            agent.buffer.load_state_dict(dict(np.load(buf)))
        print(f'Resumed {args.resume} at t={start_t} (buffer {agent.buffer.size})')
    else:
        agent = DQNAgent(obs_dim, n_actions, hidden=args.hidden, dueling=not args.no_dueling,
                         double=not args.no_double, gamma=args.gamma, lr=args.lr,
                         batch_size=args.batch_size, buffer_size=args.buffer_size, tau=args.tau,
                         target_update=args.target_update, device=args.device, seed=args.seed)
        if args.init_model:
            src, _ = DQNAgent.load(args.init_model, device=args.device)
            agent.q.load_state_dict(src.q.state_dict())
            agent.q_target.load_state_dict(src.q.state_dict())
            print(f'Initialised weights from {args.init_model}')

    def epsilon(t):
        span = max(1, int(args.eps_fraction * args.timesteps))
        frac = min(1.0, t / span)
        return args.eps_start + frac * (args.eps_end - args.eps_start)

    def teacher_prob(t):
        span = max(1, int(args.teacher_fraction * args.timesteps))
        return max(0.0, args.teacher_start * (1.0 - t / span))

    gamma = agent.cfg['gamma']
    nq = deque()   # pending transitions for n-step returns

    def push_nstep(flush_terminated=None):
        """Write the oldest pending transition as an n-step transition (all of them when flushing)."""
        while nq and (len(nq) >= args.n_step or flush_terminated is not None):
            R, disc = 0.0, 1.0
            for (_, _, r_k, _, _) in nq:
                R += disc * r_k
                disc *= gamma
            o0, a0 = nq[0][0], nq[0][1]
            o_last, term_last = nq[-1][3], nq[-1][4]
            agent.buffer.add(o0, a0, R, o_last, 0.0 if term_last else disc)
            nq.popleft()
            if flush_terminated is None:
                break

    prog_path = os.path.join(log_dir, 'progress.csv')
    new_file = not os.path.exists(prog_path)
    prog_f = open(prog_path, 'a', newline='')
    prog = csv.writer(prog_f)
    if new_file:
        prog.writerow(['timestep', 'episode', 'ep_reward', 'ep_len', 'success', 'failure',
                       'final_dist', 'final_heading_err_deg', 'tol_streak', 'epsilon',
                       'loss', 'mean_q', 'wall_time'])
    eval_path = os.path.join(log_dir, 'eval.csv')
    if not os.path.exists(eval_path):
        with open(eval_path, 'w', newline='') as f:
            csv.writer(f).writerow(['timestep', 'success_rate', 'mean_reward'])

    latest = os.path.join(args.save_dir, f'{run}_latest.pth')
    best_path = os.path.join(args.save_dir, f'{run}_best.pth')
    best_sr = -1.0

    def checkpoint(t, with_buffer):
        agent.save(latest, extra=dict(timestep=t, episode=episode, run=run))
        if with_buffer:
            np.savez(latest.replace('.pth', '.buffer.npz'), **agent.buffer.state_dict())

    t0 = time.time()
    obs, _ = env.reset(seed=args.seed)
    ep_ret, ep_len, loss, mean_q = 0.0, 0, float('nan'), float('nan')
    recent = []
    t = start_t
    try:
        while t < args.timesteps:
            eps = epsilon(t)
            if agent.py_rng.random() < teacher_prob(t):
                a = env.teacher_action()
            else:
                a = agent.act(obs, eps)
            obs2, r, term, trunc, info = env.step(a)
            nq.append((obs, a, r * args.reward_scale, obs2, term))
            if term or trunc:
                push_nstep(flush_terminated=term)
            else:
                push_nstep()
            obs = obs2
            ep_ret += r
            ep_len += 1
            t += 1

            if t >= args.learning_starts and t % args.train_freq == 0:
                for _ in range(args.gradient_steps):
                    loss, mean_q = agent.update()

            if term or trunc:
                episode += 1
                recent.append(int(info['success']))
                recent = recent[-50:]
                prog.writerow([t, episode, round(ep_ret, 3), ep_len, int(info['success']),
                               info['failure'] or '', round(info['distance'], 3),
                               round(info['heading_err_deg'], 2), info['tol_streak'],
                               round(eps, 4), round(loss, 5) if not math.isnan(loss) else '',
                               round(mean_q, 3) if not math.isnan(mean_q) else '',
                               round(time.time() - t0, 1)])
                prog_f.flush()
                if episode % 10 == 0:
                    print(f'[{run}] t={t:>8d} ep={episode:>5d} R={ep_ret:8.1f} '
                          f'succ(last50)={np.mean(recent):.2f} d={info["distance"]:.2f} '
                          f'psi={info["heading_err_deg"]:.1f} eps={eps:.3f} '
                          f'fail={info["failure"]} {time.time() - t0:.0f}s', flush=True)
                ep_ret, ep_len = 0.0, 0
                obs, _ = env.reset()

            if t % args.checkpoint_freq == 0:
                checkpoint(t, with_buffer=args.backend == 'gazebo')

            if args.backend == 'surrogate' and args.eval_freq and t % args.eval_freq == 0:
                sr, mr = greedy_eval(agent, args.eval_episodes, args.seed)
                with open(eval_path, 'a', newline='') as f:
                    csv.writer(f).writerow([t, sr, round(mr, 2)])
                print(f'[{run}] EVAL t={t} success={sr:.2f} mean_reward={mr:.1f}', flush=True)
                if sr >= best_sr:
                    best_sr = sr
                    agent.save(best_path, extra=dict(timestep=t, eval_success=sr, run=run))
    except KeyboardInterrupt:
        print('Interrupted -- saving checkpoint.')
    finally:
        checkpoint(t, with_buffer=True)
        final = os.path.join(args.save_dir, f'{run}_final.pth')
        agent.save(final, extra=dict(timestep=t, episode=episode, run=run))
        prog_f.close()
        env.close()
        backend.close()
        print(f'Saved {final} (t={t}, {time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
