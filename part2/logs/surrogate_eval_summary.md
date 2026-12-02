# Offline evaluation in the surrogate simulator (NOT the official protocol)

100 greedy episodes per cell, seed 42 targets, Task A success criterion
(final 30 steps within 0.3 m and 10 deg, full 300-step episodes).
ref = reference profile (small 0.05, drift 0.10, 5 s); rand = per-episode domain
randomisation (noise 0-2x, gains +-15 %, thrust bias, latency); 0.5x / 2x = both
noise amplitudes scaled, drift time 5 s.

| Model | steps | ref | rand | 0.5x | 2x |
|---|---|---|---|---|---|
| Double+Dueling DQN, best (pretrain_best.pth) | 400k | 99 % | 92 % | 100 % | 98 % |
| Double+Dueling DQN, last checkpoint | 410k | 99 % | 82 % | 95 % | 97 % |
| Plain DQN, best (ablation_plain_dqn_best.pth) | 350k | 97 % | 82 % | 98 % | 99 % |
| Plain DQN, last checkpoint | 414k | 98 % | 86 % | 99 % | 92 % |
| fly_straight.py P controller (run_baseline.py) | - | 2 % (position-only 99 %) | | | |

Greedy-evaluation curve during training (30 episodes every 25k steps, see eval.csv):
plain DQN first reached 100 % at 175k steps, Double+Dueling at 275k steps, but plain DQN
oscillated afterwards (63 % at 400k) while Double+Dueling stayed at 97-100 % from 275k to 400k.
Single seed -> treat the ablation as indicative only.
The baseline fails Task A almost always because fly_straight.py never commands yaw
(heading drifts with the yaw-rate disturbance) -- its position hold is fine in the surrogate.
