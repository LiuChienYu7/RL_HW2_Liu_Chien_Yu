# HW2 – Quadrotor RL in ROS 2 / Gazebo — Task A: Precision Hover under Disturbance

Core task: **Task A**. The drone has to reach a random target position and heading and hold both under the
reference disturbance profile.
Algorithm: **Double + Dueling DQN** (Lecture 4) on a factored discrete action set.
The policy is first pre-trained in a Python re-implementation of the plugin, then fine-tuned in Gazebo.

## Environment

| Item | Version |
|---|---|
| ROS 2 | Iron (Docker image from the course repository, Ubuntu 22.04) |
| Simulator | Gazebo Classic 11 + `plugin_drone` (repository main branch, unchanged) |
| Python | 3.10 |
| Python packages | `requirements.txt` (torch 2.3.1, gymnasium 0.29.1, numpy 1.26.4, matplotlib 3.8.4) |
| Control mode | **normal mode** (velocity / yaw-rate commands, `posctrl = false`) |

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Disturbance values used for training and testing are in `part2/config/plugin_params.yaml`.
These are the reference profile: `motionSmallNoise 0.05`, `motionDriftNoise 0.10`, `motionDriftNoiseTime 5.0`.
Set the same values in `nsysu_drone_bringup/config/drone.yaml`, rebuild, and restart the simulator.

## Evaluation (command for the TAs)

Start the simulator first: headless, obstacle-free world.

```bash
ros2 launch nsysu_drone_bringup nsysu_drone_gazebo.launch.py use_gui:=false \
    world:=/opt/ros/$ROS_DISTRO/share/gazebo_ros/worlds/empty.world
```

Then, in a second shell, run from `part2/`:

```bash
cd part2
python test.py --model models/dqn_hover_final.pth --episodes 100 --seed 42
```

* Only the `--seed` value changes; nothing is hard-coded.
* The script does not launch the simulator and does not assume the drone has taken off.
* Every episode starts with the official reset procedure (`drone_interface.py: official_reset`):
  1. Publish a zero Twist.
  2. Publish land, then wait until `state == 0`.
  3. Call `/reset_world`.
  4. Wait 0.5 s to let the drone settle (an extra step before the core sequence, which the errata allows).
  5. Core sequence: `reset`, wait 0.5 s, `takeoff`, wait 1.0 s.
  6. Check that `state == 1`; if it does not, repeat the whole procedure.

  All waits are real elapsed time.
* 10 Hz control with exactly one `cmd_vel` per 0.1 s of elapsed time. Each episode runs the full 300 steps; only a failure ends it early.
* **Success:** within 0.3 m and 10° for each of the final 30 steps.
* **Failure:** |x| or |y| > 10 m, z > 6 m, z < 0.2 m, or roll/pitch > 60°.
* Targets: x, y ~ U[−3, 5] m, z ~ U[1, 3] m, heading ~ U[−180°, 180°), all drawn from `env.np_random`, which is seeded with `--seed`.
* The policy is greedy. `random`, NumPy, PyTorch and the environment are all seeded from `--seed`.
* Output: one line per episode, then the success rate and the mean episode reward.
* Add `--csv results.csv` for a per-episode table.

## Reproducing training

```bash
cd part2
# Stage 1 - surrogate pre-training (no ROS needed; 410k steps took ~32 min on 2 CPU cores)
python train.py --backend surrogate --timesteps 800000 --train-freq 2 --run-name pretrain --seed 0
#   (stopped with Ctrl+C at 410k steps; models/pretrain_best.pth = best greedy evaluation, at 400k steps)

# Stage 2 - Gazebo fine-tuning in real time (simulator running as above, reference profile)
python train.py --backend gazebo --init-model models/pretrain_best.pth --timesteps 100000 \
    --lr 1e-4 --eps-start 0.05 --eps-end 0.02 --eps-fraction 0.3 --teacher-start 0 \
    --learning-starts 3000 --checkpoint-freq 5000 --run-name finetune --seed 1
# Submitted model: models/dqn_hover_final.pth is a copy of the surrogate-trained models/pretrain_best.pth.
# The fine-tuned model (models/finetune_final.pth) tied with it on the standardized protocol
# (199/200 successes each over seeds 42 and 100), so we kept the pre-trained one (see report, section 5).

# Training curves
python plot_curves.py --runs logs/pretrain logs/finetune --out logs/training_curve.png
```

Interrupt with Ctrl+C at any time; a checkpoint and the replay buffer are saved.
To continue an interrupted run, pass `--resume models/<run>_latest.pth`.

Training tricks (all switchable from the command line):
* **n-step returns** (`--n-step 3`).
* **Hard target-network copies** (`--target-update 1000`).
* **Reward scaling** (`--reward-scale 0.1`).
* **Guided exploration with a bang-bang PD teacher.** `--teacher-start 0.5` sets the starting probability, which decays to 0 over the first 30 % of the run.
  The teacher only chooses exploratory actions; the evaluated policy is always the greedy Q policy.

Reward-hacking demonstration (report section 5, failure case 3). This deliberately removes the safeguards
(reward = -distance per step, no failure penalty, no teacher); the resulting policy learns to crash to end the episode:

```bash
python train.py --backend surrogate --reward-preset naive --timesteps 150000 --train-freq 2 \
    --teacher-start 0 --learning-starts 5000 --eval-freq 0 --run-name hack_naive --seed 3
python test.py --model models/hack_naive_final.pth --episodes 10 --seed 42   # simulator running
python make_report_figs.py        # writes logs/fig_yaw_drift.png and logs/fig_hacking.png
```

Bonus (a) ablation, plain DQN:

```bash
python train.py --backend surrogate --timesteps 800000 --train-freq 2 --no-double --no-dueling \
    --run-name ablation_plain_dqn --seed 0
```

## Files

```
part1/
  fly_straight.py      course P controller + CLI, official reset, Part 1 hold check, --trace
  run_baseline.py      automated baseline runs (Part 1 criterion + Task A criterion, same targets as test.py)
  plot_trace.py        figures for Part 1 / Appendix A
part2/
  drone_interface.py   ROS 2 bridge: real-time waits, official reset, odom velocity, 10 Hz ticks
  surrogate.py         Python re-implementation of plugin_drone (PID + disturbance) for pre-training
  drone_env.py         Gymnasium env for Task A (spaces, reward, termination, success)
  dqn.py               DQN / Double / Dueling (PyTorch)
  train.py             training (checkpointing, CSV logging, resume)
  test.py              deterministic evaluation (section 4.2 item 7)
  plot_curves.py       training-curve figure
  config/plugin_params.yaml
  models/              trained models (.pth)
  logs/                progress.csv / eval.csv / training_curve.png
```

## Design summary (details in the report)

* **Observation (17):** position error to the target in the world frame, velocity in the world frame (from `/odom`), sin/cos of the heading error, yaw rate, roll, pitch, previous action, and EMA estimates of the vertical-velocity and yaw-rate disturbance.
* **Action (Discrete 81):** {−1, 0, +1}⁴ over (vx, vy, vz, yaw rate) with speeds 0.5 m/s, 0.5 m/s, 0.3 m/s and 0.5 rad/s.
  - vx and vy are world-frame and are rotated into the heading frame before publishing, because the plugin reads `linear.x/y` in the heading frame.
  - Index 40 is "hold".
* **Reward:** positive proximity terms for position and heading, a bonus for every step inside the tolerance, progress shaping, velocity damping near the target, a small switching penalty, and −50 with termination on any failure.

  How each reward-hacking loophole is closed:
  1. Diving or crashing after the hold window: the episode never ends on success, and a crash ends all future positive reward and adds −50.
  2. Hovering far away to avoid action cost: there is no action-magnitude penalty, and the proximity reward dominates.
  3. Leaving the arena to end the episode: simply holding still earns at least 0 per step, so ending the episode early only loses reward and adds −50.
