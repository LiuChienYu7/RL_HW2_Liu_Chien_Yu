#!/usr/bin/env python3
"""
drone_env.py
------------
Gymnasium environment for HW2 Task A - Precision Hover under Disturbance.

Task (HW2 Rev. 2 + errata, section 4.1):
  * target position uniform in x, y in [-3, 5] m, z in [1, 3] m
  * target heading uniform in [-180, 180) deg
  * every episode starts with the official reset procedure (spawn point)
  * horizon 300 steps at 10 Hz (30 s); success ends nothing early
  * success: within 0.3 m AND 10 deg for each of the final 30 steps
  * failure (terminates): |x| or |y| > 10 m, z > 6 m, z < 0.2 m, |roll| or |pitch| > 60 deg

The environment is backend-agnostic: `backend` is either
drone_interface.GazeboDroneInterface (real protocol) or
surrogate.SurrogateDrone (fast pre-training).  Both expose
official_reset() -> DroneSnapshot and step_command(vx_h, vy_h, vz, wz) -> DroneSnapshot.

--------------------------------------------------------------------------
Action space: Discrete(81) = {-1, 0, +1}^4 over (vx, vy, vz, yaw_rate)
--------------------------------------------------------------------------
  vx, vy  : +-0.5 m/s in the WORLD frame (rotated here into the heading frame,
            because the plugin interprets linear.x/y in the heading frame)
  vz      : +-0.3 m/s
  yaw rate: +-0.5 rad/s
  index 40 = (0, 0, 0, 0) = hold.
Why not the 7-action reference set?  Task A has to reject the drift on the
vertical-velocity AND the yaw-rate channel at the same time while also moving
laterally.  With one axis per action the agent can correct only one channel per
0.1 s step.  The factored product set lets it command every axis at once while
keeping the reference speed (0.5 m/s) for horizontal motion.

--------------------------------------------------------------------------
Observation (17 floats, all goal-relative or body quantities, scaled ~[-1, 1])
--------------------------------------------------------------------------
  0-2   position error (target - pos), world frame, / 5 m
  3-5   velocity, world frame (from /odom), / 2 m/s
  6-7   sin, cos of heading error (target_yaw - yaw)
  8     yaw rate / 1.5 rad/s
  9-10  roll, pitch / 0.5 rad
  11-14 previous action (unit commands in {-1, 0, 1})
  15    vertical disturbance estimate: EMA(vz - vz_cmd_prev) / 0.3
  16    yaw-rate disturbance estimate: EMA(wz - wz_cmd_prev) / 0.3
Features 15-16 act like the integral term the plugin's P/PD loops lack: they
let the policy see a persistent drift and bias its commands against it.
"""

import itertools
import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from drone_interface import wrap_angle

# ---------------------------------------------------------------- task constants
TARGET_LOW = np.array([-3.0, -3.0, 1.0])
TARGET_HIGH = np.array([5.0, 5.0, 3.0])
POS_TOL = 0.3                      # m
YAW_TOL = math.radians(10.0)       # rad
HOLD_STEPS = 30                    # final 3 s
MAX_STEPS = 300                    # 30 s at 10 Hz
XY_LIMIT, Z_MIN, Z_MAX = 10.0, 0.2, 6.0
ATT_LIMIT = math.radians(60.0)

ACTIONS = np.array(list(itertools.product([-1, 0, 1], repeat=4)), dtype=np.float32)
HOLD_ACTION = int(np.where((ACTIONS == 0).all(axis=1))[0][0])   # = 40

DEFAULT_REWARD = dict(
    w_pos=1.0, pos_scale=0.5,      # w_pos * exp(-d / pos_scale)
    w_yaw=0.5, yaw_scale=0.35,     # w_yaw * exp(-|psi| / yaw_scale)
    w_in_tol=1.0,                  # bonus for every step inside 0.3 m and 10 deg
    w_progress=2.0,                # w * (d_prev - d)            (shaping)
    w_yaw_progress=0.5,            # w * (|psi_prev| - |psi|)    (shaping)
    w_vel=0.2, vel_radius=0.5,     # -w * |v| when d < vel_radius (damp near target)
    w_switch=0.02,                 # -w when the action changes (anti-chattering)
    fail_penalty=50.0,             # terminal penalty for any failure
    w_dist_cost=0.0,               # -w * d per step; 0 in the real reward (only used by NAIVE_REWARD)
)

# Deliberately flawed reward, used ONLY for the reward-hacking demonstration (train.py
# --reward-preset naive): every step costs -distance and failure is free, so leaving the
# arena (which ends the episode) is the highest-return policy.
NAIVE_REWARD = dict(
    w_pos=0.0, w_yaw=0.0, w_in_tol=0.0, w_progress=0.0, w_yaw_progress=0.0,
    w_vel=0.0, w_switch=0.0, fail_penalty=0.0, w_dist_cost=1.0,
)


class TaskAHoverEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, backend, xy_speed=0.5, z_speed=0.3, yaw_speed=0.5,
                 max_steps=MAX_STEPS, reward_cfg=None, ema_alpha=0.1):
        super().__init__()
        self.backend = backend
        self.speeds = np.array([xy_speed, xy_speed, z_speed, yaw_speed], dtype=np.float64)
        self.max_steps = int(max_steps)
        self.rw = dict(DEFAULT_REWARD)
        if reward_cfg:
            self.rw.update(reward_cfg)
        self.ema_alpha = ema_alpha

        self.action_space = spaces.Discrete(len(ACTIONS))
        high = np.array([4.0] * 3 + [3.0] * 3 + [1.0, 1.0] + [2.0] + [3.0, 3.0]
                        + [1.0] * 4 + [3.0, 3.0], dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        self.target = np.zeros(3)
        self.target_yaw = 0.0
        self.snap = None

    # ------------------------------------------------------------------ helpers
    def _errors(self, snap):
        e = self.target - snap.pos
        psi = wrap_angle(self.target_yaw - snap.yaw)
        return e, float(np.linalg.norm(e)), psi

    def _obs(self, snap):
        e, _, psi = self._errors(snap)
        o = np.concatenate([
            e / 5.0,
            snap.vel / 2.0,
            [math.sin(psi), math.cos(psi)],
            [snap.yaw_rate / 1.5],
            [snap.roll / 0.5, snap.pitch / 0.5],
            self.prev_action,
            [self.dist_z / 0.3, self.dist_yaw / 0.3],
        ]).astype(np.float32)
        return np.clip(o, self.observation_space.low, self.observation_space.high)

    def _failure(self, snap):
        x, y, z = snap.pos
        if z >= Z_MIN:
            self.floor_armed = True
        if abs(x) > XY_LIMIT or abs(y) > XY_LIMIT:
            return 'out_of_bounds_xy'
        if z > Z_MAX:
            return 'out_of_bounds_z_high'
        if self.floor_armed and z < Z_MIN:
            return 'out_of_bounds_z_low'
        if abs(snap.roll) > ATT_LIMIT or abs(snap.pitch) > ATT_LIMIT:
            return 'loss_of_attitude'
        return None

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        # All task randomness comes from self.np_random (seeded by reset(seed=...)).
        target = self.np_random.uniform(TARGET_LOW, TARGET_HIGH)
        target_yaw = self.np_random.uniform(-math.pi, math.pi)
        self.target = np.asarray(options.get('target', target), dtype=np.float64)
        self.target_yaw = float(options.get('target_yaw', target_yaw))

        self.snap = self.backend.official_reset()
        self.steps = 0
        self.prev_action = np.zeros(4, dtype=np.float32)
        self.prev_idx = HOLD_ACTION
        self.dist_z = 0.0
        self.dist_yaw = 0.0
        self.floor_armed = False
        self.tol_streak = 0
        _, self.d_prev, psi = self._errors(self.snap)
        self.psi_prev = abs(psi)
        self._failure(self.snap)   # arms the floor if already above 0.2 m
        info = dict(target=self.target.copy(), target_yaw=self.target_yaw,
                    start_pos=self.snap.pos.copy())
        return self._obs(self.snap), info

    def action_to_command(self, action_idx, yaw):
        """Unit action -> (vx_h, vy_h, vz, wz) for the plugin (heading frame)."""
        u = ACTIONS[int(action_idx)]
        vxw, vyw, vz, wz = u * self.speeds
        c, s = math.cos(yaw), math.sin(yaw)
        return c * vxw + s * vyw, -s * vxw + c * vyw, vz, wz

    def step(self, action):
        a = int(action)
        cmd = self.action_to_command(a, self.snap.yaw)
        snap = self.backend.step_command(*cmd)
        self.snap = snap
        self.steps += 1

        # disturbance observer (EMA of measured minus commanded rate)
        al = self.ema_alpha
        self.dist_z = (1 - al) * self.dist_z + al * (snap.vel[2] - cmd[2])
        self.dist_yaw = (1 - al) * self.dist_yaw + al * (snap.yaw_rate - cmd[3])

        e, d, psi = self._errors(snap)
        apsi = abs(psi)
        in_tol = (d < POS_TOL) and (apsi < YAW_TOL)
        self.tol_streak = self.tol_streak + 1 if in_tol else 0

        fail = self._failure(snap)
        rw = self.rw
        terms = {}
        if fail is not None:
            reward = -rw['fail_penalty']
            terms['fail'] = reward
        else:
            terms['pos'] = rw['w_pos'] * math.exp(-d / rw['pos_scale'])
            terms['yaw'] = rw['w_yaw'] * math.exp(-apsi / rw['yaw_scale'])
            terms['in_tol'] = rw['w_in_tol'] * float(in_tol)
            terms['progress'] = rw['w_progress'] * (self.d_prev - d)
            terms['yaw_progress'] = rw['w_yaw_progress'] * (self.psi_prev - apsi)
            terms['vel'] = -rw['w_vel'] * float(np.linalg.norm(snap.vel)) * float(d < rw['vel_radius'])
            terms['switch'] = -rw['w_switch'] * float(a != self.prev_idx)
            terms['dist_cost'] = -rw['w_dist_cost'] * d
            reward = float(sum(terms.values()))

        self.d_prev, self.psi_prev = d, apsi
        self.prev_action = ACTIONS[a].copy()
        self.prev_idx = a

        terminated = fail is not None
        truncated = (not terminated) and self.steps >= self.max_steps
        success = bool(truncated and self.tol_streak >= HOLD_STEPS)
        info = dict(distance=d, heading_err_deg=math.degrees(apsi), in_tol=in_tol,
                    failure=fail, success=success, steps=self.steps, reward_terms=terms,
                    tol_streak=self.tol_streak)
        return self._obs(snap), reward, terminated, truncated, info

    def teacher_action(self, kp=1.0, kd=0.6, kpsi=1.0, kdpsi=0.8, deadband=0.08, yaw_deadband=0.05):
        """
        Bang-bang PD rule on the same 81-action set, used ONLY as an exploration
        teacher during early training (guided exploration, cf. DQfD, Hester et
        al. 2018).  The evaluated policy is always the greedy DQN policy.
        """
        s = self.snap
        u = kp * (self.target - s.pos) - kd * s.vel
        w = kpsi * wrap_angle(self.target_yaw - s.yaw) - kdpsi * s.yaw_rate
        unit = [int(np.sign(c)) if abs(c) > deadband else 0 for c in u]
        unit.append(int(np.sign(w)) if abs(w) > yaw_deadband else 0)
        return int(np.where((ACTIONS == np.array(unit, dtype=np.float32)).all(axis=1))[0][0])

    def close(self):
        self.backend.stop()
