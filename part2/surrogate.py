#!/usr/bin/env python3
"""
surrogate.py
------------
A fast, pure-Python re-implementation of the plugin_drone dynamics used ONLY
for pre-training (sim-to-sim transfer).  The final model is always fine-tuned
and evaluated in Gazebo; test.py talks to Gazebo by default.

Why: the Gazebo protocol runs in real time at 10 Hz (36 000 steps per hour).
Pre-training in this surrogate takes minutes for ~10^6 steps, after which a few
hours of Gazebo fine-tuning adapt the policy to the real simulator.

What is replicated from nsysu_drone_description/src/plugin_drone_private.cpp
(normal mode, posctrl = false, velMode = false):

* CmdCallback disturbance: on every received cmd_vel
      linear.z  += drift[2] + 2*small*(U-0.5)
      angular.z += drift[3] + 2*small*(U-0.5)
      angular.x/y get the same kind of noise (used as tilt set-points only
      while taking off / landing)
  drift is redrawn (uniform in +-motionDriftNoise) once more than
  motionDriftNoiseTime seconds of sim time have passed; it persists across
  episodes (reset does not clear it).
* Cascaded PID (PIDController::update with time_constant = 0, so the D term is
  -gain_d * measured derivative and the limit clips the SET-POINT):
      pitch_cmd = ( Kv*(vx_cmd - vx_h) - Dv*ax_h) / g      (clip +-0.5 rad)
      roll_cmd  = -( Kv*(vy_cmd - vy_h) - Dv*ay_h) / g     (clip +-0.5 rad)
      roll/pitch angular acc = Krp*(cmd - angle) - Drp*rate
      yaw angular acc        = Kyaw*(wz_cmd - wz)          (clip set-point 1.5)
      thrust = m*(Kvz*(vz_cmd - vz) - Dvz*az + load_factor*g),  0 <= thrust <= maxForce
  with vx_h, vy_h the velocity in the HEADING frame and acceleration estimated
  by finite differences, exactly as in UpdateDynamics.
* State machine: taking off for 0.5 s (forces x1.5), landing for 1.0 s
  (forces x0.8), no forces while landed.
* The official reset procedure is reproduced: drone on the ground at the spawn
  point, 0.5 s wait, takeoff, 1.0 s wait, then the episode starts.

Domain randomisation (Tobin et al. 2017; Molchanov et al. 2019; see report) is
applied per episode when randomize=True: noise amplitudes (covering the +-50 %
band the TAs announced), controller gains, a vertical thrust bias (mass
mismatch), command latency, observation lead and observation noise.
"""

import math

import numpy as np

from drone_interface import DroneSnapshot, LANDED, FLYING, TAKING_OFF, LANDING

G = 9.81

# Values from nsysu_drone_bringup/config/drone.yaml (repository defaults)
DEFAULT_GAINS = dict(
    rollpitch_p=10.0, rollpitch_d=5.0, rollpitch_limit=0.5,
    yaw_p=2.0, yaw_limit=1.5,
    vxy_p=5.0, vxy_d=2.3, vxy_limit=2.0,
    vz_p=5.0, vz_d=1.0,
    max_force=30.0, mass=1.477,
)

# Reference disturbance profile (HW2 section 2.4)
REF_SMALL_NOISE = 0.05
REF_DRIFT_NOISE = 0.10
REF_DRIFT_TIME = 5.0


class SurrogateDrone:
    """Same public API as GazeboDroneInterface: official_reset(), step_command(), stop(), close()."""

    def __init__(self, seed=None, randomize=True, control_dt=0.1, obs_lead=0.02,
                 physics_dt=0.002, small_noise=REF_SMALL_NOISE, drift_noise=REF_DRIFT_NOISE,
                 drift_time=REF_DRIFT_TIME):
        self.rng = np.random.default_rng(seed)
        self.randomize = randomize
        self.control_dt = control_dt
        self.base_obs_lead = obs_lead
        self.h = physics_dt
        self.base_small, self.base_drift, self.base_drift_time = small_noise, drift_noise, drift_time
        # Plugin-level static noise state (persists across episodes, like the C++ statics)
        self.drift = [0.0, 0.0, 0.0, 0.0]
        self.drift_counter = 0.0
        self.time_since_cmd = 0.0
        self._sample_episode_params()
        self._zero_state()

    # ------------------------------------------------------------------ params
    def _sample_episode_params(self):
        r = self.rng
        g = dict(DEFAULT_GAINS)
        if self.randomize:
            for k in ('rollpitch_p', 'rollpitch_d', 'yaw_p', 'vxy_p', 'vxy_d', 'vz_p', 'vz_d'):
                g[k] *= r.uniform(0.85, 1.15)
            self.small = r.uniform(0.0, 2.0) * self.base_small
            self.drift_amp = r.uniform(0.0, 2.0) * self.base_drift
            self.drift_time = r.uniform(0.8, 1.2) * self.base_drift_time
            self.thrust_bias = r.uniform(-0.3, 0.3)          # m/s^2, mass/thrust mismatch
            self.latency = r.uniform(0.0, 0.01)              # s, cmd transport delay
            self.obs_lead = float(np.clip(self.base_obs_lead + r.uniform(-0.01, 0.015), 0.0, 0.05))
            self.pos_noise, self.vel_noise, self.ang_noise = 0.005, 0.03, 0.005
        else:
            self.small, self.drift_amp, self.drift_time = self.base_small, self.base_drift, self.base_drift_time
            self.thrust_bias, self.latency, self.obs_lead = 0.0, 0.0, self.base_obs_lead
            self.pos_noise = self.vel_noise = self.ang_noise = 0.0
        self.g = g

    def _zero_state(self):
        self.x = self.y = self.z = 0.0
        self.vx = self.vy = self.vz = 0.0
        self.ax = self.ay = self.az = 0.0          # last realised acceleration (finite difference)
        self.roll = self.pitch = self.yaw = 0.0
        self.p = self.q = self.r = 0.0
        self.state = LANDED
        self.t_after_cmd = 0.0
        self.cmd = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # lin x,y,z, ang x,y,z (after noise)
        self.t = 0.0

    # ------------------------------------------------------------------ plugin callbacks
    def _cmd_callback(self, vx, vy, vz, wz):
        """CmdCallback of the plugin, including the disturbance model."""
        dt = self.time_since_cmd
        self.time_since_cmd = 0.0
        if self.drift_counter > self.drift_time:
            a = self.drift_amp
            self.drift = [2 * a * (self.rng.random() - 0.5) for _ in range(4)]
            self.drift_counter = 0.0
        self.drift_counter += dt
        s = self.small
        jit = lambda: 2 * s * (self.rng.random() - 0.5)  # noqa: E731
        self.cmd = [vx, vy,
                    vz + self.drift[2] + jit(),
                    0.0 + self.drift[0] + jit(),
                    0.0 + self.drift[1] + jit(),
                    wz + self.drift[3] + jit()]

    # ------------------------------------------------------------------ physics
    def _physics(self, duration):
        n = max(1, int(round(duration / self.h)))
        h = duration / n
        gp = self.g
        for _ in range(n):
            st = self.state
            # --- state machine (UpdateState) ---
            if st == TAKING_OFF:
                self.t_after_cmd += h
                if self.t_after_cmd > 0.5:
                    self.state = st = FLYING
            elif st == LANDING:
                self.t_after_cmd += h
                if self.t_after_cmd > 1.0:
                    self.state = st = LANDED
            else:
                self.t_after_cmd = 0.0

            cy, sy = math.cos(self.yaw), math.sin(self.yaw)
            cr, sr = math.cos(self.roll), math.sin(self.roll)
            cp, sp = math.cos(self.pitch), math.sin(self.pitch)

            if st == LANDED:
                tau_r = tau_p = tau_y = 0.0
                thrust = 0.0
            else:
                cvx, cvy, cvz, cax, cay, cwz = self.cmd
                if st == FLYING:
                    # heading-frame velocity / acceleration
                    vxh = cy * self.vx + sy * self.vy
                    vyh = -sy * self.vx + cy * self.vy
                    axh = cy * self.ax + sy * self.ay
                    ayh = -sy * self.ax + cy * self.ay
                    lim = gp['vxy_limit']
                    cvx_c = max(-lim, min(lim, cvx))
                    cvy_c = max(-lim, min(lim, cvy))
                    pitch_c = (gp['vxy_p'] * (cvx_c - vxh) - gp['vxy_d'] * axh) / G
                    roll_c = -(gp['vxy_p'] * (cvy_c - vyh) - gp['vxy_d'] * ayh) / G
                else:
                    # taking off / landing, velMode = false: angular.x/y are tilt set-points
                    roll_c, pitch_c = cax, cay
                rl = gp['rollpitch_limit']
                roll_c = max(-rl, min(rl, roll_c))
                pitch_c = max(-rl, min(rl, pitch_c))
                tau_r = gp['rollpitch_p'] * (roll_c - self.roll) - gp['rollpitch_d'] * self.p
                tau_p = gp['rollpitch_p'] * (pitch_c - self.pitch) - gp['rollpitch_d'] * self.q
                yl = gp['yaw_limit']
                tau_y = gp['yaw_p'] * (max(-yl, min(yl, cwz)) - self.r)
                load = 1.0 / max(0.3, cr * cp)
                thrust = gp['mass'] * (gp['vz_p'] * (cvz - self.vz) - gp['vz_d'] * self.az + load * G)
                thrust = min(max(thrust, 0.0), gp['max_force'])
                scale = 1.5 if st == TAKING_OFF else (0.8 if st == LANDING else 1.0)
                thrust *= scale
                tau_r *= scale
                tau_p *= scale
                tau_y *= scale

            # --- rigid body (semi-implicit Euler, like ODE) ---
            # body z axis in world frame (ZYX Euler)
            bzx = cy * sp * cr + sy * sr
            bzy = sy * sp * cr - cy * sr
            bzz = cp * cr
            acc_t = thrust / gp['mass']
            ax = acc_t * bzx
            ay = acc_t * bzy
            az = acc_t * bzz - G + (self.thrust_bias if st != LANDED else 0.0)

            vx0, vy0, vz0 = self.vx, self.vy, self.vz
            self.vx += ax * h
            self.vy += ay * h
            self.vz += az * h
            self.p += tau_r * h
            self.q += tau_p * h
            self.r += tau_y * h
            self.x += self.vx * h
            self.y += self.vy * h
            self.z += self.vz * h
            self.roll += self.p * h
            self.pitch += self.q * h
            self.yaw = (self.yaw + self.r * h + math.pi) % (2 * math.pi) - math.pi

            # ground contact
            if self.z <= 0.0:
                self.z = 0.0
                if self.vz < 0.0:
                    self.vz = 0.0
                if st == LANDED or acc_t * bzz < G:
                    self.vx = self.vy = 0.0
                    self.p = self.q = self.r = 0.0
                    self.roll *= 0.9
                    self.pitch *= 0.9
            # finite-difference acceleration used by the D terms next tick
            self.ax = (self.vx - vx0) / h
            self.ay = (self.vy - vy0) / h
            self.az = (self.vz - vz0) / h
            self.t += h
            self.time_since_cmd += h

    # ------------------------------------------------------------------ API
    def _reset_pid(self):
        # Reset(): clears controllers and the cached velocity / acceleration
        self.ax = self.ay = self.az = 0.0

    def official_reset(self, max_attempts=1):
        """Reproduce: zero twist, land, /reset_world, settle, reset, 0.5 s, takeoff, 1.0 s."""
        self._sample_episode_params()
        # drift phase is unknown in the real plugin -> random phase
        self.drift_counter = self.rng.uniform(0.0, self.drift_time)
        if self.randomize and self.rng.random() < 0.5:
            a = self.drift_amp
            self.drift = [2 * a * (self.rng.random() - 0.5) for _ in range(4)]
        self._zero_state()
        self._cmd_callback(0.0, 0.0, 0.0, 0.0)      # (a) zero twist
        self._physics(0.5)                           # settle (landed, no forces)
        self._reset_pid()                            # core: reset
        self._physics(0.5)
        self.state, self.t_after_cmd = TAKING_OFF, 0.0   # core: takeoff
        self._physics(1.0)
        self._carry = 0.0
        return self.snapshot()

    def step_command(self, vx, vy, vz, wz):
        # remaining part of the previous period (obs lead) + transport latency with the old command
        pre = self._carry + self.latency
        if pre > 0.0:
            self._physics(pre)
        self._cmd_callback(vx, vy, vz, wz)
        self._physics(max(1e-3, self.control_dt - self.obs_lead - self.latency))
        self._carry = self.obs_lead
        return self.snapshot()

    def stop(self):
        pass

    def close(self):
        pass

    def snapshot(self):
        r = self.rng
        pn, vn, an = self.pos_noise, self.vel_noise, self.ang_noise
        s = DroneSnapshot()
        s.pos = np.array([self.x, self.y, self.z]) + (r.normal(0, pn, 3) if pn else 0.0)
        s.vel = np.array([self.vx, self.vy, self.vz]) + (r.normal(0, vn, 3) if vn else 0.0)
        s.roll, s.pitch = self.roll, self.pitch
        s.yaw = self.yaw + (r.normal(0, an) if an else 0.0)
        s.yaw_rate = self.r + (r.normal(0, vn) if vn else 0.0)
        s.nav_state = self.state
        s.stamp = self.t
        return s
