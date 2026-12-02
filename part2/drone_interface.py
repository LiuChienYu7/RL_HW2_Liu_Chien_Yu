#!/usr/bin/env python3
"""
drone_interface.py
------------------
ROS 2 <-> Python bridge for the NSYSU drone (plugin_drone), shared by Part 1
(baseline scripts) and Part 2 (Gym environment, train.py, test.py).

What this module fixes compared with the starter rl_fly_to_target.py
(see "Known issues in the starter code" in the HW2 errata):

* Real waits.  rclpy.spin_once(node, timeout_sec=t) returns after the first
  callback (~1 ms, because gt_pose is published at 1 kHz).  All waits here use
  spin_for()/spin_until(), which loop until the wall-clock time has elapsed.
* One cmd_vel per 0.1 s of elapsed time.  step_command() publishes exactly one
  Twist per control tick; consecutive publishes are never closer than
  control_dt (the tick is anchored to the actual publish time).
* Velocity from /simple_drone/odom (body-frame twist, 30 Hz), rotated into the
  world frame with the odom orientation.  gt_vel / gt_acc are NOT used.
* Official reset procedure (HW2 Rev. 2, section 4.2 item 8):
      (a) zero Twist -> (b) land, wait for state 0 -> (c) /reset_world
      -> [optional settle wait, allowed before the core sequence]
      -> (d) core: reset, wait 0.5 s, takeoff, wait 1.0 s
  then check that /simple_drone/state reads 1 (flying), otherwise repeat.
* Publishers wait until get_subscription_count() > 0 before the first reset,
  because the plugin subscribes best-effort with a queue of one.

State codes of /simple_drone/state: 0 landed, 1 flying, 2 taking off,
3 landing (there is NO hovering value).
"""

import math
import time
from dataclasses import dataclass, field

import numpy as np

# State codes published on /simple_drone/state
LANDED, FLYING, TAKING_OFF, LANDING = 0, 1, 2, 3


# ----------------------------------------------------------------------------
# Small math helpers (no ROS dependency, shared with the surrogate simulator)
# ----------------------------------------------------------------------------
def wrap_angle(a: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def quat_to_euler(x: float, y: float, z: float, w: float):
    """Quaternion -> (roll, pitch, yaw), ZYX convention (same as Gazebo)."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def quat_rotate(x: float, y: float, z: float, w: float, v):
    """Rotate vector v by unit quaternion (x, y, z, w): returns R(q) @ v."""
    vx, vy, vz = v
    # t = 2 * cross(q.xyz, v)
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    # v' = v + w * t + cross(q.xyz, t)
    return (vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx))


@dataclass
class DroneSnapshot:
    """Everything the environment needs, in the WORLD frame."""
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))      # x, y, z [m]
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))      # vx, vy, vz [m/s]
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    yaw_rate: float = 0.0                                             # [rad/s]
    nav_state: int = LANDED
    stamp: float = 0.0                                                # time.monotonic()


# ----------------------------------------------------------------------------
# Gazebo backend
# ----------------------------------------------------------------------------
class GazeboDroneInterface:
    """
    Thin wrapper around the plugin topics.  rclpy is imported lazily so that the
    rest of the code (surrogate pre-training, unit tests) runs without ROS.

    Parameters
    ----------
    control_dt : control period in seconds (0.1 s -> 10 Hz, fixed by the protocol)
    obs_lead   : the observation for the next decision is taken this many seconds
                 before the next tick, leaving the agent time to compute its action
                 without delaying the next cmd_vel.
    settle_time: extra wait after /reset_world and before the core sequence
                 (explicitly allowed by the errata: "You may add further steps
                 before the core sequence, for example an extra settling wait").
    """

    NS = '/simple_drone'

    def __init__(self, control_dt: float = 0.1, obs_lead: float = 0.02,
                 settle_time: float = 0.5, node_name: str = 'hw2_drone_interface',
                 verbose: bool = True):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        from geometry_msgs.msg import Twist, Pose
        from nav_msgs.msg import Odometry
        from std_msgs.msg import Empty, Int8
        from std_srvs.srv import Empty as EmptySrv

        self._rclpy = rclpy
        self._Twist, self._Empty, self._EmptySrv = Twist, Empty, EmptySrv
        if not rclpy.ok():
            rclpy.init()
            self._owns_rclpy = True
        else:
            self._owns_rclpy = False

        self.control_dt = float(control_dt)
        self.obs_lead = float(obs_lead)
        self.settle_time = float(settle_time)
        self.verbose = verbose

        self.node = rclpy.create_node(node_name)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)

        # Best-effort, depth 1 for high-rate sensor topics (only the newest sample matters).
        sensor_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                                history=HistoryPolicy.KEEP_LAST)

        ns = self.NS
        self.cmd_pub = self.node.create_publisher(Twist, f'{ns}/cmd_vel', 10)
        self.takeoff_pub = self.node.create_publisher(Empty, f'{ns}/takeoff', 10)
        self.land_pub = self.node.create_publisher(Empty, f'{ns}/land', 10)
        self.reset_pub = self.node.create_publisher(Empty, f'{ns}/reset', 10)

        self._pose_msg = None
        self._odom_msg = None
        self.nav_state = None
        self.node.create_subscription(Pose, f'{ns}/gt_pose', self._pose_cb, sensor_qos)
        self.node.create_subscription(Odometry, f'{ns}/odom', self._odom_cb, sensor_qos)
        self.node.create_subscription(Int8, f'{ns}/state', self._state_cb, sensor_qos)

        self.reset_world_cli = self.node.create_client(EmptySrv, '/reset_world')

        self._next_tick = None          # earliest time the next cmd_vel may be published
        self.overruns = 0               # ticks published > 5 ms late (diagnostics)
        self.n_ticks = 0
        self._connected = False

    # ------------------------------------------------------------------ callbacks
    def _pose_cb(self, msg):
        self._pose_msg = msg

    def _odom_cb(self, msg):
        self._odom_msg = msg

    def _state_cb(self, msg):
        self.nav_state = int(msg.data)

    # ------------------------------------------------------------------ timing
    def spin_for(self, seconds: float):
        """Wait `seconds` of REAL elapsed time while still processing callbacks."""
        self.spin_until(time.monotonic() + seconds)

    def spin_until(self, deadline: float):
        while True:
            left = deadline - time.monotonic()
            if left <= 0.0:
                return
            self.executor.spin_once(timeout_sec=left)

    def wait_for(self, predicate, timeout: float, poll: float = 0.01) -> bool:
        """Spin until predicate() is True or timeout (real time) expires."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if predicate():
                return True
            self.spin_for(poll)
        return bool(predicate())

    def log(self, text: str):
        if self.verbose:
            self.node.get_logger().info(text)

    # ------------------------------------------------------------------ setup
    def wait_until_connected(self, timeout: float = 60.0):
        """Wait for matched subscribers, first sensor messages and /reset_world."""
        if self._connected:
            return
        pubs = {'cmd_vel': self.cmd_pub, 'takeoff': self.takeoff_pub,
                'land': self.land_pub, 'reset': self.reset_pub}
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            missing = [n for n, p in pubs.items() if p.get_subscription_count() == 0]
            if self._pose_msg is None:
                missing.append('gt_pose msg')
            if self._odom_msg is None:
                missing.append('odom msg')
            if self.nav_state is None:
                missing.append('state msg')
            if not self.reset_world_cli.service_is_ready():
                missing.append('/reset_world service')
            if not missing:
                self._connected = True
                # Give DDS a moment so the very first messages are not lost.
                self.spin_for(0.2)
                self.log('Connected to the simulator.')
                return
            self.spin_for(0.1)
        raise RuntimeError(
            f'Simulator not reachable after {timeout:.0f} s, missing: {missing}. '
            'Start it first, e.g.\n  ros2 launch nsysu_drone_bringup nsysu_drone_gazebo.launch.py '
            'use_gui:=false world:=/opt/ros/$ROS_DISTRO/share/gazebo_ros/worlds/empty.world')

    # ------------------------------------------------------------------ commands
    def publish_twist(self, vx=0.0, vy=0.0, vz=0.0, wz=0.0):
        """Publish one Twist.  vx, vy are in the HEADING frame (plugin normal mode)."""
        msg = self._Twist()
        msg.linear.x, msg.linear.y, msg.linear.z = float(vx), float(vy), float(vz)
        msg.angular.x = msg.angular.y = 0.0
        msg.angular.z = float(wz)
        self.cmd_pub.publish(msg)

    def call_reset_world(self, timeout: float = 5.0) -> bool:
        future = self.reset_world_cli.call_async(self._EmptySrv.Request())
        end = time.monotonic() + timeout
        while not future.done() and time.monotonic() < end:
            self.executor.spin_once(timeout_sec=0.05)
        return future.done()

    def official_reset(self, max_attempts: int = 5) -> DroneSnapshot:
        """
        HW2 Rev. 2, section 4.2 item 8.  Returns the snapshot at the moment the
        episode starts (right after the 1.0 s wait of the core sequence).
        """
        self.wait_until_connected()
        for attempt in range(1, max_attempts + 1):
            # (a) all-zero Twist: the plugin keeps executing the last command.
            self.publish_twist(0.0, 0.0, 0.0, 0.0)
            self.spin_for(0.05)

            # (b) land and wait until the state reads 0 (takes just over 1.0 s).
            self.land_pub.publish(self._Empty())
            if not self.wait_for(lambda: self.nav_state == LANDED, timeout=4.0):
                self.log(f'[reset] attempt {attempt}: state={self.nav_state}, '
                         'never reached 0 (landed); retrying')
                continue

            # (c) /reset_world (NOT /reset_simulation) -> spawn pose.
            if not self.call_reset_world():
                self.log(f'[reset] attempt {attempt}: /reset_world timed out; retrying')
                continue

            # Extra step before the core sequence (allowed): let the drone settle.
            if self.settle_time > 0.0:
                self.spin_for(self.settle_time)

            # (d) Core sequence -- nothing may be added, removed or reordered here.
            self.reset_pub.publish(self._Empty())
            self.spin_for(0.5)
            self.takeoff_pub.publish(self._Empty())
            self.spin_for(1.0)
            # ---- the episode starts now ----

            if self.nav_state == FLYING:
                self._next_tick = time.monotonic()
                return self.snapshot()
            self.log(f'[reset] attempt {attempt}: state={self.nav_state} after the core '
                     'sequence (expected 1); repeating the whole procedure')
        raise RuntimeError('Official reset procedure failed %d times in a row' % max_attempts)

    def step_command(self, vx, vy, vz, wz) -> DroneSnapshot:
        """
        One control tick: wait for the tick, publish exactly one cmd_vel, wait
        until (tick + control_dt - obs_lead) and return the new snapshot.
        """
        now = time.monotonic()
        if self._next_tick is None:
            self._next_tick = now
        if now < self._next_tick:
            self.spin_until(self._next_tick)
        elif now - self._next_tick > 0.005:
            self.overruns += 1
        t_pub = time.monotonic()
        self.publish_twist(vx, vy, vz, wz)
        self.n_ticks += 1
        # Anchor on the real publish time so two publishes are never < control_dt apart.
        self._next_tick = t_pub + self.control_dt
        self.spin_until(self._next_tick - self.obs_lead)
        return self.snapshot()

    def stop(self):
        """Zero command (use before exiting so the drone does not keep flying)."""
        try:
            self.publish_twist(0.0, 0.0, 0.0, 0.0)
            self.spin_for(0.05)
        except Exception:
            pass

    # ------------------------------------------------------------------ state
    def snapshot(self) -> DroneSnapshot:
        p = self._pose_msg
        o = self._odom_msg
        s = DroneSnapshot(stamp=time.monotonic(), nav_state=-1 if self.nav_state is None
                          else self.nav_state)
        if p is not None:
            q = p.orientation
            s.pos = np.array([p.position.x, p.position.y, p.position.z], dtype=np.float64)
            s.roll, s.pitch, s.yaw = quat_to_euler(q.x, q.y, q.z, q.w)
        if o is not None:
            q = o.pose.pose.orientation
            lin = o.twist.twist.linear
            ang = o.twist.twist.angular
            # odom twist is in the body frame (base_footprint): rotate to world.
            s.vel = np.array(quat_rotate(q.x, q.y, q.z, q.w, (lin.x, lin.y, lin.z)))
            s.yaw_rate = quat_rotate(q.x, q.y, q.z, q.w, (ang.x, ang.y, ang.z))[2]
        return s

    def close(self):
        self.stop()
        try:
            self.executor.remove_node(self.node)
            self.node.destroy_node()
        finally:
            if self._owns_rclpy and self._rclpy.ok():
                self._rclpy.shutdown()
