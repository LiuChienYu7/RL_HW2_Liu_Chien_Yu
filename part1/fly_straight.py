#!/usr/bin/env python3
"""
fly_straight.py  (modified copy for HW2 Part 1)
-----------------------------------------------
Same controller as the course's fly_straight.py -- a saturated P controller on
the position error, commands published directly on /simple_drone/cmd_vel:

    v = Kp * (target - pos),  |v| clipped to max_speed,  v = 0 when |error| < tolerance

Changes compared with the original (control law untouched):
  * command-line arguments for target, Kp, max_speed, tolerance, duration
  * --reset runs the official reset procedure first (HW2 Rev. 2, 4.2 item 8),
    so the run starts at the spawn point with the drone airborne
  * exactly one cmd_vel per 0.1 s of real elapsed time (no rclpy timer drift)
  * live check of the Part 1 criterion: within 0.3 m for 3 consecutive seconds
  * --trace writes a per-step CSV (for the overshoot / drift figures)
  * a zero Twist is always published on exit

Note: like the original, the velocity is sent as-is in linear.x / linear.y.
The plugin interprets those in the HEADING frame, so once the yaw drifts the
commanded direction rotates with it (one of the pain points measured in Part 1).

Examples (simulator running in the obstacle-free world):
    python3 fly_straight.py --reset                                   # default target (5, 3, 2)
    python3 fly_straight.py --reset --target -2 4 1.5 --duration 30
    python3 fly_straight.py --reset --target 0 0 3 --kp 3.0 --max-speed 3.0 --trace overshoot.csv
"""

import argparse
import csv
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'part2'))

from drone_interface import GazeboDroneInterface   # noqa: E402

HOLD_RADIUS, HOLD_STEPS = 0.3, 30      # Part 1 criterion: 0.3 m for 3 s at 10 Hz


def p_control(err, kp, max_speed, tolerance):
    """The original fly_straight.py control law."""
    dist = math.sqrt(sum(e * e for e in err))
    if dist < tolerance:
        return (0.0, 0.0, 0.0), dist
    v = [kp * e for e in err]
    speed = math.sqrt(sum(c * c for c in v))
    if speed > max_speed:
        v = [c * max_speed / speed for c in v]
    return tuple(v), dist


def main():
    ap = argparse.ArgumentParser(description='Fly straight to a target with the course P controller')
    ap.add_argument('--target', type=float, nargs=3, default=[5.0, 3.0, 2.0], metavar=('X', 'Y', 'Z'))
    ap.add_argument('--kp', type=float, default=0.5)
    ap.add_argument('--max-speed', type=float, default=1.0)
    ap.add_argument('--tolerance', type=float, default=0.2)
    ap.add_argument('--duration', type=float, default=30.0, help='seconds; 0 = until Ctrl+C')
    ap.add_argument('--reset', action='store_true', help='run the official reset procedure first')
    ap.add_argument('--trace', default=None, help='write per-step CSV here')
    args = ap.parse_args()

    drone = GazeboDroneInterface(node_name='fly_straight_controller')
    log = drone.log
    tx, ty, tz = args.target
    log(f'Target ({tx:.2f}, {ty:.2f}, {tz:.2f}) | Kp={args.kp} max_speed={args.max_speed} '
        f'tolerance={args.tolerance}')

    trace_f = open(args.trace, 'w', newline='') if args.trace else None
    trace = csv.writer(trace_f) if trace_f else None
    if trace:
        trace.writerow(['t', 'x', 'y', 'z', 'yaw_deg', 'vx', 'vy', 'vz', 'cmd_x', 'cmd_y', 'cmd_z', 'dist'])

    try:
        if args.reset:
            log('Running the official reset procedure ...')
            snap = drone.official_reset()
        else:
            drone.wait_until_connected()
            snap = drone.snapshot()
            if snap.nav_state != 1:
                log(f'WARNING: /simple_drone/state = {snap.nav_state} (not flying). '
                    'Take off first or use --reset.')
        t_start = time.monotonic()
        streak, hold_done_at, step = 0, None, 0
        max_steps = int(round(args.duration / drone.control_dt)) if args.duration > 0 else None
        while max_steps is None or step < max_steps:
            err = (tx - snap.pos[0], ty - snap.pos[1], tz - snap.pos[2])
            cmd, dist = p_control(err, args.kp, args.max_speed, args.tolerance)
            snap = drone.step_command(cmd[0], cmd[1], cmd[2], 0.0)
            step += 1
            t = step * drone.control_dt
            dist = math.dist(snap.pos, (tx, ty, tz))
            streak = streak + 1 if dist < HOLD_RADIUS else 0
            if streak >= HOLD_STEPS and hold_done_at is None:
                hold_done_at = t
                log(f'HOLD OK: within {HOLD_RADIUS} m for 3 s, completed at t={t:.1f} s '
                    f'(hold started at t={t - 3.0 + drone.control_dt:.1f} s)')
            if step % 10 == 0:
                log(f't={t:5.1f}s pos=({snap.pos[0]:6.2f},{snap.pos[1]:6.2f},{snap.pos[2]:5.2f}) '
                    f'yaw={math.degrees(snap.yaw):7.1f} dist={dist:5.2f} '
                    f'cmd=({cmd[0]:5.2f},{cmd[1]:5.2f},{cmd[2]:5.2f})')
            if trace:
                trace.writerow([round(t, 2), *[round(float(v), 4) for v in snap.pos],
                                round(math.degrees(snap.yaw), 2),
                                *[round(float(v), 4) for v in snap.vel],
                                *[round(c, 4) for c in cmd], round(dist, 4)])
        log(f'Finished after {time.monotonic() - t_start:.1f} s, final distance {dist:.3f} m, '
            f'Part 1 criterion: {"SUCCESS" if hold_done_at else "FAIL"}')
    except KeyboardInterrupt:
        log('Interrupted by user.')
    finally:
        drone.close()
        if trace_f:
            trace_f.close()


if __name__ == '__main__':
    main()
