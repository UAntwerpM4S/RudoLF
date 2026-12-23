"""
Smoke test of the RosSync link and measurement of the rudder sign for ros_sync_config.

Connects through RosSyncBridge, waits until the tank gives control (the ACS first
positions the ship), sails straight for a while, then holds a positive RosSync
rudder angle, sets rudder and propeller to 0 for a few seconds (so the ACS takes
over a ship that is no longer turning) and hands control back (ISimulation.stop()).
First it checks that the tank applies the commands: the propeller and rudder
sensors must reach the commanded values. The rudder sign is then decided from the
heading change during the turn (framework conventions, counter-clockwise = port
positive); the yaw rate and the course of the track must agree with it in sign,
and the mean yaw rate with the heading change per second in size (units), which
also checks the conventions of RosSyncModel against the tank.

Two more convention checks: the reported velocity (u, v, heading) must match the
position changes of the track (earth-fixed DX/DY and heading in the same frame as
X/Y), and the sway during the turn must point to the outside of the turn (v
negative in a port turn, port positive). The start pose is printed in RosSync and
framework conventions, to compare with the exercise file.

Commands are raw RosSync values: the propeller value is a fraction of the tank's
maximum propeller rate, the rudder angle is in degrees. The ship moves: run it
only with the tank (or the FastTime server) ready for that.

Usage (ROSSYNC_DLL set):
    python -m fw.simulators.diagnose_ros_sync --ip 127.0.0.1 --port 5000 \
        --propeller 0.6 --rudder-deg 20 --straight 10 --turn 10 --settle 8 --control-timeout 900
"""

import sys
import time
import math
import logging
import argparse
import traceback

from fw.ships.ship_factory import ShipModel
from fw.dynamics.ros_sync_model import ros_to_env_pose, ros_to_env_velocity
from fw.simulators.ros_sync_bridge import RosSyncBridge, DEFAULT_ROSSYNC_PORT, DEFAULT_CONTROL_TIMEOUT

# Heading change [deg] during the turn below which the direction is reported as unclear.
MIN_HEADING_CHANGE_DEG = 2.0

# Largest accepted difference between a command and its sensor at the end of a phase.
PROPELLER_TOLERANCE = 0.05     # fraction of the maximum propeller rate
RUDDER_TOLERANCE_DEG = 2.0

# Velocity check: segments shorter than MIN_SEGMENT_M are skipped; the reported
# velocity must match the displacement within these limits.
MIN_SEGMENT_M = 0.02
MAX_DIRECTION_ERROR_DEG = 10.0
SPEED_RATIO_LIMITS = (0.75, 1.33)

# Allowed ratio of the mean yaw rate to the heading change per second over the turn.
YAW_RATE_RATIO_LIMITS = (0.8, 1.25)

# Mean sway [m/s] over the second half of the turn below which its sign is unclear.
MIN_SWAY = 0.005


def _state(bridge: RosSyncBridge):
    """
    (t, x, y, heading [deg], u, v, r [deg/s]) of the latest message, framework conventions.
    """

    s = bridge.latest_sample()
    x, y, heading = ros_to_env_pose(s.x, s.y, s.psi_deg)
    u, v, r = ros_to_env_velocity(s.u, s.v, s.yaw_rate_deg)
    return s.time, x, y, math.degrees(heading), u, v, math.degrees(r)


def _hold(bridge: RosSyncBridge, rudder_deg: float, propeller: float, duration: float, label: str):
    """
    Hold raw RosSync commands for duration [s] of tank time; print the state every second.

    Returns:
        [(x, y, heading [deg], r [deg/s], u, v, t)] per second, framework conventions.

    Raises:
        RuntimeError: The tank took control back during the hold.
    """

    ship = bridge.ship_interface
    for rudder in ship.getRudderControls():
        rudder.setDesiredAngle(float(rudder_deg))
    for prop in ship.getPropellerControls():
        prop.setDesiredRPS(float(propeller))

    track = []
    for _ in range(max(1, int(round(duration)))):
        bridge.math_model.simulateSeconds(1.0)
        if bridge.control_ended:
            raise RuntimeError(f"[{label}] The tank took control back at t={bridge.current_time():.3f}s "
                               f"(e.g. the ship left the RosSync bounding box): no rudder sign measured.")
        t, x, y, hdg, u, v, r = _state(bridge)
        print(f"[{label}] t={t:9.3f} x={x:8.3f} y={y:7.3f} hdg={hdg:7.2f} deg "
              f"u={u:6.3f} v={v:6.3f} r={r:6.2f} deg/s")
        track.append((x, y, hdg, r, u, v, t))
    return track


def _settle(bridge: RosSyncBridge, duration: float) -> None:
    """
    Rudder 0 and propeller 0 for duration [s] of tank time, so the tank's ACS takes
    over a ship that is no longer turning. Stops early if the tank takes control back.
    """

    ship = bridge.ship_interface
    for rudder in ship.getRudderControls():
        rudder.setDesiredAngle(0.0)
    for prop in ship.getPropellerControls():
        prop.setDesiredRPS(0.0)
    for _ in range(max(0, int(round(duration)))):
        bridge.math_model.simulateSeconds(1.0)
        if bridge.control_ended:
            return
        t, x, y, hdg, u, v, r = _state(bridge)
        print(f"[settle] t={t:9.3f} x={x:8.3f} y={y:7.3f} hdg={hdg:7.2f} deg "
              f"u={u:6.3f} v={v:6.3f} r={r:6.2f} deg/s")


def _check_commands_applied(bridge: RosSyncBridge, rudder_deg: float, propeller: float, label: str) -> None:
    """
    Check that the rudder and propeller sensors (RosSync conventions, same as the
    commands) have reached the commanded values.

    Raises:
        RuntimeError: A sensor is off by more than its tolerance: the tank does not
            apply this client's commands.
    """

    ship = bridge.ship_interface
    rudders = [float(r.getActualAngle()) for r in ship.getRudderControls()]
    propellers = [float(p.getActualRPS()) for p in ship.getPropellerControls()]
    print(f"[{label}] commanded rudder {rudder_deg:.1f} deg, propeller {propeller:.2f}; "
          f"measured rudder {rudders} deg, propeller {propellers}")
    if (any(abs(r - rudder_deg) > RUDDER_TOLERANCE_DEG for r in rudders)
            or any(abs(p - propeller) > PROPELLER_TOLERANCE for p in propellers)):
        raise RuntimeError(
            "The tank does not apply the RosSync commands although it gave control. "
            "No rudder sign measured."
        )


def _wrap_deg(angle: float) -> float:
    """
    Angle [deg] wrapped to [-180, 180).
    """

    return (angle + 180.0) % 360.0 - 180.0


def _rudder_sign(track) -> float:
    """
    Turn direction from the turn track: +1.0 if the heading turned to port, -1.0 to
    starboard (the rudder sign for a positive rudder command).

    Raises:
        RuntimeError: Heading change too small, or the yaw rate or the track course
            disagreeing with it (a convention mismatch).
    """

    (xa, ya, ha), (xb, yb) = track[0][:3], track[1][:2]
    (xc, yc), (xd, yd, hd) = track[-2][:2], track[-1][:3]
    heading_change = _wrap_deg(hd - ha)
    course_change = _wrap_deg(math.degrees(math.atan2(yd - yc, xd - xc) - math.atan2(yb - ya, xb - xa)))
    mean_r = sum(p[3] for p in track[len(track) // 2:]) / len(track[len(track) // 2:])
    print(f"Turn: heading change {heading_change:.2f} deg, track course change {course_change:.2f} deg, "
          f"mean yaw rate {mean_r:.3f} deg/s.")

    if abs(heading_change) < MIN_HEADING_CHANGE_DEG:
        raise RuntimeError("Heading change too small: increase --turn or --rudder-deg.")
    sign = 1.0 if heading_change > 0.0 else -1.0
    if mean_r * sign <= 0.0 or course_change * sign <= 0.0:
        raise RuntimeError("Yaw rate or track course disagrees with the heading change: the RosSync "
                           "conventions differ from RosSyncModel's. Do not use the tank before resolving this.")
    return sign


def _check_yaw_rate(track) -> None:
    """
    Check that the mean yaw rate over the turn equals the heading change per
    second within YAW_RATE_RATIO_LIMITS (catches unit errors such as rad/s for deg/s).

    Raises:
        RuntimeError: The ratio is outside the limits.
    """

    dt = track[-1][6] - track[0][6]
    expected = _wrap_deg(track[-1][2] - track[0][2]) / dt
    mean_r = 0.5 * sum(a[3] + b[3] for a, b in zip(track, track[1:])) / (len(track) - 1)
    ratio = mean_r / expected
    print(f"Turn: mean yaw rate {mean_r:.3f} deg/s, heading change per second {expected:.3f} deg/s.")
    if not YAW_RATE_RATIO_LIMITS[0] <= ratio <= YAW_RATE_RATIO_LIMITS[1]:
        raise RuntimeError(f"Mean yaw rate is {ratio:.2f} times the heading change per second: "
                           f"the yaw rate's units or scale differ from RosSyncModel's.")


def _world_velocity(u: float, v: float, heading_deg: float):
    """
    Earth-fixed velocity from surge, sway (port positive) and heading [deg], framework conventions.
    """

    h = math.radians(heading_deg)
    return u * math.cos(h) - v * math.sin(h), u * math.sin(h) + v * math.cos(h)


def _check_velocity_frame(track, label: str) -> None:
    """
    Check that the reported velocity matches the position changes, per segment of
    the track: direction within MAX_DIRECTION_ERROR_DEG, speed within SPEED_RATIO_LIMITS.

    Raises:
        RuntimeError: A segment disagrees (velocity frame, sway sign or heading
            convention differs from the positions).
    """

    checked = 0
    for a, b in zip(track, track[1:]):
        dt = b[6] - a[6]
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        if dt <= 0.0 or dist < MIN_SEGMENT_M:
            continue
        (vxa, vya), (vxb, vyb) = _world_velocity(*a[4:6], a[2]), _world_velocity(*b[4:6], b[2])
        vx, vy = 0.5 * (vxa + vxb), 0.5 * (vya + vyb)
        direction_error = abs(_wrap_deg(math.degrees(math.atan2(vy, vx)
                                                     - math.atan2(b[1] - a[1], b[0] - a[0]))))
        speed_ratio = math.hypot(vx, vy) * dt / dist
        if (direction_error > MAX_DIRECTION_ERROR_DEG
                or not SPEED_RATIO_LIMITS[0] <= speed_ratio <= SPEED_RATIO_LIMITS[1]):
            raise RuntimeError(
                f"[{label}] Reported velocity does not match the positions between t={a[6]:.1f} and "
                f"t={b[6]:.1f} s (direction off by {direction_error:.1f} deg, speed ratio "
                f"{speed_ratio:.2f}): DX/DY, Psi or the sway sign are not in the frame of X/Y.")
        checked += 1
    print(f"[{label}] velocity matches the positions on {checked} segment(s).")


def _check_sway(track, sign: float) -> None:
    """
    Check that the sway over the second half of the turn points to the outside of
    the turn: negative (to starboard) in a port turn (sign +1), positive in a
    starboard turn.

    Raises:
        RuntimeError: Sway too small to judge, or pointing to the inside of the turn.
    """

    half = track[len(track) // 2:]
    mean_v = sum(p[5] for p in half) / len(half)
    side = "port" if sign > 0.0 else "starboard"
    print(f"Turn to {side}: mean sway {mean_v:.3f} m/s (port positive).")
    if abs(mean_v) < MIN_SWAY:
        raise RuntimeError("Sway too small to judge its sign: increase --turn or --rudder-deg.")
    if mean_v * sign >= 0.0:
        raise RuntimeError("Sway points to the inside of the turn: the ship-fixed y sign of RosSync "
                           "differs from RosSyncModel's (port positive).")


def main() -> int:
    """
    Run the smoke test; see the module docstring. Returns the process exit code.
    """

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_ROSSYNC_PORT)
    parser.add_argument("--control-timeout", type=float, default=DEFAULT_CONTROL_TIMEOUT,
                        help="Maximum wait [s] for the tank to give control.")
    parser.add_argument("--propeller", type=float, default=0.6, help="RosSync propeller value (fraction of max).")
    parser.add_argument("--rudder-deg", type=float, default=20.0,
                        help="RosSync rudder angle [deg] of the turn, non-zero (negative turns the other way).")
    parser.add_argument("--straight", type=float, default=10.0, help="Straight run [s] before the turn.")
    parser.add_argument("--turn", type=float, default=10.0, help="Turn duration [s], at least 4.")
    parser.add_argument("--settle", type=float, default=8.0,
                        help="Rudder 0 and propeller 0 for this long [s] before handing control back.")
    args = parser.parse_args()
    if not (math.isfinite(args.propeller) and -1.0 <= args.propeller <= 1.0):
        parser.error(f"--propeller must be a finite fraction in [-1, 1], got {args.propeller}.")
    if not math.isfinite(args.rudder_deg) or args.rudder_deg == 0.0:
        parser.error(f"--rudder-deg must be finite and non-zero, got {args.rudder_deg}.")
    if args.turn < 4.0:
        parser.error("--turn must be at least 4 s.")

    logging.basicConfig(level=logging.INFO)
    bridge = RosSyncBridge(ShipModel.B01, remote_ip=args.ip, remote_port=args.port,
                           control_timeout=args.control_timeout)
    try:
        print(f"Waiting up to {args.control_timeout:.0f} s for the tank to give control ...")
        bridge.reset()
        s = bridge.latest_sample()
        x, y, hdg = ros_to_env_pose(s.x, s.y, s.psi_deg)
        hdg = math.degrees(hdg)
        print(f"Control given. Start pose at t={s.time:.3f} s: RosSync X={s.x:.3f} Y={s.y:.3f} Psi={s.psi_deg:.2f} deg; "
              f"framework x={x:.3f} y={y:.3f} heading={hdg:.2f} deg.")

        t0, wall0 = bridge.current_time(), time.monotonic()
        bridge.math_model.simulateSeconds(2.0)
        print(f"Tank time {bridge.current_time() - t0:.3f} s over {time.monotonic() - wall0:.3f} s wall-clock.")

        bridge.engage()
        straight = _hold(bridge, 0.0, args.propeller, args.straight, "straight")
        _check_commands_applied(bridge, 0.0, args.propeller, "straight")
        track = _hold(bridge, args.rudder_deg, args.propeller, args.turn, "turn")
        _check_commands_applied(bridge, args.rudder_deg, args.propeller, "turn")
        _settle(bridge, args.settle)
        bridge.release()
        if bridge.wait_for_release(bridge.RELEASE_TIMEOUT):
            print("Control handed back to the tank.")

        turn = _rudder_sign(track)
        _check_velocity_frame(straight, "straight")
        _check_velocity_frame(track, "turn")
        _check_yaw_rate(track)
        _check_sway(track, turn)
        sign = turn * math.copysign(1.0, args.rudder_deg)
        print(f"ros_sync_config rudder_sign = {sign:+.1f}")
        return 0
    except RuntimeError as exc:
        traceback.print_exc()
        print(f"FAILED: {exc}")
        return 1
    finally:
        bridge.dispose()


if __name__ == "__main__":
    sys.exit(main())
