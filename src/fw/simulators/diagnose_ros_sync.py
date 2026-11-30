"""
Smoke test of the RosSync link and measurement of the rudder sign for ros_sync_config.

Connects through RosSyncBridge, takes control, sails straight for a while, then
holds a positive RosSync rudder angle and releases control. First it checks that
the tank applies the commands: the propeller and rudder sensors must reach the
commanded values (another behaviour with a higher priority, such as the ACS
autopilots outside give_control, overrides RosSync). The rudder sign is then
decided from the heading change during the turn (framework conventions,
counter-clockwise = port positive); the yaw rate and the course of the track must
agree with it, which also checks the conventions of RosSyncModel against the tank.

Commands are raw RosSync values: the propeller value is a fraction of the tank's
maximum propeller rate, the rudder angle is in degrees. The ship moves: run it
only with the tank (or the FastTime server) ready for that.

Usage (ROSSYNC_DLL set):
    python -m fw.simulators.diagnose_ros_sync --ip 127.0.0.1 --port 5000 \
        --propeller 0.6 --rudder-deg 20 --straight 10 --turn 10
"""

import argparse
import logging
import math
import sys
import time
import traceback

from fw.ships.ship_factory import ShipModel
from fw.dynamics.ros_sync_model import ros_to_env_pose, ros_to_env_velocity
from fw.simulators.ros_sync_bridge import RosSyncBridge, DEFAULT_ROSSYNC_PORT

# Heading change [deg] during the turn below which the direction is reported as unclear.
MIN_HEADING_CHANGE_DEG = 2.0

# Largest accepted difference between a command and its sensor at the end of a phase.
PROPELLER_TOLERANCE = 0.05     # fraction of the maximum propeller rate
RUDDER_TOLERANCE_DEG = 2.0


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
        [(x, y, heading [deg], r [deg/s])] per second.
    """

    ship = bridge.ship_interface
    for rudder in ship.getRudderControls():
        rudder.setDesiredAngle(float(rudder_deg))
    for prop in ship.getPropellerControls():
        prop.setDesiredRPS(float(propeller))

    track = []
    for _ in range(max(1, int(round(duration)))):
        bridge.math_model.simulateSeconds(1.0)
        t, x, y, hdg, u, v, r = _state(bridge)
        print(f"[{label}] t={t:9.3f} x={x:8.3f} y={y:7.3f} hdg={hdg:7.2f} deg "
              f"u={u:6.3f} v={v:6.3f} r={r:6.2f} deg/s")
        track.append((x, y, hdg, r))
    return track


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
            "The tank does not apply the RosSync commands. Another behaviour with a higher "
            "priority has control (B01_ACS.config: priority 800, RosSync 400); RosSync steers "
            "only while the ACS gives control (give_control autopilot). No rudder sign measured."
        )


def _wrap_deg(angle: float) -> float:
    """
    Angle [deg] wrapped to [-180, 180).
    """

    return (angle + 180.0) % 360.0 - 180.0


def _rudder_sign(track) -> float:
    """
    rudder_sign from the turn track: +1.0 if the heading turned to port, -1.0 to starboard.

    Raises:
        RuntimeError: Heading change too small, or the yaw rate or the track course
            disagreeing with it (a convention mismatch).
    """

    (xa, ya, ha, _), (xb, yb, _, _) = track[0], track[1]
    (xc, yc, _, _), (xd, yd, hd, _) = track[-2], track[-1]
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


def main() -> int:
    """
    Run the smoke test; see the module docstring. Returns the process exit code.
    """

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ip", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_ROSSYNC_PORT)
    parser.add_argument("--rudder-suffix", default="")
    parser.add_argument("--propeller-suffix", default="")
    parser.add_argument("--propeller", type=float, default=0.6, help="RosSync propeller value (fraction of max).")
    parser.add_argument("--rudder-deg", type=float, default=20.0, help="Positive RosSync rudder angle [deg].")
    parser.add_argument("--straight", type=float, default=10.0, help="Straight run [s] before the turn.")
    parser.add_argument("--turn", type=float, default=10.0, help="Turn duration [s], at least 4.")
    args = parser.parse_args()
    if args.rudder_deg <= 0.0:
        parser.error("--rudder-deg must be positive.")
    if args.turn < 4.0:
        parser.error("--turn must be at least 4 s.")

    logging.basicConfig(level=logging.INFO)
    bridge = RosSyncBridge(ShipModel.B01, remote_ip=args.ip, remote_port=args.port,
                           rudder_sensor_suffix=args.rudder_suffix,
                           propeller_sensor_suffix=args.propeller_suffix)
    try:
        bridge.reset()

        t0, wall0 = bridge.current_time(), time.monotonic()
        bridge.math_model.simulateSeconds(2.0)
        print(f"Tank time {bridge.current_time() - t0:.3f} s over {time.monotonic() - wall0:.3f} s wall-clock.")

        bridge.engage()
        _hold(bridge, 0.0, args.propeller, args.straight, "straight")
        _check_commands_applied(bridge, 0.0, args.propeller, "straight")
        track = _hold(bridge, args.rudder_deg, args.propeller, args.turn, "turn")
        _check_commands_applied(bridge, args.rudder_deg, args.propeller, "turn")
        bridge.release()

        sign = _rudder_sign(track)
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
