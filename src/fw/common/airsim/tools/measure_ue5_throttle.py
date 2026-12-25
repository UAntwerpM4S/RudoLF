"""
Measure how the UE5 ship's speed responds to throttle and brake.

For each throttle value the ship starts at rest at its current position, sails straight
ahead with that throttle, and is braked and put back. UE5's brake has little effect, so
stopping takes up to about 220 s of simulated time; a warning is printed if the ship is
still moving. Finally it coasts from full speed without throttle or brake.

Usage (UE5 running, nothing else controlling the ship, from src/):
    python -m fw.common.airsim.tools.measure_ue5_throttle [--seconds 60]

Prints the speed over time and writes exports/ue5_throttle_<time>.csv: phase, throttle,
brake, simulated time in the phase [s] and speed [m/s].
"""

from __future__ import annotations

import csv
import time
import argparse

from pathlib import Path
from datetime import datetime

from airsim.communication.airsim_bridge import AirSimBridge
from airsim.communication.control_mapping import build_car_controls
from airsim.config.airsim_config import AirSimConfig, get_airsim_config
from fw.common.airsim.tools.angles import yaw_from_quaternion

_SIMULATION_SPEED = 10.0
_STEP_S = 2.0
_STEP_TIMEOUT_S = 5.0
_STOPPED_SPEED_MS = 0.1
_MAX_BRAKING_S = 300.0


def _advance(bridge: AirSimBridge) -> None:
    """
    One timed step.

    Raises:
        RuntimeError: If UE5 does not pause again.
    """

    bridge.continue_for_time(_STEP_S)
    deadline = time.perf_counter() + _STEP_TIMEOUT_S
    while not bridge.is_paused():
        if time.perf_counter() > deadline:
            raise RuntimeError("UE5 did not pause again after a timed step; see diagnose_ue5_stepping.")
        time.sleep(0.002)


def run_phase(bridge: AirSimBridge, name: str, throttle: float, brake: float, seconds: float,
              until_stopped: bool = False) -> list[tuple]:
    """
    Hold the controls for the given simulated time, or until the ship lies still.
    Returns rows (phase, throttle, brake, time, speed), the first at time 0.
    """

    bridge.set_controls(build_car_controls(bridge.airsim, steering=0.0, throttle=throttle, brake=brake))
    speed = float(bridge.get_car_state().speed)
    rows = [(name, throttle, brake, 0.0, speed)]
    while rows[-1][3] < seconds and not (until_stopped and abs(speed) <= _STOPPED_SPEED_MS):
        _advance(bridge)
        speed = float(bridge.get_car_state().speed)
        rows.append((name, throttle, brake, rows[-1][3] + _STEP_S, speed))
    if until_stopped and abs(speed) > _STOPPED_SPEED_MS:
        print(f"WARNING: still {speed:.2f} m/s after '{name}'; the next phase does not start at rest.")
    return rows


def _report(rows: list[tuple]) -> None:
    """
    Print the speed at a few moments of one phase.
    """

    moments = (0, 4, 10, 20, 40, 60, 80, 100, 120, 200)
    speeds = "  ".join(f"{t:.0f}s {v:5.2f}" for _, _, _, t, v in rows if t in moments or t == rows[-1][3])
    print(f"{rows[0][0]:18s} {speeds}")


def measure(bridge: AirSimBridge, throttles: list[float], seconds: float) -> list[tuple]:
    """
    All phases; see the module docstring.
    """

    bridge.set_simulation_speed(_SIMULATION_SPEED)
    bridge.set_pause(True)
    pose = bridge.get_vehicle_pose()
    start = (float(pose.position.x_val), float(pose.position.y_val), float(pose.position.z_val),
             float(yaw_from_quaternion(pose.orientation)))
    result = run_phase(bridge, "stop first", 0.0, 1.0, _MAX_BRAKING_S, until_stopped=True)
    for throttle in throttles:
        bridge.set_pose(*start)
        rows = run_phase(bridge, f"throttle {throttle:g}", throttle, 0.0, seconds)
        _report(rows)
        result += rows
        rows = run_phase(bridge, f"brake after {throttle:g}", 0.0, 1.0, _MAX_BRAKING_S, until_stopped=True)
        _report(rows)
        result += rows
    bridge.set_pose(*start)
    result += run_phase(bridge, "full ahead", 1.0, 0.0, 20.0)
    rows = run_phase(bridge, "coast from full", 0.0, 0.0, 120.0)
    _report(rows)
    result += rows
    run_phase(bridge, "stop last", 0.0, 1.0, _MAX_BRAKING_S, until_stopped=True)
    bridge.set_pose(*start)
    return result


def main() -> int:
    """
    Measure, save and restore UE5. Returns the exit code.
    """

    parser = argparse.ArgumentParser(description="Measure the UE5 ship's speed response to throttle and brake.")
    parser.add_argument("--throttles", type=float, nargs="+", default=[0.0, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--seconds", type=float, default=60.0, help="Simulated time per throttle value [s].")
    args = parser.parse_args()

    bridge = AirSimBridge(AirSimConfig(**get_airsim_config()))
    if not bridge.is_connected:
        print("Could not connect to UE5.")
        return 1
    print("Speed [m/s] over simulated time:")
    try:
        rows = measure(bridge, args.throttles, args.seconds)
    finally:
        bridge.disconnect()
    path = Path("exports") / f"ue5_throttle_{datetime.now():%Y%m%dT%H%M%S}.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("phase", "throttle", "brake", "time_s", "speed_ms"))
        writer.writerows(rows)
    print(f"Saved to {path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
