"""
Check at which simulation speeds UE5's clock runs and timed steps end.

AirSimEnv training advances UE5 with simContinueForTime(), which UE5 times with its
own clock. For each speed this prints:
    clock      clock seconds per wall second while running (0 = stuck)
    re-paused  whether UE5 paused again after the timed step, and after how long
    simulated  clock seconds the step took, against the requested ones
    still      whether the vehicle then stays still (moved < 1 cm in 0.3 s)

Usage (UE5 in Play mode, from src/):
    python -m fw.common.airsim.tools.diagnose_ue5_stepping [--speeds 1 5 20] [--step 0.05]
"""

from __future__ import annotations

import time
import math
import argparse

from airsim.config.airsim_config import AirSimConfig, get_airsim_config
from airsim.communication.airsim_bridge import AirSimBridge, max_ue5_clock_speed

_REPAUSE_TIMEOUT_S = 5.0


def _timestamp(bridge: AirSimBridge) -> int:
    """
    UE5's telemetry timestamp [ns].
    """

    return int(bridge.get_car_state().timestamp)


def _position(bridge: AirSimBridge) -> tuple[float, float]:
    """
    Vehicle position (x, y) [m].
    """

    position = bridge.get_vehicle_pose().position
    return float(position.x_val), float(position.y_val)


def check_speed(bridge: AirSimBridge, speed: float, step_s: float) -> dict[str, float | bool]:
    """
    Measure one simulation speed; see the module docstring.
    """

    bridge.set_simulation_speed(speed)
    bridge.set_pause(False)
    time.sleep(0.2)
    wall_start, clock_start = time.perf_counter(), _timestamp(bridge)
    time.sleep(1.0)
    clock_rate = (_timestamp(bridge) - clock_start) / 1e9 / (time.perf_counter() - wall_start)

    bridge.set_pause(True)
    before = _timestamp(bridge)
    start = time.perf_counter()
    bridge.continue_for_time(step_s)
    repaused = bridge.is_paused()
    while not repaused and time.perf_counter() - start < _REPAUSE_TIMEOUT_S:
        time.sleep(0.001)
        repaused = bridge.is_paused()
    wall_s = time.perf_counter() - start
    simulated_s = (_timestamp(bridge) - before) / 1e9

    first = _position(bridge)
    time.sleep(0.3)
    second = _position(bridge)
    still = math.hypot(second[0] - first[0], second[1] - first[1]) < 0.01
    return {"clock_rate": clock_rate, "repaused": repaused, "wall_s": wall_s,
            "simulated_s": simulated_s, "still": still}


def main() -> int:
    """
    Run the check for each speed and restore UE5. Returns the exit code.
    """

    parser = argparse.ArgumentParser(description="Check UE5's clock and timed stepping per simulation speed.")
    parser.add_argument("--speeds", type=float, nargs="+", default=[1.0, 2.0, 5.0, 10.0, 20.0])
    parser.add_argument("--step", type=float, default=0.05, help="Requested step duration [s].")
    args = parser.parse_args()

    bridge = AirSimBridge(AirSimConfig(**get_airsim_config()))
    if not bridge.is_connected:
        print("Could not connect to UE5; start it in Play mode.")
        return 1
    print(f"UE5's clock is expected to run up to {max_ue5_clock_speed():.2f}x.")
    try:
        for speed in args.speeds:
            result = check_speed(bridge, speed, args.step)
            print(f"speed {speed:5g}x: clock {result['clock_rate']:8.3f} s/s | "
                  f"re-paused {str(result['repaused']):5s} after {result['wall_s'] * 1e3:6.0f} ms | "
                  f"simulated {result['simulated_s']:.3f} s of {args.step:g} s | still {result['still']}")
    finally:
        bridge.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
