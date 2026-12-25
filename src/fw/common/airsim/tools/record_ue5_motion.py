"""
Record the vehicle's motion in UE5 at every frame while a replay runs.

The replay's own telemetry has about 10 samples per second, each taken right after a
pose update, so it misses what happens between frames. This only reads: it uses its
own connection and changes nothing in UE5.

Usage (while the replay runs, in a second terminal, from src/):
    python -m fw.common.airsim.tools.record_ue5_motion [--seconds 40]

Writes exports/ue5_motion_<time>.csv: wall time [s], position [m] and roll, pitch, yaw [deg].
"""

from __future__ import annotations

import csv
import time
import math
import argparse

from pathlib import Path
from typing import Any
from datetime import datetime

from airsim.config.airsim_config import get_airsim_config

_POLL_INTERVAL_S = 0.004


def _pose_row(pose: Any) -> tuple[float, ...]:
    """
    (x, y, z, roll, pitch, yaw) of an AirSim pose, angles in degrees.
    """

    p, q = pose.position, pose.orientation
    w, x, y, z = q.w_val, q.x_val, q.y_val, q.z_val
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return (float(p.x_val), float(p.y_val), float(p.z_val),
            math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


def record(client: Any, seconds: float) -> list[tuple[float, ...]]:
    """
    Poll the vehicle pose for the given time; a row (time, pose) for each change.
    """

    rows: list[tuple[float, ...]] = []
    start = time.perf_counter()
    while (now := time.perf_counter() - start) < seconds:
        row = _pose_row(client.simGetVehiclePose())
        if not rows or row != rows[-1][1:]:
            rows.append((now, *row))
        time.sleep(_POLL_INTERVAL_S)
    return rows


def main() -> int:
    """
    Record, save and summarize. Returns the exit code.
    """

    parser = argparse.ArgumentParser(description="Record the vehicle's motion in UE5 at every frame.")
    parser.add_argument("--seconds", type=float, default=40.0, help="Recording time [s].")
    args = parser.parse_args()

    import cosysairsim

    config = get_airsim_config()
    client = cosysairsim.CarClient(ip=config.get("ip", "") or "127.0.0.1", port=int(config.get("port", 41451)))
    print(f"Recording {args.seconds:g} s ...")
    rows = record(client, args.seconds)
    path = Path("exports") / f"ue5_motion_{datetime.now():%Y%m%dT%H%M%S}.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("time_s", "x", "y", "z", "roll_deg", "pitch_deg", "yaw_deg"))
        writer.writerows(rows)
    print(f"{len(rows)} poses saved to {path.resolve()}")
    for name, column in (("height [m]", 3), ("roll [deg]", 4), ("pitch [deg]", 5)):
        values = [row[column] for row in rows]
        jumps = [abs(b - a) for a, b in zip(values, values[1:])]
        if jumps:
            print(f"  {name:12s} range {max(values) - min(values):.3f}, largest jump {max(jumps):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
