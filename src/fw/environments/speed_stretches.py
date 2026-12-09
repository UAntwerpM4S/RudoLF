"""
Visualization target speed from stretches along the trajectory.

A stretch (start, end, speed [m/s]) holds its speed between start and end.
Positions are in the sailing direction (PySimEnv mirrors the trajectory
distances when the ship sails the trajectory CSV backwards). Ramps lie outside
the stretches, so the stretch speed is reached at its start: the target changes
linearly over ramp_down_m where it drops and over ramp_up_m where it rises.
Between two stretches too close for both ramps the target ramps directly from
one speed to the other across the gap. Where stretches overlap the lowest speed
applies; touching stretches change speed at their common boundary.
"""

from typing import List, Optional, Sequence, Tuple

Stretch = Tuple[float, float, float]


def resolve_stretches(stretches: Sequence[Sequence[float]]) -> List[Stretch]:
    """
    Non-overlapping stretches sorted by start: where stretches overlap the
    lowest speed applies; adjacent pieces with the same speed are merged.

    Args:
        stretches: (start, end, speed) with start < end.
    """

    bounds = sorted({float(b) for s in stretches for b in s[:2]})
    pieces: List[Stretch] = []
    for a, b in zip(bounds, bounds[1:]):
        speeds = [float(s[2]) for s in stretches if s[0] <= a and s[1] >= b]
        if not speeds:
            continue
        speed = min(speeds)
        if pieces and pieces[-1][1] == a and pieces[-1][2] == speed:
            pieces[-1] = (pieces[-1][0], b, speed)
        else:
            pieces.append((a, b, speed))
    return pieces


def _lerp(v0: float, v1: float, fraction: float) -> float:
    """
    Linear interpolation from v0 (fraction 0) to v1 (fraction 1).
    """

    return v0 + (v1 - v0) * fraction


def stretch_target_speed(position: float, stretches: Sequence[Stretch], ramp_down_m: float,
                         ramp_up_m: float, base_speed: float) -> float:
    """
    Target speed [m/s] at `position` (sailing direction).

    Args:
        position: Position [m] in the sailing direction.
        stretches: Output of resolve_stretches, in the same coordinate.
        ramp_down_m: Ramp length [m] where the target drops (0: steps).
        ramp_up_m: Ramp length [m] where the target rises (0: steps).
        base_speed: Target speed outside the stretches and their ramps.
    """

    def ramp(v_from: float, v_to: float) -> float:
        """
        Ramp length for a change from v_from to v_to.
        """

        return ramp_down_m if v_to < v_from else ramp_up_m

    previous: Optional[Stretch] = None
    following: Optional[Stretch] = None
    for stretch in stretches:
        start, end, speed = stretch
        if start <= position <= end:
            return speed
        if end < position:
            previous = stretch
        elif following is None:
            following = stretch

    leave = ramp(previous[2], base_speed) if previous is not None else 0.0
    approach = ramp(base_speed, following[2]) if following is not None else 0.0
    if previous is not None and following is not None:
        gap = following[0] - previous[1]
        if gap < leave + approach:
            return _lerp(previous[2], following[2], (position - previous[1]) / gap)
    if previous is not None and position - previous[1] < leave:
        return _lerp(previous[2], base_speed, (position - previous[1]) / leave)
    if following is not None and following[0] - position < approach:
        return _lerp(base_speed, following[2], 1.0 - (following[0] - position) / approach)
    return base_speed
