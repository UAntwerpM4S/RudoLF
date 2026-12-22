"""
Per-world settings of the ship navigation environments: the numbers that differ
between the Western Scheldt (full scale) and the towing tank (model scale). An env
class names its world in its WORLD class attribute and reads these values from
self.WORLD, so a subclass inherits them and one place holds each number.
"""

import numpy as np

from dataclasses import dataclass, field, replace
from typing import Dict, FrozenSet, Optional, Tuple

# Cut-off lines per depth-contour file: ((x0, y0), (x1, y1)) segments.
CutoffLines = Dict[str, Tuple[Tuple[Tuple[float, float], ...], ...]]

# Map cut-off edges of the Western Scheldt depth contour: the contour is clipped at
# the map edge while FH has water beyond it, so these are not real banks.
WESTERN_SCHELDT_CUTOFF_LINES: CutoffLines = {
    "env_Sche_250cm_no_scale.csv": (
        ((-10790.0, 9620.0), (-10770.0, 8760.0)),    # west end of the main channel
        ((-10810.0, 11880.0), (-10710.0, 12960.0)),  # north-west branch tip
        ((7992.0, -4640.0), (7992.0, -5320.0)),      # east (upstream) end
    ),
}


@dataclass(frozen=True)
class WorldConfig:
    """
    Distances [m], speeds [m/s] and file names of one world.

    Attributes:
        name: Short name, for logs.
        checkpoints_distance: Maximum checkpoint spacing (longer path segments are
            split); also sets the checkpoint-distance observation half-values and,
            times cross_track_termination_multiplier, the cross-track termination.
        max_checkpoints_distance: Upper end of the log-scaled distance and
            cross-track observations.
        cross_track_half_value: Cross-track error that maps to 0.5 in the observation.
        checkpoint_area_size: Radius of a checkpoint's circle.
        target_area_size: Radius of the target's circle.
        success_reward: Checkpoint 'reward' entry of the target.
        perpendicular_line_length: Length of each checkpoint's perpendicular line.
        heading_change_threshold: Heading change in one step [rad] that ends the episode.
        cross_track_termination_multiplier: See checkpoints_distance.
        min_grid_pos, max_grid_pos: Grid limits (start-position perturbation, plots).
        target_surge_velocity_ms: Target speed of the forward reward.
        default_overall_contour, default_depth_contour, default_trajectory: CSV
            files used when the env gets none.
        map_cutoff_lines: Map cut-off edges per depth-contour file (not banks).
        cutoff_line_tolerance: Distance within which a boundary segment matches a cut-off line.
        no_cutoff_contours: Depth contours whose every boundary edge is a real bank.
        default_reward_weights: Reward weights under a reward_weights argument; None
            keeps Reward's defaults (the Western Scheldt ones).
    """

    name: str
    checkpoints_distance: float
    max_checkpoints_distance: float
    cross_track_half_value: float
    checkpoint_area_size: float
    target_area_size: float
    success_reward: float
    perpendicular_line_length: float
    heading_change_threshold: float
    cross_track_termination_multiplier: float
    min_grid_pos: float
    max_grid_pos: float
    target_surge_velocity_ms: float
    default_overall_contour: str = "env_Sche_no_scale.csv"
    default_depth_contour: str = "env_Sche_250cm_no_scale.csv"
    default_trajectory: str = "trajectory_points_no_scale.csv"
    map_cutoff_lines: CutoffLines = field(default_factory=lambda: dict(WESTERN_SCHELDT_CUTOFF_LINES))
    cutoff_line_tolerance: float = 100.0
    no_cutoff_contours: FrozenSet[str] = frozenset()
    default_reward_weights: Optional[Dict[str, float]] = None


WESTERN_SCHELDT = WorldConfig(
    name="western_scheldt",
    checkpoints_distance=350,
    max_checkpoints_distance=2000,
    cross_track_half_value=50.0,
    checkpoint_area_size=5.0,
    target_area_size=7.0,
    success_reward=50.0,
    perpendicular_line_length=50.0,
    heading_change_threshold=np.pi / 2.0,
    cross_track_termination_multiplier=2.0,
    min_grid_pos=-11700,
    max_grid_pos=14500,
    target_surge_velocity_ms=4.0,
)

# The legacy COLAV profile (LegacyColavProfile) observes distances up to 10 km.
WESTERN_SCHELDT_LEGACY_COLAV = replace(WESTERN_SCHELDT, name="western_scheldt_legacy_colav",
                                       max_checkpoints_distance=10000)

# Model scale (B01, L = 4.32 m, about 1:25). checkpoints_distance is the Western Scheldt
# value (350 m for a 110 m ship) divided by about 25, so the observations see the same
# distances in ship lengths; the cross-track termination (2 x 14 m) is wider than the
# tank, so the bank check ends the episode first, as in the Western Scheldt.
# max_checkpoints_distance is 20 m (Marco, 15 Dec 2026; the scaled value was 80 m).
# cross_track_half_value: 50 m in the Western Scheldt (0.45 L), scaled the same way.
TOWING_TANK = WorldConfig(
    name="towing_tank",
    checkpoints_distance=14,
    max_checkpoints_distance=20,
    cross_track_half_value=2.0,
    checkpoint_area_size=1.0,
    target_area_size=1.0,
    success_reward=50.0,
    perpendicular_line_length=10.0,
    heading_change_threshold=np.pi / 2.0,
    cross_track_termination_multiplier=2.0,
    min_grid_pos=-10,
    max_grid_pos=150,
    target_surge_velocity_ms=0.8,
    # The tank is closed, so its long walls (on the bounding box) are not cut-offs.
    no_cutoff_contours=frozenset({"env_towing_tank_depth.csv"}),
    # Reward.DEFAULT_WEIGHTS are the Western Scheldt ones; a reward_weights argument
    # overrides these per component.
    default_reward_weights={
        "forward": -1.75,
        "heading_alignment": -0.5,
        "cross_track": -1.5,
        "rudder_change": 0.0,
        "rudder_angle": -0.05,
        "thrust_change": 0.0,
    },
)
