"""
The legacy COLAV profile (config key colav_profile = "legacy"): the path-following part
of the Western Scheldt COLAV envs as existing COLAV policies were trained with.

LegacyColavProfile goes in front of a COLAV env class built on PySimEnv:

    class PySimColavLegacyPolarEnv(LegacyColavProfile, PySimColavPolarEnv)
    class PySimColavPlannerEnv(LegacyColavProfile, PySimColavBaseEnv)

It overrides only what differs from PySimEnv; the settings belong together, as no policy
was trained on a mix of both profiles.
"""

import numpy as np

from typing import Optional
from fw.environments.core import geometry
from fw.environments.core.world import WESTERN_SCHELDT_LEGACY_COLAV, WorldConfig
from fw.environments.core.observations import LegacyColavObs, ObservationStrategy


class LegacyColavProfile:
    """
    Legacy path-following behaviour: the 12-feature observation with a 10 km distance
    range, a start at 0 m/s, the fixed reward weights and no UGent bank forces.
    """

    WORLD: WorldConfig = WESTERN_SCHELDT_LEGACY_COLAV
    OBSERVATION: ObservationStrategy = LegacyColavObs()
    USES_BANK_DISTANCES: bool = False

    # Set by the path-following env; declared without a value on purpose, for type checkers only.
    performed_action: np.ndarray

    def _start_speed(self) -> float:
        """
        Always 0 m/s; initial_speed is not used.
        """

        return 0.0

    def _check_initial_speed(self, value: float) -> None:
        """
        No check: initial_speed is not used.
        """

    def get_keel_clearance(self, pos: Optional[np.ndarray] = None) -> float:
        """
        Always 0.0: no depth data.
        """

        return 0.0

    def _path_following_reward(self, *, velocity: float, target_velocity: float, heading_error: float,
                               cross_track_error: float, rudder_change: float, max_rudder_change: float,
                               **_: float) -> float:
        """
        Reward with fixed weights; reward_name and reward_weights are not used. Equal to
        Reward's default weights up to floating-point rounding, and kept so that legacy
        runs reproduce exactly.
        """

        rudder_angle = self.performed_action[0]     # float32, as before the profiles: reproduces legacy rewards exactly
        r_forward = - 1.25 * abs(target_velocity - velocity) / target_velocity
        r_heading_alignment = - 0.5 * abs(heading_error)
        r_cte = - 0.05 * cross_track_error
        r_rudder_angle_change = - 0.4 * (rudder_change / max_rudder_change) if rudder_change < max_rudder_change else -1
        r_rudder_angle = - 0.05 * (abs(rudder_angle) / 0.2) ** (2 if abs(rudder_angle) < 0.2 else 4)
        return 1 + ((r_forward + r_heading_alignment + r_cte + r_rudder_angle_change + r_rudder_angle) / 5)

    @staticmethod
    def _logarithmic_scaling(value: float, value_range: tuple, half_value: float = 10):
        """
        geometry.logarithmic_scaling; a value outside value_range raises ValueError
        (PySimEnv clamps it).
        """

        return geometry.logarithmic_scaling(value, value_range, half_value, clamp=False)

    @staticmethod
    def _reduce_path(path: np.ndarray, start_pos: np.ndarray, target_pos: Optional[np.ndarray] = None) -> np.ndarray:
        """
        geometry.reduce_path; without target_pos, a start_pos at the last point raises
        (PySimEnv walks the path backwards).
        """

        return geometry.reduce_path(path, start_pos, target_pos, walk_back_without_target=False)
