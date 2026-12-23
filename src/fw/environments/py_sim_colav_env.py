"""
Polar rangefinder collision avoidance environment of the Western Scheldt:
PolarRangefinderMixin on PySimColavBaseEnv, with the default (PySimEnv) or the legacy
path-following part (COLAV_PROFILES).
"""

import logging
import numpy as np

from fw.ships.ship_factory import ShipModel
from fw.dynamics.dynamics_model import Model
from fw.environments.py_sim_colav_base import PySimColavBaseEnv
from fw.environments.colav.legacy_profile import LegacyColavProfile
from fw.environments.colav.polar_mixin import PolarConfig, PolarRangefinderMixin
from typing import Dict, Optional, Sequence, Type

logger = logging.getLogger(__name__)

# Polar settings of the Western Scheldt (full scale; axes in km).
WESTERN_SCHELDT_POLAR = PolarConfig(
    polar_max_range=750.0,
    polar_obs_max=0.1 * 750.0 / 250,
    distance_penalty_start=100,
    distance_penalty_peak=40,
    distance_penalty_max=5.0,
    handover_gating=False,
    frozen_path_following_slice=False,
    eval_overtaking_ts_v=(1.0, 1.0),
    eval_headon_ts_v=None,
    plot_axis_divisor=1000,
    plot_axis_label_suffix=" [km]",
)


class PySimColavPolarEnv(PolarRangefinderMixin, PySimColavBaseEnv):
    """
    Collision avoidance environment of the Western Scheldt with polar rangefinder
    observations (see PolarRangefinderMixin).
    """

    POLAR_CONFIG: PolarConfig = WESTERN_SCHELDT_POLAR

    def __init__(
            self,
            render_mode: Optional[str] = None,
            time_step: float = 1,
            max_steps: int = 1500,
            verbose: Optional[bool] = None,
            ship_pos: Optional[np.ndarray] = None,
            target_pos: Optional[np.ndarray] = None,
            overall_contour: Optional[str] = None,
            depth_contour: Optional[str] = None,
            trajectory: Optional[str] = None,
            dynamics_model: Optional[Model] = Model.FOSSEN,
            ship_model: Optional[ShipModel] = ShipModel.MYZAKO_DEFAULT,
            wind: bool = False,
            current: bool = False,
            ugent_surrogate_config: Optional[dict] = None,
            ugent_b01_surrogate_config: Optional[dict] = None,
            enable_obstacles: bool = True,
            enable_variable_ship_size: bool = False,
            evaluate: bool = False,
            include_scenario_one_hot: bool = False,
            # Scenario configuration (passed to base)
            scenario_types: Optional[Sequence[str]] = None,
            scenario_probs: Optional[Sequence[float]] = None,
            obstacle_population: Optional[Sequence[int]] = None,
            obstacle_weights: Optional[Sequence[float]] = None,
            scenario_obstacle_level: Optional[str] = None,
            ground_truth_classification: bool = True,
            # Focused-encounter training configuration
            focused_encounter_mode: bool = True,
            train_encounter_prob: float = 1.0,
            train_encounter_cooldown: int = 150,
            eval_encounter_prob: float = 0.004,
            eval_encounter_cooldown: int = 500,
            post_encounter_steps: int = 150,
            pathfollowing_encounter_steps: int = 50,
            skip_tail_segments: int = 5,
            random_segment_start: bool = True,
            minimal_path_render: bool = False,
            # Path-following checks and reward (PySimEnv)
            enable_bank_collision_check: bool = True,
            enable_ukc_check: bool = True,
            reward_name: str = "default",
            reward_weights: Optional[Dict[str, float]] = None,
            **kwargs,
    ) -> None:
        """
        Args:
            render_mode: Rendering mode.
            time_step: Simulation time step (s).
            max_steps: Maximum steps per episode.
            verbose: Not used (stored only).
            ship_pos: Initial own-ship position.
            target_pos: Target position.
            overall_contour, depth_contour, trajectory: Map/path CSV files.
            dynamics_model: Vessel dynamics model.
            ship_model: Ship model.
            wind: Add 2 zero wind observation slots (no model here has wind).
            current: Add 2 zero current observation slots (as wind).
            ugent_surrogate_config: Config for Model.UGENT_SURROGATE, e.g.
                {"ukc_percent": 363}.
            ugent_b01_surrogate_config: Config for Model.UGENT_B01_SURROGATE,
                e.g. {"ukc_percent": 379}.
            enable_obstacles: Spawn obstacles / target ships.
            enable_variable_ship_size: Randomize ship sizes.
            evaluate: Evaluation mode.
            include_scenario_one_hot: Append a one-hot scenario encoding to the
                observation.
            scenario_types: Encounter scenario types.
            scenario_probs: Sampling probabilities per scenario type.
            obstacle_population: Possible obstacle counts.
            obstacle_weights: Sampling weights for obstacle_population.
            scenario_obstacle_level: "episode" or "step" level spawning
                (default "step").
            ground_truth_classification: Lock the classifier to the spawned
                scenario instead of geometric classification.
            focused_encounter_mode: One encounter per training episode, then
                truncate (shorter episodes, more balanced PF/encounter steps).
            train_encounter_prob: Per-step spawn probability in training.
            train_encounter_cooldown: Steps before an encounter may spawn
                (training).
            eval_encounter_prob: Per-step spawn probability in evaluation.
            eval_encounter_cooldown: Steps before an encounter may spawn
                (evaluation).
            post_encounter_steps: Path-following steps after an encounter before
                truncation (focused mode).
            pathfollowing_encounter_steps: Length of a sampled "path-following"
                encounter (focused mode).
            skip_tail_segments: Final path segments excluded as random start.
            random_segment_start: Start at a random path segment.
            minimal_path_render: Simplified path rendering.
            enable_bank_collision_check: Terminate on bank collision.
            enable_ukc_check: No effect here: only FH's keel clearance is checked,
                and FH is not supported.
            reward_name: Path-following reward profile name (not used by the legacy profile).
            reward_weights: Path-following reward weights (not used by the legacy profile).
            **kwargs: Not used; any keys are logged as ignored.
        """

        if kwargs:
            logger.warning(
                "%s: ignoring unsupported argument(s) %s (not implemented yet).",
                type(self).__name__, sorted(kwargs),
            )

        self._init_polar_state(
            include_scenario_one_hot=include_scenario_one_hot,
            focused_encounter_mode=focused_encounter_mode,
            train_encounter_prob=train_encounter_prob,
            train_encounter_cooldown=train_encounter_cooldown,
            eval_encounter_prob=eval_encounter_prob,
            eval_encounter_cooldown=eval_encounter_cooldown,
            post_encounter_steps=post_encounter_steps,
            pathfollowing_encounter_steps=pathfollowing_encounter_steps,
            skip_tail_segments=skip_tail_segments,
            random_segment_start=random_segment_start,
        )
        scenario_obstacle_level, scenario_probs = self._polar_scenario_defaults(scenario_obstacle_level,
                                                                                scenario_probs)

        super().__init__(
            render_mode=render_mode,
            time_step=time_step,
            max_steps=max_steps,
            verbose=verbose,
            ship_pos=ship_pos,
            target_pos=target_pos,
            overall_contour=overall_contour,
            depth_contour=depth_contour,
            trajectory=trajectory,
            dynamics_model=dynamics_model,
            ship_model=ship_model,
            wind=wind,
            current=current,
            ugent_surrogate_config=ugent_surrogate_config,
            ugent_b01_surrogate_config=ugent_b01_surrogate_config,
            enable_obstacles=enable_obstacles,
            enable_variable_ship_size=enable_variable_ship_size,
            encounter_range=self.polar_max_range,
            evaluate=evaluate,
            scenario_types=scenario_types,
            scenario_probs=scenario_probs,
            obstacle_population=obstacle_population,
            obstacle_weights=obstacle_weights,
            scenario_obstacle_level=scenario_obstacle_level,
            ground_truth_classification=ground_truth_classification,
            minimal_path_render=minimal_path_render,
            enable_bank_collision_check=enable_bank_collision_check,
            enable_ukc_check=enable_ukc_check,
            reward_name=reward_name,
            reward_weights=reward_weights,
        )

        self._init_polar_after_base()


class PySimColavLegacyPolarEnv(LegacyColavProfile, PySimColavPolarEnv):
    """
    PySimColavPolarEnv as existing COLAV policies were trained with (LegacyColavProfile).
    """

    @property
    def type_name(self) -> str:
        """
        str: "PySimColavPolarEnv", so plot files and summaries keep the name they had before the profiles.
        """

        return PySimColavPolarEnv.__name__


# Backwards-compatible alias
PySimColavEnv = PySimColavPolarEnv

# Values of the config key 'colav_profile' and their env class.
COLAV_PROFILES: Dict[str, Type[PySimColavPolarEnv]] = {
    "default": PySimColavPolarEnv,
    "legacy": PySimColavLegacyPolarEnv,
}


def colav_env_class(profile: str) -> Type[PySimColavPolarEnv]:
    """
    The env class of a 'colav_profile' value.

    Raises:
        ValueError: Unknown profile.
    """

    if not isinstance(profile, str) or profile not in COLAV_PROFILES:
        raise ValueError(f"'colav_profile' must be one of {sorted(COLAV_PROFILES)}, got {profile!r}.")
    return COLAV_PROFILES[profile]
