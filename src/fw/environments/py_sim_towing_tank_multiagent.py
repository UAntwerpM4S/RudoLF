"""
Polar rangefinder collision avoidance environment of the towing tank:
PolarRangefinderMixin on PySimTowingTankColavBaseEnv, with the tank's handover
gating and the frozen path-following observation slice.
"""

import logging
import numpy as np

from typing import Optional, Sequence
from fw.ships.ship_factory import ShipModel
from fw.dynamics.dynamics_model import Model
from fw.environments.colav.polar_mixin import PolarConfig, PolarRangefinderMixin
from fw.environments.py_sim_towing_tank_colav_base import PySimTowingTankColavBaseEnv

logger = logging.getLogger(__name__)

# Polar settings of the towing tank (model scale; axes in m). polar_obs_max differs
# from the Western Scheldt's scaling (open question).
TOWING_TANK_POLAR = PolarConfig(
    polar_max_range=100.0,
    polar_obs_max=0.1 * 100.0 / 2,
    distance_penalty_start=50.0,
    distance_penalty_peak=5.0,
    distance_penalty_max=5.0,
    handover_gating=True,
    frozen_path_following_slice=True,
    eval_overtaking_ts_v=(0.4, 0.6),
    eval_headon_ts_v=(0.6, 1.0),
    plot_axis_divisor=1,
    plot_axis_label_suffix="",
)


class PySimTowingTankMultiAgentEnv(PolarRangefinderMixin, PySimTowingTankColavBaseEnv):
    """
    Collision avoidance environment of the towing tank with polar rangefinder
    observations (see PolarRangefinderMixin).
    """

    POLAR_CONFIG: PolarConfig = TOWING_TANK_POLAR

    def __init__(
            self,
            render_mode: Optional[str] = "human",
            time_step: float = 1,
            max_steps: int = 1500,
            verbose: Optional[bool] = None,
            ship_pos: Optional[np.ndarray] = None,
            target_pos: Optional[np.ndarray] = None,
            overall_contour: Optional[str] = None,
            depth_contour: Optional[str] = None,
            trajectory: Optional[str] = None,
            dynamics_model: Optional[Model] = Model.UGENT_B01_SURROGATE,
            ship_model: Optional[ShipModel] = ShipModel.B01,
            wind: bool = False,
            current: bool = False,
            ugent_surrogate_config: Optional[dict] = None,
            ugent_b01_surrogate_config: Optional[dict] = None,
            enable_obstacles: bool = True,
            enable_variable_ship_size: bool = False,
            evaluate: bool = False,
            include_scenario_one_hot: bool = False,
            # Scenario configuration (passed to base)
            scenario_types: Optional[Sequence[str]] = ("head-on",),
            scenario_probs: Optional[Sequence[float]] = (1.0,),
            obstacle_population: Optional[Sequence[int]] = (1,),
            obstacle_weights: Optional[Sequence[float]] = (1.0,),
            scenario_obstacle_level: Optional[str] = "episode",
            ground_truth_classification: bool = True,
            # Focused-encounter training configuration
            focused_encounter_mode: bool = True,
            train_encounter_prob: float = 1.0,
            train_encounter_cooldown: int = 1,
            eval_encounter_prob: float = 1.0,
            eval_encounter_cooldown: int = 1,
            post_encounter_steps: int = 1,
            pathfollowing_encounter_steps: int = 1,
            skip_tail_segments: int = 1,
            random_segment_start: bool = True,
            minimal_path_render: bool = False,
            # Towing tank (only used when dynamics_model == Model.ROS_SYNC)
            fh_bridge: Optional[object] = None,
            ros_sync_config: Optional[dict] = None,
            **kwargs,
    ) -> None:
        """
        Args:
            render_mode: Rendering mode; "human" (default) draws every step, None
                draws nothing (e.g. the real towing tank, which runs in real time).
            time_step: Simulation time step (s).
            max_steps: Maximum steps per episode.
            verbose: Not used (stored only).
            ship_pos: Initial own-ship position.
            target_pos: Target position.
            overall_contour, depth_contour, trajectory: Map/path CSV files.
            dynamics_model: Model.UGENT_B01_SURROGATE or Model.ROS_SYNC.
            ship_model: Ship model; must be model scale.
            wind: Must be False (not used in the towing tank).
            current: Must be False (not used in the towing tank).
            ugent_surrogate_config: Ignored (shared env interface).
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
            scenario_obstacle_level: "episode" (default) or "step" level
                spawning; None gives "step".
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
            skip_tail_segments: No effect (see random_segment_start).
            random_segment_start: No effect: tank episodes always start at the
                route start.
            minimal_path_render: Simplified path rendering.
            fh_bridge: RosSyncBridge, required for Model.ROS_SYNC (the real towing
                tank), ignored otherwise.
            ros_sync_config: Model.ROS_SYNC configuration (see PySimTowingTankEnv).
            **kwargs: Not used; any keys are logged as ignored.
        """

        if kwargs:
            logger.warning(
                "%s: ignoring unsupported argument(s) %s (not implemented yet).",
                type(self).__name__, sorted(kwargs),
            )

        # Fresh lists per instance; None is passed on unchanged.
        scenario_types = None if scenario_types is None else list(scenario_types)
        scenario_probs = None if scenario_probs is None else list(scenario_probs)
        obstacle_population = None if obstacle_population is None else list(obstacle_population)
        obstacle_weights = None if obstacle_weights is None else list(obstacle_weights)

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
            fh_bridge=fh_bridge,
            ros_sync_config=ros_sync_config,
        )

        self._init_polar_after_base()


# Short name for this module's env
PySimColavEnv = PySimTowingTankMultiAgentEnv
