"""
Collision avoidance base environment of the Western Scheldt: ColavMixin on PySimEnv. Subclasses add observations and
reward shaping.

Class hierarchy:
    PySimEnv (path following)
      -> PySimColavBaseEnv (ColavMixin: scenario + entity management)
          -> PySimColavPolarEnv (rangefinder approach)
              -> PySimColavLegacyPolarEnv (LegacyColavProfile)
          -> PySimColavPlannerEnv (replanner approach, LegacyColavProfile)
"""

import numpy as np

from fw.ships.ship_factory import ShipModel
from fw.dynamics.dynamics_model import Model
from fw.environments.py_sim_env import PySimEnv
from fw.configuration.wind_current import OFF, ZEROS, WindCurrentSpec
from fw.environments.colav.colav_mixin import ColavConfig, ColavMixin
from fw.collision_avoidance.scenario_classifier import ScenarioClassifier
from typing import Dict, Optional, Sequence

# COLAV settings of the Western Scheldt (full scale). The spawn rules are
# ScenarioBuilder's defaults.
WESTERN_SCHELDT_COLAV = ColavConfig(
    static_ship_radius=20,
    static_ship_radius_min=20.0,
    static_ship_radius_max=40.0,
    radius_max_needs_variable_size=True,
    static_ship_lateral_max=100.0,
    dynamic_spawn_skip_first_segments=2,
    dynamic_spawn_skip_last_segments=5,
    headon_lateral_jitter=0.0,
    os_nominal_speed=2.0,
    overtaking_ts_v_min=1.0,
    overtaking_ts_v_margin=0.3,
    headon_ts_v_spread=0.0,
    crossing_ts_v_min=1.0,
    crossing_ts_v_max=5.0,
    classifier_class=ScenarioClassifier,
)


class PySimColavBaseEnv(ColavMixin, PySimEnv):
    """
    Base collision avoidance environment of the Western Scheldt (see ColavMixin):
    scenario generation, target-ship advancement, collision detection, scenario
    classification with COLREG tracking and CRI. Subclasses must override
    _calculate_colav_reward().
    """

    COLAV_CONFIG: ColavConfig = WESTERN_SCHELDT_COLAV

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
            minimal_path_render: bool = False,
            ugent_surrogate_config: Optional[dict] = None,
            ugent_b01_surrogate_config: Optional[dict] = None,
            # COLAV configuration
            enable_obstacles: bool = True,
            enable_variable_ship_size: bool = False,
            encounter_range: float = 500.0,
            evaluate: bool = False,
            # Scenario type configuration
            scenario_types: Optional[Sequence[str]] = None,
            scenario_probs: Optional[Sequence[float]] = None,
            scenario_obstacle_level: Optional[str] = None,
            # Obstacle population configuration
            obstacle_population: Optional[Sequence[int]] = None,
            obstacle_weights: Optional[Sequence[float]] = None,
            # True: classifier locked to the builder's ground-truth label (geometric
            # classification only computed for metrics). False: pure geometric
            # classification, so its error rate can be measured.
            ground_truth_classification: bool = True,
            # Path-following checks and reward (PySimEnv)
            enable_bank_collision_check: bool = True,
            enable_ukc_check: bool = True,
            reward_name: str = "default",
            reward_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        """
        Args:
            render_mode: Rendering mode for the environment.
            time_step: Simulation time step in seconds.
            max_steps: Maximum number of simulation steps per episode.
            verbose: Not used (stored only).
            ship_pos: Initial own-ship position; (5, 5) if None.
            target_pos: Target position; the trajectory's last point if None.
            overall_contour: Overall contour file.
            depth_contour: Depth contour file.
            trajectory: Trajectory file.
            dynamics_model: Vessel dynamics model.
            ship_model: Ship specification model.
            wind: Add 2 zero wind observation slots (no model here has wind).
            current: Add 2 zero current observation slots (as wind).
            minimal_path_render: Enables simplified path rendering.
            ugent_surrogate_config: Configuration for the UGent surrogate
                (Model.UGENT_SURROGATE), e.g. {"ukc_percent": 363}.
            ugent_b01_surrogate_config: Configuration for the UGent B01 model-scale
                surrogate (Model.UGENT_B01_SURROGATE), e.g. {"ukc_percent": 379}.
            enable_obstacles: Enables obstacle generation.
            enable_variable_ship_size: Enables randomized target ship sizes.
            encounter_range: Distance within which encounters become active.
            evaluate: Enables evaluation mode.
            scenario_types: Available encounter scenario types.
            scenario_probs: Sampling probabilities for scenario types.
            scenario_obstacle_level: "episode" (default) or "step": when obstacles
                are generated.
            obstacle_population: Available obstacle counts.
            obstacle_weights: Sampling weights for obstacle counts.
            ground_truth_classification: Use scenario-builder labels instead of
                geometric classification for reward shaping and the one-hot.
            enable_bank_collision_check: Terminate on bank collision.
            enable_ukc_check: No effect here: only FH's keel clearance is checked,
                and FH is not supported.
            reward_name: Path-following reward profile name (not used by the legacy profile).
            reward_weights: Path-following reward weights (not used by the legacy profile).

        Raises:
            RuntimeError: Model.UANTWERP or Model.FH_TABULAR (not supported yet).
        """

        if dynamics_model in (Model.UANTWERP, Model.FH_TABULAR):
            raise RuntimeError(
                f"{type(self).__name__} (collision-avoidance envs) does not support {dynamics_model} yet; "
                f"use PySimEnv for UANTWERP / FH_TABULAR, or pick another dynamics model / profile."
            )

        self.wind = bool(wind)
        self.current = bool(current)
        self.minimal_path_render = bool(minimal_path_render)

        self._init_colav_state(
            ground_truth_classification=ground_truth_classification,
            encounter_range=encounter_range,
            enable_variable_ship_size=enable_variable_ship_size,
            enable_obstacles=enable_obstacles,
            obstacle_population=obstacle_population,
            obstacle_weights=obstacle_weights,
            scenario_types=scenario_types,
            scenario_probs=scenario_probs,
            scenario_obstacle_level=scenario_obstacle_level,
            evaluate=evaluate,
        )

        super().__init__(
            render_mode=render_mode,
            time_step=time_step,
            max_steps=max_steps,
            verbose=verbose,
            start_pos=ship_pos,
            target_pos=target_pos,
            overall_contour=overall_contour,
            depth_contour=depth_contour,
            trajectory=trajectory,
            dynamics_model=dynamics_model,
            ship_model=ship_model,
            wind_current=WindCurrentSpec(observe_wind=ZEROS if self.wind else OFF,
                                         observe_current=ZEROS if self.current else OFF),
            ugent_surrogate_config=ugent_surrogate_config,
            ugent_b01_surrogate_config=ugent_b01_surrogate_config,
            enable_bank_collision_check=enable_bank_collision_check,
            enable_ukc_check=enable_ukc_check,
            reward_name=reward_name,
            reward_weights=reward_weights,
        )

        self._init_colav_after_base()
