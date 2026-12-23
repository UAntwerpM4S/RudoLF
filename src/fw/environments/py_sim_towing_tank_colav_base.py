"""
Collision avoidance base environment of the towing tank: ColavMixin on
PySimTowingTankEnv. Subclasses add observations and reward shaping.

Class hierarchy (towing tank):
    PySimTowingTankEnv (path following in the tank)
      -> PySimTowingTankColavBaseEnv (ColavMixin: scenario + entity management)
          -> PySimTowingTankMultiAgentEnv (polar rangefinder approach)
"""

import numpy as np

from typing import Optional, Sequence
from fw.ships.ship_factory import ShipModel
from fw.dynamics.dynamics_model import Model
from fw.environments.py_sim_towing_tank import PySimTowingTankEnv
from fw.environments.colav.colav_mixin import ColavConfig, ColavMixin
from fw.collision_avoidance.towing_tank_scenario_classifier import ScenarioClassifier

# COLAV settings of the towing tank (model scale). Dynamic TS never spawn on the
# first 10 segments, may spawn up to the last one, and a head-on TS gets a 2 m
# lateral jitter. The overtaking TS spawns ahead and is overtaken, so it is slower
# than the own ship (0.3 .. 0.5 m/s). The TS radius range is 2 .. 3 m with or
# without enable_variable_ship_size.
TOWING_TANK_COLAV = ColavConfig(
    static_ship_radius=2,
    static_ship_radius_min=2.0,
    static_ship_radius_max=3.0,
    radius_max_needs_variable_size=False,
    static_ship_lateral_max=1.0,
    dynamic_spawn_skip_first_segments=10,
    dynamic_spawn_skip_last_segments=0,
    headon_lateral_jitter=2.0,
    os_nominal_speed=0.8,
    overtaking_ts_v_min=0.3,
    overtaking_ts_v_margin=0.3,
    headon_ts_v_spread=0.2,
    crossing_ts_v_min=1.0,
    crossing_ts_v_max=5.0,
    classifier_class=ScenarioClassifier,
)


class PySimTowingTankColavBaseEnv(ColavMixin, PySimTowingTankEnv):
    """
    Base collision avoidance environment of the towing tank (see ColavMixin):
    scenario generation, target-ship advancement, collision detection, scenario
    classification with COLREG tracking and CRI. With Model.ROS_SYNC, the episode
    hands control back to the tank as PySimTowingTankEnv does. Subclasses must
    override _calculate_colav_reward().
    """

    COLAV_CONFIG: ColavConfig = TOWING_TANK_COLAV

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
            dynamics_model: Optional[Model] = Model.UGENT_B01_SURROGATE,
            ship_model: Optional[ShipModel] = ShipModel.B01,
            wind: bool = False,
            current: bool = False,
            minimal_path_render: bool = False,
            ugent_surrogate_config: Optional[dict] = None,
            ugent_b01_surrogate_config: Optional[dict] = None,
            # COLAV configuration
            enable_obstacles: bool = True,
            enable_variable_ship_size: bool = False,
            encounter_range: float = 1000.0,
            evaluate: bool = False,
            # Scenario type configuration
            scenario_types: Optional[Sequence[str]] = ("head-on",),
            scenario_probs: Optional[Sequence[float]] = (1.0,),
            scenario_obstacle_level: Optional[str] = "episode",
            # Obstacle population configuration
            obstacle_population: Optional[list] = None,
            obstacle_weights: Optional[list] = None,
            # True: classifier locked to the builder's ground-truth label (geometric
            # classification only computed for metrics). False: pure geometric
            # classification, so its error rate can be measured.
            ground_truth_classification: bool = True,
            # Towing tank (only used when dynamics_model == Model.ROS_SYNC)
            fh_bridge: Optional[object] = None,
            ros_sync_config: Optional[dict] = None,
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
            dynamics_model: Model.UGENT_B01_SURROGATE or Model.ROS_SYNC.
            ship_model: Ship model; must be model scale.
            wind: Must be False (not used in the towing tank).
            current: Must be False (not used in the towing tank).
            minimal_path_render: Enables simplified path rendering.
            ugent_surrogate_config: Ignored (shared env interface).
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
            fh_bridge: RosSyncBridge, required for Model.ROS_SYNC, ignored otherwise
                (see PySimTowingTankEnv).
            ros_sync_config: Model.ROS_SYNC configuration (see PySimTowingTankEnv).
        """

        # Fresh lists per instance; None is passed on unchanged.
        scenario_types = None if scenario_types is None else list(scenario_types)
        scenario_probs = None if scenario_probs is None else list(scenario_probs)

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
            wind=wind,
            current=current,
            ugent_surrogate_config=ugent_surrogate_config,
            ugent_b01_surrogate_config=ugent_b01_surrogate_config,
            fh_bridge=fh_bridge,
            ros_sync_config=ros_sync_config,
        )

        self._init_colav_after_base()
