import os
import math
import logging
import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import gymnasium as gym
import numpy as np

matplotlib.rcParams['figure.raise_window'] = False

from shapely.geometry import Polygon
from typing import Dict, List, Mapping, Optional, Tuple, Union, cast
from fw.environments.tools import create_checkpoints_from_simple_path
from fw.configuration.wind_current import ACTUAL, OFF, WindCurrentSpec, check_against_dynamics, spec_or_default
from fw.ships.ship_factory import (UGENT_SHIP_MODELS, create_ship, require_full_scale_ship,
                                   require_hull_coefficients, ShipModel)
from fw.environments.core.observations import CheckpointObs, ObservationStrategy
from fw.environments.wind_current_obs import normalize_wind_current
from fw.environments.core.world import WESTERN_SCHELDT, WorldConfig
from fw.simulators.ship_simulator import ShipSimulator
from fw.ships.actuator_model import ActuatorModel
from fw.ships.vessel_state import VesselState
from fw.environments.nav_env import ShipNavEnv
from fw.environments.core import geometry
from fw.reward.reward import Reward

from fw.dynamics.nomoto import Nomoto
from fw.dynamics.fossen import Fossen
from fw.dynamics.fossen_sway_flip import FossenSwayFlip
from fw.dynamics.dynamics_model import DynamicsBase, Model
from fw.dynamics.uantwerp_surrogate import RANDOM_CURRENT_SPEED_MAX, UAntwerpSurrogate
from fw.dynamics.ugent_b01_surrogate import UGentB01Surrogate
from fw.dynamics.fh_tabular_model import FhTabularModel
from fw.dynamics.ugent_surrogate import UGentSurrogate

logger = logging.getLogger(__name__)

# Episode outcomes counted as success: inside the final checkpoint circle, or
# across its perpendicular guidance line.
SUCCESS_OUTCOMES = ("target_reached", "target_passed")

# Module-level names of some WESTERN_SCHELDT values (PySimEnv.WORLD), for importers.
CHECKPOINTS_DISTANCE = WESTERN_SCHELDT.checkpoints_distance
PERPENDICULAR_LINE_LENGTH = WESTERN_SCHELDT.perpendicular_line_length
MAP_CUTOFF_LINES = WESTERN_SCHELDT.map_cutoff_lines
CUTOFF_LINE_TOLERANCE = WESTERN_SCHELDT.cutoff_line_tolerance

# Yaw-rate scale [rad/s] of policy files without a stored scale (see
# unstored_policy_yaw_rate_obs_scale).
UNSTORED_POLICY_YAW_RATE_OBS_SCALE = 0.04

# Scale [rad/s] of the observed yaw rate per dynamics model, covering the largest
# |yaw_rate| measured with that model (the simulator's yaw_rate_limits are far wider).
# A loaded policy brings the scale it was trained with (set_yaw_rate_obs_scale).
# FH and UA: myzako_full dataset, max 0.0365, p99.9 0.0304
# (fw.surrogate.compute_wind_current_obs_scales). Fossen and Nomoto: rudder and
# thrust sweeps over all their ship presets (max 0.060 and 0.144).
YAW_RATE_OBS_SCALES = {
    Model.FH_TABULAR: 0.04,
    Model.UANTWERP: 0.04,
    Model.FOSSEN: 0.07,
    Model.FOSSEN_SWAY_FLIP: 0.07,
    Model.NOMOTO: 0.15,
}

# UGent surrogate: per towing-tank UKC [%], from the same sweeps (max 0.054 at
# 363 %, 0.131 at 125 % where the ship turns on the spot at near-zero surge, and
# 0.053 at 43 %).
UGENT_YAW_RATE_OBS_SCALES = {
    363: 0.06,
    125: 0.14,
    43: 0.06,
}


def yaw_rate_obs_scale(dynamics: DynamicsBase, dynamics_model: Model, specs) -> float:
    """
    Observed yaw-rate scale [rad/s] of a PySimEnv.

    UGent surrogate: by its UKC. UGent B01 surrogate (model scale, only in an env
    that accepts model-scale ships): the simulator's yaw-rate limit, since no
    scale has been measured for a towing-tank env.

    Args:
        dynamics: The env's dynamics model instance.
        dynamics_model: Its Model family.
        specs: The ship's ShipSpecifications.

    Raises:
        ValueError: If there is no scale for the model (or the UGent UKC).
    """

    if dynamics_model == Model.UGENT_B01_SURROGATE:
        return float(specs.yaw_rate_limits[1])
    if dynamics_model == Model.UGENT_SURROGATE:
        ugent = cast(UGentSurrogate, dynamics)
        ukc_percent = ugent.coefficients.ukc_percent
        if ukc_percent not in UGENT_YAW_RATE_OBS_SCALES:
            raise ValueError(f"PySimEnv has no observed yaw-rate scale for the UGent surrogate at {ukc_percent} % UKC.")
        return UGENT_YAW_RATE_OBS_SCALES[ukc_percent]
    if dynamics_model not in YAW_RATE_OBS_SCALES:
        raise ValueError(f"PySimEnv has no observed yaw-rate scale for {dynamics_model}.")
    return YAW_RATE_OBS_SCALES[dynamics_model]


# Rendering constants
MAX_FIG_WIDTH = 1200
MAX_FIG_HEIGHT = 900
DPI = 100

# LOS look-ahead coefficient c, thesis Eq. (4.15) (default 0.5, p. 118). c >= 2 * w_los (= 1.0)
# avoids the brief reference swing away from a bend at the 2*Rk waypoint switch.
LOS_LOOKAHEAD_COEFF = 0.5

EPSILON = 1e-9



def calculate_perpendicular_lines(
        checkpoints: List[dict],
        line_length: float = PERPENDICULAR_LINE_LENGTH,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    geometry.calculate_perpendicular_lines with this module's PERPENDICULAR_LINE_LENGTH as default.
    """

    return geometry.calculate_perpendicular_lines(checkpoints, line_length)


class PySimEnv(ShipNavEnv):
    """
    Ship navigation environment on the Western Scheldt map (full scale).

    Dynamics: Fossen, FossenSwayFlip, Nomoto, UGentSurrogate, UAntwerpSurrogate,
    UGentB01Surrogate (model scale: only in a subclass with
    SUPPORTS_MODEL_SCALE_SHIPS), or the FH Simulator (Model.FH_TABULAR) through an
    externally built bridge (`fh_bridge`, kept as self._fh_sim; any object with
    FhSimBridge's interface, e.g. SimSyncBridge). With FH only normalized rudder and
    thrust are set, and each episode starts from FH's actual state after its reset.

    Wind and current follow a WindCurrentSpec (fw.configuration.wind_current,
    checked by resolve_wind_current before the env is built): observed wind
    and current get 2 features each (fw.environments.wind_current_obs), with
    the values the dynamics model simulates ("actual") or zeros. What is
    simulated is the dynamics model's (simulated_wind_current): the FH
    exercise, or the UAntwerp full_env source.
    """

    WORLD: WorldConfig = WESTERN_SCHELDT
    """
    Distances, speeds and files of the Western Scheldt (fw.environments.core.world).
    """

    OBSERVATION: ObservationStrategy = CheckpointObs()
    """
    13 checkpoint-based features, plus observed wind and current.
    """

    SUPPORTS_MODEL_SCALE_SHIPS: bool = False
    """
    False: the map, distances, speeds and rewards are full scale (Western
    Scheldt), so model-scale presets (ShipModel.B01) are refused at
    construction. A towing-tank environment sets this to True.
    """

    USES_BANK_DISTANCES: bool = True
    """
    True: the UGent surrogates get this map's bank distances (bank forces).
    """

    minimal_path_render: bool = False
    """
    True: draw only a faint path line, without checkpoints.
    """

    def __init__(
            self,
            render_mode: Optional[str] = None,
            time_step: float = 0.1,
            max_steps: int = 1500,
            verbose: Optional[bool] = None,
            start_pos: Optional[np.ndarray] = None,
            target_pos: Optional[np.ndarray] = None,
            overall_contour: Optional[str] = None,
            depth_contour: Optional[str] = None,
            trajectory: Optional[str] = None,
            dynamics_model: Optional[Model] = Model.FOSSEN,
            ship_model: Optional[ShipModel] = ShipModel.MYZAKO_DEFAULT,
            wind_current: Union[WindCurrentSpec, Mapping, None] = None,
            ua_surrogate_config: Optional[Dict] = None,
            ugent_surrogate_config: Optional[Dict] = None,
            ugent_b01_surrogate_config: Optional[Dict] = None,
            enable_bank_collision_check: bool = True,
            enable_ukc_check: bool = True,
            #Reward configuration
            reward_name: str = "default",
            reward_weights: Optional[Dict[str, float]] = None,
            # FH Simulator bridge (only used when dynamics_model == Model.FH_TABULAR)
            fh_bridge: Optional[object] = None,
            los_lookahead_coeff: float = LOS_LOOKAHEAD_COEFF,
    ) -> None:
        """
        Args:
            render_mode: 'human' for rendering, otherwise None.
            time_step: Simulation time step [s].
            max_steps: Maximum steps per episode (truncation).
            verbose: Not used (stored only).
            start_pos: Initial ship position (2-array); (5, 5) if None.
            target_pos: Target; the trajectory is cut to end here (default: its last point).
            overall_contour, depth_contour, trajectory: Map CSV file names (default
            env_Sche_no_scale.csv, env_Sche_250cm_no_scale.csv,
            trajectory_points_no_scale.csv).
            dynamics_model: Dynamics model.
            ship_model: Ship model (full scale).
            wind_current: Wind/current settings (observation and, for the
                UAntwerp full_env surrogate, its source), as a WindCurrentSpec
                or a 'wind_current' dict merged over the default; None = nothing
                observed and source "none" (with FH the bridge's exercise
                still decides what FH simulates).
            ua_surrogate_config: Model.UANTWERP config, e.g. {"preset": "tripoli_confined"}.
            ugent_surrogate_config: UGent config, e.g. {"ukc_percent": 363}.
            ugent_b01_surrogate_config: UGent B01 config, e.g. {"ukc_percent": 379}.
            enable_bank_collision_check: Terminate on bank collision.
            enable_ukc_check: Terminate on insufficient UKC (checked with FH only).
            reward_name: Reward profile name.
            reward_weights: Optional per-component reward weights.
            fh_bridge: FH bridge, required for Model.FH_TABULAR.
            los_lookahead_coeff: LOS look-ahead coefficient c, thesis Eq. (4.15).

        Raises:
            RuntimeError: Model.FH_TABULAR without fh_bridge.
            TypeError: wind_current of another type.
            ValueError: los_lookahead_coeff not positive and finite, or
                wind_current settings the dynamics model does not support.
        """

        self.wind_current: WindCurrentSpec = spec_or_default(wind_current)

        # FH bridge check first, so a missing bridge fails before expensive setup.
        self._fh_sim = None
        if dynamics_model == Model.FH_TABULAR:
            if fh_bridge is None:
                raise RuntimeError(
                    "Model.FH_TABULAR requires an externally constructed FH engine "
                    "bridge passed via `fh_bridge`. Construct one via "
                    "fw.simulators.fh_sim_bridge.FhSimBridge(...) (local math model) "
                    "or fw.simulators.sync_sim_bridge.SimSyncBridge(...) (realtime "
                    "simSync connection) before creating PySimEnv, or use a "
                    "non-FH_TABULAR dynamics_model for pure-Python simulation "
                    "without external dependencies."
                )
            self._fh_sim = fh_bridge

        super().__init__(render_mode)

        # Core parameters
        self.start_pos = start_pos
        self.overall_contour = overall_contour if overall_contour is not None else self.WORLD.default_overall_contour
        self.depth_contour = depth_contour if depth_contour is not None else self.WORLD.default_depth_contour
        self.trajectory = trajectory if trajectory is not None else self.WORLD.default_trajectory
        self.ship_model: ShipModel = ship_model if ship_model is not None else ShipModel.MYZAKO_DEFAULT
        if not self.SUPPORTS_MODEL_SCALE_SHIPS:
            require_full_scale_ship(self.ship_model, type(self).__name__)
        self.enable_bank_collision_check = bool(enable_bank_collision_check)
        self.enable_ukc_check = bool(enable_ukc_check)
        self.max_steps = int(max_steps)
        self.time_step = float(time_step)
        self.dynamics_model: Model = dynamics_model if dynamics_model is not None else Model.FOSSEN
        self.verbose = bool(verbose) if verbose is not None else False
        # LOS look-ahead coefficient c (los_guidance_heading); set before the first LOS call.
        self.los_lookahead_coeff = float(los_lookahead_coeff)
        if not (math.isfinite(self.los_lookahead_coeff) and self.los_lookahead_coeff > 0.0):
            raise ValueError(f"los_lookahead_coeff must be positive and finite, got {los_lookahead_coeff}.")
        self.previous_ship_pos = None
        self.previous_heading = None
        self.performed_action = None
        self.previous_action = None
        # Why the episode ended (episode log): SUCCESS_OUTCOMES, cross_track,
        # bank_or_ukc or heading_change (failures take precedence), max_steps
        # for truncation.
        self._episode_outcome: Optional[str] = None
        self._boundary_cache = None
        self._bank_lines_cache = None
        self.background = None
        self.dynamics: Optional[DynamicsBase] = None
        self.simulates_wind: bool = False
        self.simulates_current: bool = False
        self.ship_pos = None
        self._agent_state = None
        self.other_agent_states = {}

        #Reward configuration
        self.reward_name = str(reward_name)
        self.reward_weights = dict(reward_weights) if reward_weights is not None else None
        self.reward_calculator = Reward(
            reward_name=self.reward_name,
            reward_weights=self.reward_weights,
        )

        # RNG: environment-local RNG for reproducibility when seeded via reset()
        self._rng: np.random.Generator = np.random.default_rng()

        if start_pos is not None:
            self.initial_ship_pos = np.array(start_pos, dtype=np.float32)
        else:
            self.initial_ship_pos = np.array([5.0, 5.0], dtype=np.float32)

        self.randomization_scale = 1.0
        self.max_dist = np.sqrt(2) * float(self.WORLD.max_grid_pos)

        # Load environment static data and build checkpoints/polygons
        self._load_environment_data(target_pos)

        # State and control placeholders
        self.ship = create_ship(self.ship_model)
        self.phys_sim = self.create_simulator(ua_surrogate_config, ugent_surrogate_config, ugent_b01_surrogate_config)
        # Own scale of this env's dynamics model; a loaded policy may bring its own
        # (set_yaw_rate_obs_scale).
        self.own_yaw_rate_obs_scale = yaw_rate_obs_scale(self.dynamics, self.dynamics_model, self.ship.specifications)
        self.yaw_rate_obs_scale = self.own_yaw_rate_obs_scale
        # Yaw-rate scale [rad/s] of policy files without a stored scale: PySimEnv
        # observations of that size divided the yaw rate by 0.04 for every model.
        self.unstored_policy_yaw_rate_obs_scale = UNSTORED_POLICY_YAW_RATE_OBS_SCALE

        self._initialize_simulation()

        # The FH bridge initializes its math model from this state on the first reset().
        if self._fh_sim is not None:
            self._fh_sim.initial_vessel_state = self.phys_sim.state

        # Gym spaces
        self.action_space = gym.spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = self._initialize_observation_space()

        # Rendering flag
        self.initialize_plots = True


    # -----------------------
    # Initialization helpers
    # -----------------------
    def _check_initial_speed(self, value: float) -> None:
        """
        Refuse an initial_speed outside the ship's surge limits.
        """

        low, high = self.ship.specifications.surge_limits
        if not low <= value <= high:
            raise ValueError(f"{type(self).__name__}: initial_speed {value} m/s is outside the surge limits "
                             f"[{low}, {high}] m/s of ShipModel.{self.ship_model.name}.")

    def _check_initial_thrust(self, value: float) -> None:
        """
        Refuse an initial_thrust outside the ship's thrust limits.
        """

        ActuatorModel.require_start_thrust(value, self.ship.specifications)


    def _initialize_simulation(self) -> None:
        """
        Reset the episode state and place the ship at the start, heading toward the first checkpoint.
        """

        self.ship_pos = self.initial_ship_pos.copy()
        self.previous_ship_pos = self.initial_ship_pos.copy()
        self.checkpoint_index = 1
        self._choose_start_position()
        # LOS guidance index (thesis waypoint selection); after the start position,
        # which may set checkpoint_index. See los_guidance_heading.
        self._los_guidance_idx = self.checkpoint_index
        self._episode_outcome = None

        self.previous_heading = 0.0
        self.cross_error = 0.0
        self.step_count = 0
        self.ukc = 0.0

        # Set heading toward first checkpoint (safeguard if checkpoint list is short)
        if len(self.checkpoints) > self.checkpoint_index:
            direction_vector = self.checkpoints[self.checkpoint_index]['pos'] - self.ship_pos
            self.ship_heading = self.normalize_angle(self._safe_heading_from_vector(direction_vector))
        else:
            self.ship_heading = 0.0

        start_state = VesselState(
            terminated=False,
            truncated=False,
            x=self.ship_pos[0],
            y=self.ship_pos[1],
            heading=self.ship_heading,
            u=self._start_speed(), v=0.0, r=0.0)
        # Kept in double precision for the FH state sync's second reset.
        self._episode_start_thrust = self._start_thrust(start_state)
        self.phys_sim.reset(start_state, rng=self._rng, initial_thrust=self._episode_start_thrust)
        self._agent_state = self.phys_sim.state
        # Rudder at zero, thrust at the start thrust.
        self.performed_action = self.phys_sim.actuators.current_actuator_state.copy()
        self.previous_action = self.performed_action.copy()

        # Must follow phys_sim.reset(), else these describe the previous episode.
        self.heading_error = self._calculate_heading_error(self.los_guidance_heading(), self.phys_sim.state.heading)
        self.velocities = self.phys_sim.state.u

    def _choose_start_position(self) -> None:
        """
        Hook in _initialize_simulation(): may move the ship from initial_ship_pos, setting
        ship_pos, previous_ship_pos and checkpoint_index (COLAV: a random path segment).
        """

    def _start_speed(self) -> float:
        """
        Surge [m/s] an episode starts with.
        """

        return self.initial_speed

    def create_simulator(self, ua_surrogate_config: Optional[Dict]=None,
                         ugent_surrogate_config: Optional[Dict]=None,
                         ugent_b01_surrogate_config: Optional[Dict]=None):
        """
        Create the dynamics model for `self.dynamics_model` and wrap it in a ShipSimulator.

        Args:
            ua_surrogate_config: Configuration for the UA surrogate model.
            ugent_surrogate_config: Configuration for the UGent surrogate model.
            ugent_b01_surrogate_config: Configuration for the UGent B01 surrogate model.

        Returns:
            ShipSimulator using this env's ship and time step.

        Raises:
            ValueError: Ship not supported by the dynamics model, or wind_current
                settings the model does not support (check_against_dynamics).
            RuntimeError: Unknown dynamics model, or FH_TABULAR without a bridge.
        """

        if self.dynamics_model == Model.FOSSEN:
            require_hull_coefficients(self.ship_model, f"{type(self).__name__} with Model.FOSSEN")
            self.dynamics = Fossen(self.ship.specifications)
        elif self.dynamics_model == Model.FOSSEN_SWAY_FLIP:
            require_hull_coefficients(self.ship_model, f"{type(self).__name__} with Model.FOSSEN_SWAY_FLIP")
            self.dynamics = FossenSwayFlip(self.ship.specifications)
        elif self.dynamics_model == Model.NOMOTO:
            require_hull_coefficients(self.ship_model, f"{type(self).__name__} with Model.NOMOTO")
            self.dynamics = Nomoto(self.ship.specifications)
        elif self.dynamics_model == Model.UGENT_SURROGATE:
            # UGent's coefficients are identified for the Tripoli (UGENT_SHIP_MODELS).
            if self.ship_model not in UGENT_SHIP_MODELS:
                raise ValueError(
                    f"Model.UGENT_SURROGATE is identified for the Tripoli "
                    f"({sorted(m.name for m in UGENT_SHIP_MODELS)}), got ship_model={self.ship_model}."
                )
            self.dynamics = UGentSurrogate(self.ship.specifications, ugent_surrogate_config)
        elif self.dynamics_model == Model.UGENT_B01_SURROGATE:
            # The B01 coefficients are identified for the model-scale B01 only.
            if self.ship_model != ShipModel.B01:
                raise ValueError(
                    f"Model.UGENT_B01_SURROGATE is identified for ShipModel.B01 only, "
                    f"got ship_model={self.ship_model}."
                )
            self.dynamics = UGentB01Surrogate(self.ship.specifications, ugent_b01_surrogate_config)
        elif self.dynamics_model == Model.UANTWERP:
            # Rays are cast against this environment's own river polygon.
            self.dynamics = UAntwerpSurrogate(self.ship.specifications, ua_surrogate_config,
                                              ship_model=self.ship_model, ray_caster=self,
                                              wind_current_source=self.wind_current.wind)
        elif self.dynamics_model == Model.FH_TABULAR:
            # Guard for code paths that bypass __init__.
            if self._fh_sim is None:
                raise RuntimeError(
                    "FH Simulator engine (_fh_sim) is not available. "
                    "Model.FH_TABULAR requires a working FH Simulator installation."
                )
            self.dynamics = FhTabularModel(self.ship.specifications, self._fh_sim)
        else:
            raise RuntimeError(f"Unknown dynamics model {self.dynamics_model} specified.")

        if self.USES_BANK_DISTANCES and isinstance(self.dynamics, (UGentSurrogate, UGentB01Surrogate)):
            # Bound method, so deepcopy re-binds it to the copied env.
            self.dynamics.set_bank_distance_provider(self.bank_beam_distances)

        # Same rules as resolve_wind_current, also for a directly built env (errors only).
        check_against_dynamics(self.wind_current, self.dynamics)

        # Only a simulated current widens the surge limits by RANDOM_CURRENT_SPEED_MAX
        # (surge over ground); for the others it would lift their only speed limit.
        self.simulates_wind, self.simulates_current = self.dynamics.simulated_wind_current()
        sim_limits = None
        if self.simulates_current:
            low, high = (float(x) for x in self.ship.specifications.surge_limits)
            sim_limits = (low - RANDOM_CURRENT_SPEED_MAX, high + RANDOM_CURRENT_SPEED_MAX)
        return ShipSimulator(self.ship.specifications, self.dynamics, self.time_step, surge_limits=sim_limits)

    def set_yaw_rate_obs_scale(self, scale: Optional[float] = None) -> None:
        """
        Set the scale [rad/s] the observed yaw rate is divided by.

        A policy trained with another dynamics model brings the scale it was
        trained with, so a yaw rate gives the same observation as in training
        (e.g. validating a Fossen policy in FH). None restores this env's own
        scale (own_yaw_rate_obs_scale).

        Raises:
            ValueError: If scale is not positive and finite.
        """

        if scale is None:
            self.yaw_rate_obs_scale = self.own_yaw_rate_obs_scale
            return
        scale = float(scale)
        if not (np.isfinite(scale) and scale > 0.0):
            raise ValueError(f"yaw-rate observation scale must be positive and finite, got {scale}.")
        self.yaw_rate_obs_scale = scale

    def _surge_cap(self) -> float:
        """
        Scale [m/s] of the observed surge, following the observation layout only
        (same layout, same scale for every model): the ship's upper surge limit,
        raised by RANDOM_CURRENT_SPEED_MAX when the current is observed ("zeros"
        or "actual"; surge is over ground).
        """

        high = float(self.ship.specifications.surge_limits[1])
        return high + RANDOM_CURRENT_SPEED_MAX if self.wind_current.observe_current != OFF else high


    # -------------------------
    # Environment data loaders
    # -------------------------
    def _load_environment_data(self, target_pos: Optional[np.ndarray]) -> None:
        """
        Load the map contours and trajectory, and build the checkpoints (with perpendicular
        guidance lines) from start_pos to the target.

        Raises:
            FileNotFoundError: A required CSV file is missing.
            ValueError: A file has the wrong shape, or fewer than 2 checkpoints result.
            RuntimeError: A file cannot be parsed.
        """

        base_path = os.path.dirname(os.path.abspath(__file__))

        def load_csv_strict(name: str) -> np.ndarray:
            """
            Load a non-empty (N, 2) x, y CSV (one header row) from this module's directory.

            Raises:
                FileNotFoundError: The file does not exist.
                RuntimeError: The file cannot be parsed.
                ValueError: The data is not a non-empty (N, 2) array.
            """

            csv_path = os.path.join(base_path, name)
            try:
                data = np.loadtxt(csv_path, delimiter=',', skiprows=1)
            except FileNotFoundError as exc:
                raise FileNotFoundError(f"Missing required environment file: {csv_path}") from exc
            except Exception as exc:   # anything else from loadtxt, re-raised with the path
                raise RuntimeError(f"Failed to load {csv_path}: {exc}") from exc
            if data.ndim != 2 or data.shape[1] != 2:
                raise ValueError(f"{csv_path} must be a 2D array with shape (N, 2), got {data.shape}")
            if data.size == 0:
                raise ValueError(f"{csv_path} is empty")
            return data

        # Load obstacles and overall map shapes
        self.overall = load_csv_strict(self.overall_contour)
        self.obstacles = load_csv_strict(self.depth_contour)
        self.polygon_shape = Polygon(self.obstacles)

        # Load trajectory
        path = load_csv_strict(self.trajectory)

        # A given target_pos defines where the path ends; otherwise the trajectory's last point.
        target_pos_arr = np.array(target_pos, dtype=np.float32) if target_pos is not None else None

        # Trim the path to run from start_pos to the target.
        path = self._reduce_path(path, self.initial_ship_pos, target_pos_arr)

        # Create checkpoints spaced along path
        path = create_checkpoints_from_simple_path(path, self.WORLD.checkpoints_distance)

        # The first checkpoint is the start position.
        if len(path) == 0:
            # empty path: fallback to a single checkpoint at initial position
            path = [self.initial_ship_pos.copy()]
        else:
            path = np.insert(path, 0, self.initial_ship_pos.copy(), axis=0)

        # Build checkpoint dicts
        checkpoints = []
        for i, point in enumerate(path):
            cp_dict = {
                'pos': np.array(point, dtype=np.float32),
                'radius': float(self.WORLD.checkpoint_area_size),
                'reward': (i / max(1, len(path))) * 10.0,
            }
            checkpoints.append(cp_dict)

        # Last checkpoint is the target
        if checkpoints:
            checkpoints[-1]['radius'] = float(self.WORLD.target_area_size)
            checkpoints[-1]['reward'] = float(self.WORLD.success_reward)

        # Perpendicular lines for guidance
        lines = calculate_perpendicular_lines(checkpoints, line_length=self.WORLD.perpendicular_line_length)

        # Add perpendicular lines to checkpoints
        self.checkpoints = []
        for cp, line in zip(checkpoints, lines):
            cp['perpendicular_line'] = line
            self.checkpoints.append(cp)

        # Calculate direction of last path segment
        if len(self.checkpoints) < 2:
            raise ValueError(
                f"Path reduction from start_pos={self.initial_ship_pos.tolist()} resulted "
                f"in fewer than 2 checkpoints. Check that the CSV trajectory file "
                f"contains points ahead of the ship's start position, and that "
                f"CHECKPOINTS_DISTANCE ({self.WORLD.checkpoints_distance}) is not larger than "
                f"the total path length."
            )

        p_last = self.checkpoints[-1]['pos'].copy()
        p_before_last = self.checkpoints[-2]['pos'].copy()
        self.direction_last_path = p_last - p_before_last

        # Navigation and counters
        # Safe handling when no checkpoints are present:
        if self.checkpoints:
            self.target_pos = self.checkpoints[-1]['pos']
        else:
            # If user provided target_pos, use it; otherwise fallback to initial_ship_pos
            if target_pos_arr is not None:
                self.target_pos = target_pos_arr
            else:
                self.target_pos = self.initial_ship_pos.copy()

    # -----------------------
    # Utility & math helpers
    # -----------------------

    def get_keel_clearance(self, pos: Optional[np.ndarray] = None) -> float:
        """
        Under-keel clearance [m] at `pos`.

        From the FH Simulator (pos ignored) or the UA/UGent surrogates; 0.0 for models
        without UKC.
        """

        if self._fh_sim is not None:
            # noinspection PyUnresolvedReferences
            return self._fh_sim.ship_interface.getKeelClearance()
        elif isinstance(self.dynamics, (UAntwerpSurrogate, UGentSurrogate, UGentB01Surrogate)):
            return self.dynamics.get_ukc(pos)
        else:
            return 0.0


    def _has_enough_keel_clearance(self, depth_threshold: float = 0.5) -> bool:
        """
        True if the FH Simulator reports keel clearance >= depth_threshold [m].

        Always True for the Python dynamics models (no check).
        """

        if self._fh_sim is not None:
            # noinspection PyUnresolvedReferences
            return self._fh_sim.ship_interface.getKeelClearance() >= depth_threshold

        return True


    # -----------------------
    # Observation & reset
    # -----------------------
    def env_specific_reset(self):
        """
        Reset hook, called by reset() before _initialize_simulation(). With FH,
        rewinds its math model to t = 0.25 s (the earliest rewind point), drawing a
        new wind field from the env RNG when the bridge randomizes the wind.
        """

        if self._fh_sim is not None:
            if getattr(self._fh_sim, "random_wind", False):
                # noinspection PyUnresolvedReferences
                self._fh_sim.reset(wind_rng=self._rng)
            else:
                # noinspection PyUnresolvedReferences
                self._fh_sim.reset()
            return

        super().env_specific_reset()



    def _after_simulation_reset(self) -> None:
        """
        With FH, start the episode from FH's actual state (_sync_initial_state_from_fh).
        """

        if self._fh_sim is not None:
            self._sync_initial_state_from_fh()

    def _sync_initial_state_from_fh(self) -> None:
        """
        Start the episode from FH's actual state after its reset (which simulates
        the initialization step and, with wind and current, the wind warm-up):
        position, heading, surge, sway and yaw rate (FhTabularModel.read_state).
        """

        x, y, heading, u, v, r = cast(FhTabularModel, self.dynamics).read_state()
        self.phys_sim.reset(VesselState(terminated=False, truncated=False, x=x, y=y, heading=heading, u=u, v=v, r=r),
                            initial_thrust=self._episode_start_thrust)
        self._agent_state = self.phys_sim.state
        self.ship_pos = np.array([self.phys_sim.state.x, self.phys_sim.state.y], dtype=np.float32)
        self.previous_ship_pos = self.ship_pos.copy()
        self.ship_heading = self.phys_sim.state.heading
        self.heading_error = self._calculate_heading_error(self.los_guidance_heading(), self.phys_sim.state.heading)
        self.velocities = self.phys_sim.state.u

    def _wind_current_features(self) -> np.ndarray:
        """
        Observed wind (2) and current (2) features, each only if observed: the
        dynamics model's values with "actual" and a simulated quantity, else 0.
        """

        spec = self.wind_current
        use_wind = spec.observe_wind == ACTUAL and self.simulates_wind
        use_current = spec.observe_current == ACTUAL and self.simulates_current
        components = np.zeros(4, dtype=np.float64)
        if use_wind or use_current:
            components = np.array(self.dynamics.observed_wind_current(self.phys_sim.state), dtype=np.float64)
            if not use_wind:
                components[:2] = 0.0
            if not use_current:
                components[2:] = 0.0
        features = normalize_wind_current(components)
        parts = []
        if spec.observe_wind != OFF:
            parts.append(features[:2])
        if spec.observe_current != OFF:
            parts.append(features[2:])
        return np.concatenate(parts).astype(np.float32)

    # -----------------------
    # Dynamics update & step
    # -----------------------

    # -------------------
    # Reward calculation
    # -------------------
    def _path_following_reward(self, **components: float) -> float:
        """
        Step reward from the inputs of Reward.calculate_reward: 1 plus the weighted
        penalties, averaged over the components with a non-zero weight.
        """

        reward = self.reward_calculator.calculate_reward(**components)
        num_non_zero = sum(1 for w in self.reward_calculator.reward_weights.values() if w != 0)
        return 1.0 + (reward / num_non_zero if num_non_zero > 0 else 0.0)

    def _calculate_reward(self) -> Tuple[float, bool]:
        """
        Compute the step reward, advance the checkpoint index and check termination.

        Returns:
            (reward, done)
        """

        # Defensive index checking for checkpoints
        prev_checkpoint_idx = max(0, self.checkpoint_index - 1)
        prev_checkpoint_pos = self.checkpoints[prev_checkpoint_idx]['pos']

        current_checkpoint = self.checkpoints[self.checkpoint_index]
        current_checkpoint_pos = current_checkpoint['pos']

        # Cross-track errors
        cross_track_error = self._distance_from_point_to_line(self.ship_pos, prev_checkpoint_pos, current_checkpoint_pos)
        self.cross_error = cross_track_error
        self.heading_error = self._calculate_heading_error(
            self.los_guidance_heading(update_guidance_index=True), self.phys_sim.state.heading)
        self.velocities = self.phys_sim.state.u

        # Keel clearance
        self.ukc = self.get_keel_clearance(self.ship_pos)

        # Ship information
        rudder_change = abs(self.performed_action[0] - self.previous_action[0])
        # Both in rad. The 1e-6 tolerance keeps a move at exactly the maximum slew
        # rate out of the 'exceeded' branch despite float32 rounding.
        max_rudder_change = self.ship.specifications.max_rudder_rate * self.time_step + 1e-6  # rad
        heading_error = self.heading_error   # same value; one LOS evaluation per step
        distance_traveled = abs(np.linalg.norm(self.ship_pos - self.previous_ship_pos))
        velocity = distance_traveled / self.time_step
        target_velocity = self.WORLD.target_surge_velocity_ms
        thrust_change = abs(self.performed_action[1] - self.previous_action[1])
        max_thrust_change = self.ship.specifications.max_thrust_rate * self.time_step / self.ship.specifications.max_thrust 

        reward = self._path_following_reward(
            velocity=velocity,
            target_velocity=target_velocity,
            heading_error=heading_error,
            cross_track_error=cross_track_error,
            rudder_change=rudder_change,
            max_rudder_change=max_rudder_change,
            rudder_angle=float(self.performed_action[0]),
            thrust_change=thrust_change,
            max_thrust_change=max_thrust_change,
        )
        
        # Checkpoint handling (may increment checkpoint_index)
        checkpoint_distance = float(np.linalg.norm(self.ship_pos - current_checkpoint["pos"]))

        # Reached checkpoint circle
        final_label = None      # how the last checkpoint was completed in this step
        if self.segment_point_distance(self.previous_ship_pos, self.ship_pos, current_checkpoint["pos"]) <= current_checkpoint['radius']:
            if self.checkpoint_index == len(self.checkpoints) - 1:
                logger.info("%s - target REACHED at distance %.2f", self.env_name, checkpoint_distance)
                final_label = "target_reached"
            self.checkpoint_index += 1
            self.step_count = 0

        # Passed perpendicular guidance line
        elif self._is_near_perpendicular_line(current_checkpoint):
            # if self.checkpoint_index == len(self.checkpoints) - 1:
            #     print(f"Target passed at distance {checkpoint_distance:.2f}")
            if self.checkpoint_index == len(self.checkpoints) - 1:
                final_label = "target_passed"
            self.checkpoint_index += 1
            self.step_count = 0

        done = False
        heading_change = abs(self._calculate_heading_error(self.previous_heading, self.phys_sim.state.heading))

        # Early termination conditions
        termination_conditions = [
            cross_track_error > self.WORLD.cross_track_termination_multiplier * self.WORLD.checkpoints_distance,
            not self.ship_in_open_water(self.ship_pos, self.enable_bank_collision_check, self.enable_ukc_check),
            heading_change > self.WORLD.heading_change_threshold,
        ]

        if any(termination_conditions):
            # reward = -250
            done = True
            self._episode_outcome = ("cross_track", "bank_or_ukc", "heading_change")[termination_conditions.index(True)]

        # Normal completion (reached or passed all checkpoints); a failure in
        # the same step takes precedence in the episode outcome.
        if self.checkpoint_index >= len(self.checkpoints):
            if not done:
                self._episode_outcome = final_label or "target_passed"
            done = True

        return reward, done


    # -----------------------
    # Rendering
    # -----------------------
    def _initialize_rendering(self) -> None:
        """
        Create the figure, plot handles and axes for rendering.
        """

        self.initialize_plots = False

        # Screen size via a temporary Tk root, imported lazily so headless machines
        # work. Any failure falls back to defaults.
        # noinspection PyBroadException
        try:
            import tkinter as tk
            root = tk.Tk()
            screen_width = root.winfo_screenwidth()
            screen_height = root.winfo_screenheight()
            root.destroy()
        except Exception:
            screen_width, screen_height = MAX_FIG_WIDTH, MAX_FIG_HEIGHT

        fig_width = min(MAX_FIG_WIDTH, screen_width)
        fig_height = min(MAX_FIG_HEIGHT, screen_height)
        dpi = DPI

        self.fig, self.ax = plt.subplots(figsize=(fig_width / dpi, fig_height / dpi), dpi=dpi)

        # Move the window to the top-left where the backend allows it.
        try:
            manager = plt.get_current_fig_manager()
            backend = plt.get_backend()
            if manager is not None:
                if backend in {'TkAgg'} and hasattr(manager, 'window'):
                    manager.window.wm_geometry("+0+0")
                elif backend in {'QtAgg', 'Qt5Agg'} and hasattr(manager, 'window'):
                    manager.window.setGeometry(0, 0, fig_width, fig_height)
                elif backend == 'GTK3Agg' and hasattr(manager, 'window'):
                    manager.window.move(0, 0)
        except (RuntimeError, AttributeError):
            pass

        # Plot handles
        self.ship_plot, = self.ax.plot([], [], 'bo', markersize=10, label='Ship')
        self.target_plot, = self.ax.plot([], [], 'ro', markersize=10, label='Target')
        self.heading_line, = self.ax.plot([], [], color='black', linewidth=2, label='Heading')

        self.ax.set_xlim(self.WORLD.min_grid_pos, self.WORLD.max_grid_pos)
        self.ax.set_ylim(self.WORLD.min_grid_pos, self.WORLD.max_grid_pos)
        self.ax.set_title("Ship Navigation in a Path Following Environment")
        self.ax.legend()

    def _draw_fixed_landmarks(self) -> None:
        """
        Draw the static features: path, checkpoints, perpendicular lines and map polygons.
        """

        if not hasattr(self, 'ax') or not self.checkpoints:
            return

        # Path: start with ship_pos followed by checkpoints and target
        path_points = [self.ship_pos] + [cp['pos'] for cp in self.checkpoints] + [self.target_pos]

        if self.minimal_path_render:
            self.ax.plot([p[0] for p in path_points], [p[1] for p in path_points],
                         color='green', alpha=0.2, linewidth=1.0, label='Path')
        else:
            for i in range(len(path_points) - 1):
                start_point = path_points[i]
                end_point = path_points[i + 1]
                # label only the first segment to avoid duplicate legend entries
                self.ax.plot([start_point[0], end_point[0]], [start_point[1], end_point[1]],
                             'g-', label='Path' if i == 0 else "")

            # Draw checkpoint patches and perpendicular lines
            for i, checkpoint in enumerate(self.checkpoints):
                circle = patches.Circle((checkpoint['pos'][0], checkpoint['pos'][1]),
                                        10.0, color='black', alpha=0.3)
                self.ax.add_patch(circle)
                start_point, end_point = checkpoint['perpendicular_line']
                self.ax.plot([start_point[0], end_point[0]], [start_point[1], end_point[1]],
                             'g-', label='PerpLine' if i == 0 else "")

        # Draw polygons for environment outlines
        polygon_patch = patches.Polygon(self.obstacles, closed=True, edgecolor='r',
                                        facecolor='none', lw=2, label='Waterway')
        western_scheldt = patches.Polygon(self.overall, closed=True, edgecolor='brown',
                                          facecolor='none', lw=2, label='Western Scheldt')
        self.ax.add_patch(polygon_patch)
        self.ax.add_patch(western_scheldt)

        # Update target plot
        self.target_plot.set_data(self.target_pos[0:1], self.target_pos[1:2])


