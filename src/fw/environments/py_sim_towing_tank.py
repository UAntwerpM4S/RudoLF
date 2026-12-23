import os
import math
import shapely
import logging
import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import gymnasium as gym
import numpy as np

matplotlib.rcParams['figure.raise_window'] = False

from shapely.geometry import Polygon
from typing import Dict, List, Optional, Sequence, Tuple
from fw.ships.ship_factory import create_ship, ShipModel, MODEL_SCALE_SHIP_MODELS
from fw.environments.tools import create_checkpoints_from_simple_path, contour_islands
from fw.environments.core.observations import CircleObs, ObservationStrategy, validated_circle_radii
from fw.environments.core.world import TOWING_TANK, WorldConfig
from fw.ships.vessel_state import VesselState
from fw.environments.nav_env import ShipNavEnv
from fw.environments.core import geometry
from fw.reward.reward import Reward

from fw.dynamics.ugent_b01_surrogate import UGentB01Surrogate, DEFAULT_N_MAX_RPM
from fw.dynamics.ros_sync_model import RosSyncModel, ros_sync_model_kwargs
from fw.simulators.ros_sync_bridge import RosSyncBridge
from fw.simulators.ship_simulator import ShipSimulator
from fw.dynamics.dynamics_model import Model

logger = logging.getLogger(__name__)


# Module-level names of some TOWING_TANK values (PySimTowingTankEnv.WORLD), for importers.
CHECKPOINTS_DISTANCE = TOWING_TANK.checkpoints_distance
MAX_CHECKPOINTS_DISTANCE = TOWING_TANK.max_checkpoints_distance
CROSS_TRACK_HALF_VALUE = TOWING_TANK.cross_track_half_value
CHECKPOINT_AREA_SIZE = TOWING_TANK.checkpoint_area_size
PERPENDICULAR_LINE_LENGTH = TOWING_TANK.perpendicular_line_length
CUTOFF_LINE_TOLERANCE = TOWING_TANK.cutoff_line_tolerance
TOWING_TANK_DEFAULT_REWARD_WEIGHTS = TOWING_TANK.default_reward_weights

# Rendering constants
MAX_FIG_WIDTH = 1200
MAX_FIG_HEIGHT = 900
DPI = 100

EPSILON = 1e-9

# Episode start with Model.ROS_SYNC: the tank's actual position further than this
# from the configured start_pos is logged (the checkpoints are built from start_pos).
ROS_START_POSITION_TOLERANCE = CHECKPOINT_AREA_SIZE  # m

# Model.ROS_SYNC: the episode ends (terminated) when the ship leaves these limits
# (x_min, x_max, y_min, y_max) [m], framework frame. They are the tank's
# rossyncserver_bounding_box of B01_unified.config (x -4..120, y -7..7, symmetric in
# y, so the same in the tank frame) shrunk by 1 m: the framework hands control back
# itself, inside the tank's box, instead of the tank taking it back at the box edge,
# where its Constant/Stop motion autopilots do not stop the ship (FastTime, 14 Dec
# 2026). Update them together with the tank's box.
ROS_CONTROL_LIMITS = (-3.0, 119.0, -6.0, 6.0)

# Model.ROS_SYNC: when the framework ends an episode, rudder 0 and propeller 0 are
# commanded and held for up to this long [s] of tank time before control is handed
# back, so the tank's ACS takes over a ship that is not turning or accelerating.
# Not held when the ship is outside ROS_CONTROL_LIMITS (handed back at once).
ROS_HANDBACK_SETTLE_S = 3.0
ROS_HANDBACK_SETTLE_STEP_S = 0.5
# Rudder 0 / propeller 0 are always held this long [s] of tank time before the
# hand-back, so they reach the tank in a reply before the stop request.
ROS_HANDBACK_MIN_HOLD_S = 0.1
# Wait up to this long [s] for the tank to confirm the hand-back (the stop request
# is repeated meanwhile; a missing confirmation is logged).
ROS_RELEASE_CONFIRM_S = 5.0

# Rendering margin around the overall contour [m].
RENDER_MARGIN = 2.0

# LOS look-ahead coefficient c, thesis Eq. (4.15), as in PySimEnv.
LOS_LOOKAHEAD_COEFF = 0.5


def calculate_perpendicular_lines(
        checkpoints: List[dict],
        line_length: float = PERPENDICULAR_LINE_LENGTH,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    geometry.calculate_perpendicular_lines with this module's PERPENDICULAR_LINE_LENGTH as default.
    """

    return geometry.calculate_perpendicular_lines(checkpoints, line_length)



TANK_DYNAMICS_MODELS = frozenset({Model.UGENT_B01_SURROGATE, Model.ROS_SYNC})
"""
Dynamics models the towing-tank envs support: the model-scale UGent B01 surrogate
and the real towing tank. The full-scale models (Fossen, Nomoto, UAntwerp, UGent
Tripoli, FH tabular) are refused.
"""


class PySimTowingTankEnv(ShipNavEnv):
    """
    Ship navigation environment in the towing tank (model scale, FH database
    geometry: walls as banks, the lock as a dry island).

    Supports TANK_DYNAMICS_MODELS: the UGent B01 surrogate and the real towing tank
    (Model.ROS_SYNC), with a model-scale ship (MODEL_SCALE_SHIP_MODELS); full-scale
    dynamics models and ships are refused, and so are wind and current. Model.ROS_SYNC drives the towing tank through a
    RosSyncBridge, also stored as self._fh_sim: the tank cannot rewind, so every
    episode is one control period of the tank and starts from its actual state; the
    episode is truncated when the tank takes control back, and terminated when the
    ship leaves ROS_CONTROL_LIMITS. At the end of an episode it ends itself, rudder
    and propeller are set to 0 before control is handed back. For other models
    self._fh_sim is None.
    """

    WORLD: WorldConfig = TOWING_TANK
    """
    Distances, speeds and files of the towing tank (fw.environments.core.world).
    """

    OBSERVATION: ObservationStrategy = CircleObs()
    """
    Heading errors to observation circles on the path ahead.
    """

    RENDERS_IN_STEP: bool = True
    """
    step() calls render() (draws only with render_mode "human").
    """

    SUPPORTS_MODEL_SCALE_SHIPS: bool = True
    """
    The towing tank is model scale: it accepts only MODEL_SCALE_SHIP_MODELS
    (the full-scale envs set this False and refuse them).
    """

    OVERALL_CONTOUR_LABEL: str = "Overall contour"
    """
    Legend label of the overall contour in plots.
    """

    SIGNAL_PLOT_TITLES: bool = False
    """
    MatplotlibRenderer: no titles / x labels on the stacked signal panels (Marco).
    """

    CHECKPOINT_PLOT_RADIUS: float = 1.0
    """
    Radius [m] of the checkpoint circles in the trajectory plots (MatplotlibRenderer).
    """

    PLOT_IN_TANK_FRAME: bool = True
    """
    Draw the trajectory map as seen in the towing tank: y labelled in the tank frame
    (y_tank = -y, positive to starboard), so the tank's run start (run_y_start -5,
    (35, +5) here) is labelled (35, -5) and the drawing is not mirrored (MatplotlibRenderer).
    """

    CROSS_TRACK_PLOT_YLIM: Tuple[float, float] = (0.0, 2.0)
    """
    Y-axis limits [m] of the cross-track error plot (MatplotlibRenderer; 0..45 m
    for envs without this attribute).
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
            dynamics_model: Optional[Model] = Model.UGENT_B01_SURROGATE,
            ship_model: Optional[ShipModel] = ShipModel.B01,
            wind: bool = False,
            current: bool = False,
            ua_surrogate_config: Optional[Dict] = None,
            ugent_surrogate_config: Optional[Dict] = None,
            ugent_b01_surrogate_config: Optional[Dict] = None,
            enable_bank_collision_check: bool = True,
            enable_ukc_check: bool = True,
            #Reward configuration
            reward_name: str = "default",
            reward_weights: Optional[Dict[str, float]] = None,
            # Kept for the shared env interface (record-keeping only)
            scenario: Optional[str] = "DDShip_scenario1_nowindnocurrent",
            fh_bridge: Optional[object] = None,
            # Towing tank configuration (only used when dynamics_model == Model.ROS_SYNC)
            ros_sync_config: Optional[Dict] = None,
            observation_circle_radii: Optional[Sequence[float]] = None,
            los_lookahead_coeff: float = LOS_LOOKAHEAD_COEFF,
    ) -> None:
        """
        Args:
            render_mode: 'human' for rendering, otherwise None.
            time_step: Simulation time step [s].
            max_steps: Maximum steps per episode (truncation).
            verbose: Not used (stored only).
            start_pos: Initial ship position (2-array); (5, 5) if None.
            target_pos: Target position. The trajectory is cut to end here and walked
                forwards or backwards, whichever reaches it from start_pos. If omitted,
                the trajectory's last point is the target.
            overall_contour, depth_contour, trajectory: Map CSV file names (defaults:
                env_Sche_no_scale.csv, env_Sche_250cm_no_scale.csv,
                trajectory_points_no_scale.csv).
            dynamics_model: Model.UGENT_B01_SURROGATE (simulation) or Model.ROS_SYNC
                (the real towing tank); others are refused (TANK_DYNAMICS_MODELS).
            ship_model: Ship model; must be model scale (MODEL_SCALE_SHIP_MODELS).
            wind, current: Must be False (not used in the towing tank).
            ua_surrogate_config, ugent_surrogate_config: Ignored (shared env interface).
            ugent_b01_surrogate_config: UGent B01 configuration, e.g. {"ukc_percent": 379};
                with Model.ROS_SYNC only its "n_max_rpm" is read.
            enable_bank_collision_check: Terminate on bank collision.
            enable_ukc_check: No effect: the UKC is not checked in the towing tank.
            reward_name: Reward profile name.
            reward_weights: Optional per-component reward weights.
            scenario: Scenario name, stored for record-keeping only.
            fh_bridge: RosSyncBridge, required for Model.ROS_SYNC, ignored otherwise.
            ros_sync_config: Model.ROS_SYNC configuration: "rudder_sign",
                "tank_max_rpm" and optionally "max_propeller_value" (see
                RosSyncModel); the connection keys are used by the RosSyncBridge's
                creator and ignored here.
            observation_circle_radii: Radii [m] of the observation circles, positive and strictly
                increasing. Sets the observation size. Default:
                core.observations.OBSERVATION_CIRCLE_RADII_M.
            los_lookahead_coeff: LOS look-ahead coefficient c, thesis Eq. (4.15).

        Raises:
            ValueError: A dynamics model outside TANK_DYNAMICS_MODELS, a full-scale ship,
                wind/current enabled, or los_lookahead_coeff not positive and finite.
            RuntimeError: Model.ROS_SYNC without fh_bridge.
            TypeError: Model.ROS_SYNC with a bridge other than a RosSyncBridge.
        """

        dynamics_model = dynamics_model if dynamics_model is not None else Model.UGENT_B01_SURROGATE
        ship_model = ship_model if ship_model is not None else ShipModel.B01
        if dynamics_model not in TANK_DYNAMICS_MODELS:
            raise ValueError(f"{type(self).__name__} supports "
                             f"{sorted(m.name for m in TANK_DYNAMICS_MODELS)}, got {dynamics_model}.")
        if ship_model not in MODEL_SCALE_SHIP_MODELS:
            raise ValueError(f"{type(self).__name__} is model scale (towing tank); got the full-scale "
                             f"ShipModel {ship_model}. Use one of "
                             f"{sorted(m.name for m in MODEL_SCALE_SHIP_MODELS)}.")
        if wind or current:
            raise ValueError(f"{type(self).__name__}: wind and current are not used in the towing tank "
                             f"(got wind={wind}, current={current}).")

        # Bridge check before expensive setup.
        self._fh_sim = None
        if dynamics_model == Model.ROS_SYNC:
            if fh_bridge is None:
                raise RuntimeError("Model.ROS_SYNC requires a RosSyncBridge passed via `fh_bridge` "
                                   "(see fw.simulators.ros_sync_bridge).")
            if not isinstance(fh_bridge, RosSyncBridge):
                raise TypeError(f"Model.ROS_SYNC requires a RosSyncBridge as `fh_bridge`, "
                                f"got {type(fh_bridge).__name__}.")
            self._fh_sim = fh_bridge

        super().__init__(render_mode)

        # Core parameters
        self.wind = bool(wind)
        self.current = bool(current)
        self.start_pos = start_pos
        self.overall_contour = overall_contour if overall_contour is not None else self.WORLD.default_overall_contour
        self.depth_contour = depth_contour if depth_contour is not None else self.WORLD.default_depth_contour
        self.trajectory = trajectory if trajectory is not None else self.WORLD.default_trajectory
        self.observation_circle_radii = validated_circle_radii(observation_circle_radii)
        # LOS look-ahead coefficient c (los_guidance_heading); set before the first LOS call.
        self.los_lookahead_coeff = float(los_lookahead_coeff)
        if not (math.isfinite(self.los_lookahead_coeff) and self.los_lookahead_coeff > 0.0):
            raise ValueError(f"los_lookahead_coeff must be positive and finite, got {los_lookahead_coeff}.")
        self.ship_model: ShipModel = ship_model
        self.enable_bank_collision_check = bool(enable_bank_collision_check)
        self.enable_ukc_check = bool(enable_ukc_check)
        self.max_steps = int(max_steps)
        self.time_step = float(time_step)
        self.dynamics_model: Model = dynamics_model
        self.scenario = scenario
        self.ros_sync_config = dict(ros_sync_config) if ros_sync_config is not None else {}
        self.verbose = bool(verbose) if verbose is not None else False
        self.previous_ship_pos = None
        self.previous_heading = None
        self.performed_action = None
        self.previous_action = None
        self._boundary_cache = None
        self._bank_lines_cache = None
        self.background = None
        self.dynamics = None
        
        self.ship_pos = None

        self._agent_state = None
        self.other_agent_states = {}

        #Reward configuration
        self.reward_name = str(reward_name)
        self.reward_weights = dict(reward_weights) if reward_weights is not None else None
        # Towing-tank defaults, overridden per component by reward_weights.
        self.reward_calculator = Reward(
            reward_name=self.reward_name,
            reward_weights={**self.WORLD.default_reward_weights, **(self.reward_weights or {})},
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

    def _initialize_simulation(self) -> None:
        """
        Reset the episode state and place the ship at the start, heading toward the first checkpoint.
        """

        self.ship_pos = self.initial_ship_pos.copy()
        self.previous_ship_pos = self.initial_ship_pos.copy()
        self.checkpoint_index = 1
        # LOS guidance index (thesis waypoint selection); see los_guidance_heading.
        self._los_guidance_idx = self.checkpoint_index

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
            x=self.initial_ship_pos[0],
            y=self.initial_ship_pos[1],
            heading=self.ship_heading,
            u=self.initial_speed, v=0.0, r=0.0)
        self.phys_sim.reset(start_state, initial_thrust=self._start_thrust(start_state))
        self._agent_state = self.phys_sim.state
        # Rudder at zero, thrust at the start thrust.
        self.performed_action = self.phys_sim.actuators.current_actuator_state.copy()
        self.previous_action = self.performed_action.copy()

        # Must follow phys_sim.reset(), else these describe the previous episode.
        self.heading_error = self._calculate_heading_error(self.los_guidance_heading(), self.phys_sim.state.heading)
        self.velocities = self.phys_sim.state.u

    # noinspection PyUnusedLocal
    def create_simulator(self, ua_surrogate_config: Optional[Dict]=None,
                         ugent_surrogate_config: Optional[Dict]=None,
                         ugent_b01_surrogate_config: Optional[Dict]=None):
        """
        Create the dynamics model for `self.dynamics_model` and wrap it in a ShipSimulator.

        Args:
            ua_surrogate_config: Ignored (shared env interface).
            ugent_surrogate_config: Ignored (shared env interface).
            ugent_b01_surrogate_config: Configuration for the UGent B01 surrogate model;
                with Model.ROS_SYNC only its "n_max_rpm" is read.

        Returns:
            ShipSimulator using this env's ship and time step.

        Raises:
            ValueError: Ship model not supported by the selected dynamics model, or an
                invalid surrogate or ros_sync_config.
            RuntimeError: Unknown dynamics model, or ROS_SYNC without a bridge.
        """

        if self.dynamics_model == Model.UGENT_B01_SURROGATE:
            # The B01 coefficients are identified for the model-scale B01 only.
            if self.ship_model != ShipModel.B01:
                raise ValueError(
                    f"Model.UGENT_B01_SURROGATE is identified for ShipModel.B01 only, "
                    f"got ship_model={self.ship_model}."
                )
            self.dynamics = UGentB01Surrogate(self.ship.specifications, ugent_b01_surrogate_config)
            # Bound method, so deepcopy re-binds it to the copied env.
            self.dynamics.set_bank_distance_provider(self.bank_beam_distances)
        elif self.dynamics_model == Model.ROS_SYNC:
            if self._fh_sim is None:
                raise RuntimeError("Model.ROS_SYNC requires a RosSyncBridge (_fh_sim).")
            # Thrust means n / n_max as in the B01 surrogate the policy was trained with.
            n_max_rpm = (ugent_b01_surrogate_config or {}).get("n_max_rpm", DEFAULT_N_MAX_RPM)
            self.dynamics = RosSyncModel(self.ship.specifications, self._fh_sim, n_max_rpm=n_max_rpm,
                                         **ros_sync_model_kwargs(self.ros_sync_config))
        else:
            raise RuntimeError(f"Unknown dynamics model {self.dynamics_model} specified.")

        return ShipSimulator(self.ship.specifications, self.dynamics, self.time_step)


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
        self.islands = [load_csv_strict(name) for name in contour_islands(self.depth_contour)]
        self.polygon_shape = Polygon(self.obstacles, holes=self.islands)
        if not self.polygon_shape.is_valid:
            raise ValueError(f"Water polygon of {self.depth_contour} (with its islands) is not valid: "
                             f"{shapely.is_valid_reason(self.polygon_shape)}")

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

        self.checkpoints = []
        for cp, line in zip(checkpoints, lines):
            cp['perpendicular_line'] = line
            self.checkpoints.append(cp)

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

        if self.checkpoints:
            self.target_pos = self.checkpoints[-1]['pos']
        else:
            if target_pos_arr is not None:
                self.target_pos = target_pos_arr
            else:
                self.target_pos = self.initial_ship_pos.copy()

        if self.dynamics_model == Model.ROS_SYNC:
            outside = [cp['pos'] for cp in self.checkpoints if not self._inside_ros_control_limits(cp['pos'])]
            if outside:
                raise ValueError(
                    f"The trajectory '{self.trajectory}' leaves the tank's control limits "
                    f"{ROS_CONTROL_LIMITS} (x_min, x_max, y_min, y_max) at {np.round(outside[0], 2).tolist()} "
                    f"({len(outside)} checkpoint(s) outside): the ship would be handed back there, at speed, "
                    f"instead of reaching the target. Use a tank route (bell, straight, step).")

    # -----------------------
    # Utility & math helpers
    # -----------------------

    def get_keel_clearance(self, pos: Optional[np.ndarray] = None) -> float:
        """
        Under-keel clearance [m] at `pos`.

        From the UGent B01 surrogate; 0.0 for the towing tank (Model.ROS_SYNC, no UKC).
        """

        if isinstance(self.dynamics, UGentB01Surrogate):
            return self.dynamics.get_ukc(pos)
        return 0.0


    def _has_enough_keel_clearance(self, depth_threshold: float = 0.5) -> bool:
        """
        Keel-clearance check of the shared env interface: always True in the towing
        tank (the B01 surrogate's UKC is not checked here).
        """

        return True


    # -----------------------
    # Observation & reset
    # -----------------------
    def env_specific_reset(self):
        """
        Reset hook, called by reset() before _initialize_simulation().

        With the towing tank (RosSyncBridge), waits until the tank gives control for a
        new episode; otherwise defers to the base class.
        """

        if self._fh_sim is not None:
            # noinspection PyUnresolvedReferences
            self._fh_sim.reset()
            return

        super().env_specific_reset()



    def _after_simulation_reset(self) -> None:
        """
        With Model.ROS_SYNC, start the episode from the tank's actual state
        (_sync_initial_state_from_tank).
        """

        if self.dynamics_model == Model.ROS_SYNC:
            self._sync_initial_state_from_tank()

    def _sync_initial_state_from_tank(self) -> None:
        """
        Start the episode from the tank's actual state (Model.ROS_SYNC cannot rewind):
        position, heading, surge, sway and yaw rate, and the actuators at the tank's
        measured rudder angle and propeller rate (clipped to the ship's limits;
        initial_thrust does not apply). Those values are commanded right after the
        tank gives control, so the handover keeps the actuators where they are, except
        where they lie outside the ship's limits (e.g. propeller below min_thrust):
        then the clipped value is commanded and a warning is logged. The checkpoints
        stay those built from start_pos; a larger offset than
        ROS_START_POSITION_TOLERANCE is logged, and checkpoints the ship is already
        past are skipped (the tank's run-up can end beyond start_pos), see
        _skip_passed_checkpoints.

        Raises:
            ValueError: The tank reports non-finite actuator values (nothing is sent).
        """

        x, y, heading, u, v, r = self.dynamics.read_state()
        offset = float(np.hypot(x - self.initial_ship_pos[0], y - self.initial_ship_pos[1]))
        if offset > ROS_START_POSITION_TOLERANCE:
            logger.warning("Towing tank: the ship starts at (%.2f, %.2f), %.2f m from start_pos (%.2f, %.2f).",
                           x, y, offset, self.initial_ship_pos[0], self.initial_ship_pos[1])

        specs = self.ship.specifications
        measured_rudder, measured_thrust = self.dynamics.measured_actuators()
        rudder = float(np.clip(measured_rudder, -specs.max_rudder_angle, specs.max_rudder_angle))
        thrust = float(np.clip(measured_thrust, specs.min_thrust, specs.max_thrust))
        if (rudder, thrust) != (measured_rudder, measured_thrust):
            logger.warning("Towing tank: measured rudder %.2f deg / thrust %.3f outside the ship's limits; "
                           "commanding %.2f deg / %.3f at the handover.",
                           np.degrees(measured_rudder), measured_thrust, np.degrees(rudder), thrust)
        self.dynamics.send_commands(rudder, thrust)
        self._fh_sim.engage()

        start_state = VesselState(terminated=False, truncated=False, x=x, y=y, heading=heading, u=u, v=v, r=r)
        self.phys_sim.reset(start_state, initial_thrust=thrust, initial_rudder=rudder)
        self._agent_state = self.phys_sim.state
        self.ship_pos = np.array([x, y], dtype=np.float32)
        self.previous_ship_pos = self.ship_pos.copy()
        self.ship_heading = heading
        self.performed_action = self.phys_sim.actuators.current_actuator_state.copy()
        self.previous_action = self.performed_action.copy()
        self._skip_passed_checkpoints()
        self.heading_error = self._calculate_heading_error(self.los_guidance_heading(), heading)
        self.velocities = u

    def _skip_passed_checkpoints(self) -> None:
        """
        Advance checkpoint_index past the checkpoints the ship is already beyond: a
        checkpoint counts as passed when the ship lies ahead of it along the segment
        leading to it (previous -> checkpoint). The target is never skipped. Used at
        the towing-tank handover, where the ship can start well past start_pos; the
        policy would otherwise steer back to a checkpoint behind it.
        """

        first = self.checkpoint_index
        last = len(self.checkpoints) - 1
        while self.checkpoint_index < last:
            cp = self.checkpoints[self.checkpoint_index]["pos"]
            prev = self.checkpoints[self.checkpoint_index - 1]["pos"]
            if float(np.dot(self.ship_pos - cp, cp - prev)) <= 0.0:
                break
            self.checkpoint_index += 1

        if self.checkpoint_index != first:
            logger.warning("Towing tank: the ship starts past checkpoint(s) %d..%d; the episode starts at "
                           "checkpoint %d (%.2f, %.2f).", first, self.checkpoint_index - 1, self.checkpoint_index,
                           *self.checkpoints[self.checkpoint_index]["pos"])

    # -----------------------
    # Dynamics update & step
    # -----------------------
    def _hand_back_if_outside_control_limits(self) -> bool:
        """
        Model.ROS_SYNC, before a step of a running episode: a ship outside
        ROS_CONTROL_LIMITS (as handed over) ends the episode (terminated) and control
        goes back to the tank at once, with no policy action.

        Returns:
            True if the episode was ended here.
        """

        if (self.dynamics_model != Model.ROS_SYNC or self.phys_sim.state.terminated
                or self.phys_sim.state.truncated or self._inside_ros_control_limits()):
            return False
        logger.warning("Towing tank: the ship is outside the control limits %s at (%.2f, %.2f) before "
                       "step %d; handing control back without acting.", ROS_CONTROL_LIMITS,
                       self.ship_pos[0], self.ship_pos[1], self.step_count + 1)
        self.phys_sim.state.terminated = True
        self._hand_back_to_tank(settle=False)
        return True

    def _control_handover_after_step(self, terminated: bool, truncated: bool) -> Tuple[bool, bool]:
        """
        Model.ROS_SYNC, after the step's termination checks (flags already stored in
        phys_sim.state): truncate when the tank took control back during the step
        (e.g. crash course), terminate when the ship would leave ROS_CONTROL_LIMITS
        within the next step, and hand control back at once when the episode ended,
        instead of holding the last command until the next reset(). No penalty.

        Returns:
            (terminated, truncated), also stored in phys_sim.state.
        """

        if self.dynamics_model != Model.ROS_SYNC:
            return terminated, truncated
        leaving_limits = False
        if self._fh_sim.control_ended and not terminated:
            truncated = True
            self.phys_sim.state.truncated = True
            logger.info("Towing tank: the tank ended the control period at step %d.", self.step_count)
        elif not (terminated or truncated) and not self._within_ros_control_limits_next_step():
            terminated = True
            leaving_limits = True
            self.phys_sim.state.terminated = True
            logger.warning("Towing tank: the ship at (%.2f, %.2f) leaves the control limits %s within "
                           "the next step (step %d); handing control back.", self.ship_pos[0],
                           self.ship_pos[1], ROS_CONTROL_LIMITS, self.step_count)
        if terminated or truncated:
            # Heading out of the limits: hand back at once (no settle towards the box edge).
            self._hand_back_to_tank(settle=not leaving_limits)
        return terminated, truncated


    def _inside_ros_control_limits(self, pos: Optional[np.ndarray] = None) -> bool:
        """
        True if `pos` (default: the ship) lies within ROS_CONTROL_LIMITS.
        """

        x, y = self.ship_pos if pos is None else pos
        x_min, x_max, y_min, y_max = ROS_CONTROL_LIMITS
        return bool(x_min <= x <= x_max and y_min <= y <= y_max)

    def _within_ros_control_limits_next_step(self) -> bool:
        """
        True if the ship lies within ROS_CONTROL_LIMITS now and, at its current
        earth-fixed velocity, still after one more time step (the limits are only
        checked between steps). With Model.ROS_SYNC the tank's unclipped measurement
        is used: phys_sim.state.u is clipped to surge_limits (0.8 m/s for B01), which
        would under-predict a faster ship's next position.
        """

        state = self.phys_sim.state
        heading, u, v = state.heading, state.u, state.v
        if self.dynamics_model == Model.ROS_SYNC:
            _, _, heading, u, v, _ = self.dynamics.read_state()
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        velocity = np.array([u * cos_h - v * sin_h, u * sin_h + v * cos_h])
        return (self._inside_ros_control_limits()
                and self._inside_ros_control_limits(self.ship_pos + velocity * self.time_step))

    def _hand_back_to_tank(self, settle: bool = True) -> None:
        """
        End the tank's control period calmly (Model.ROS_SYNC): command rudder 0 and
        propeller 0, hold them for ROS_HANDBACK_MIN_HOLD_S and then (settle) for up to
        ROS_HANDBACK_SETTLE_S of tank time while the ship stays within
        ROS_CONTROL_LIMITS, then hand control back and wait up to
        ROS_RELEASE_CONFIRM_S for the tank to confirm. Control is handed back also
        when the settle fails (the error is re-raised afterward). Nothing is
        commanded when the tank has already taken control back.
        """

        if self._fh_sim.control_ended:
            self._fh_sim.release()
            return

        settled = 0.0
        try:
            self.dynamics.send_commands(0.0, 0.0)
            self._fh_sim.math_model.simulateSeconds(ROS_HANDBACK_MIN_HOLD_S)
            while settle and settled < ROS_HANDBACK_SETTLE_S - EPSILON and not self._fh_sim.control_ended:
                x, y = self.dynamics.read_state()[:2]
                if not self._inside_ros_control_limits(np.array([x, y])):
                    break
                self._fh_sim.math_model.simulateSeconds(ROS_HANDBACK_SETTLE_STEP_S)
                settled += ROS_HANDBACK_SETTLE_STEP_S
        finally:
            self._fh_sim.release()
            logger.info("Towing tank: rudder and propeller at 0 for %.1f s; control handed back.",
                        settled + ROS_HANDBACK_MIN_HOLD_S)
            self._fh_sim.wait_for_release(ROS_RELEASE_CONFIRM_S)

    # -------------------
    # Reward calculation
    # -------------------
    def _calculate_reward(self) -> Tuple[float, bool]:
        """
        Compute the step reward, advance the checkpoint index and check termination.

        Returns:
            (reward, done)
        """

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
        # Both in rad (performed_action holds the actuator's rudder angle). The +1e-6 rad
        # tolerance keeps a move at exactly the maximum slew rate out of the 'exceeded'
        # penalty branch despite float32 rounding.
        max_rudder_change = self.ship.specifications.max_rudder_rate * self.time_step + 1e-6  # rad
        heading_error = self.heading_error   # same value; one LOS evaluation per step
        distance_traveled = abs(np.linalg.norm(self.ship_pos - self.previous_ship_pos))
        velocity = distance_traveled / self.time_step
        target_velocity = self.WORLD.target_surge_velocity_ms
        thrust_change = abs(self.performed_action[1] - self.previous_action[1])
        max_thrust_change = self.ship.specifications.max_thrust_rate * self.time_step / self.ship.specifications.max_thrust 

        reward = self.reward_calculator.calculate_reward(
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
        
        num_non_zero = sum(1 for w in self.reward_calculator.reward_weights.values() if w != 0)
        reward = 1.0 + (reward / num_non_zero if num_non_zero > 0 else 0.0)
        
        # Checkpoint handling (may increment checkpoint_index)
        checkpoint_distance = float(np.linalg.norm(self.ship_pos - current_checkpoint["pos"]))

        # Reached checkpoint circle
        if self.segment_point_distance(self.previous_ship_pos, self.ship_pos, current_checkpoint["pos"]) <= current_checkpoint['radius']:
            if self.checkpoint_index == len(self.checkpoints) - 1:
                logger.info("%s - target REACHED at distance %.2f", self.env_name, checkpoint_distance)
            self.checkpoint_index += 1
            self.step_count = 0

        # Passed perpendicular guidance line
        elif self._is_near_perpendicular_line(current_checkpoint):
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

        # Normal completion (reached or passed all checkpoints)
        if self.checkpoint_index >= len(self.checkpoints):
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

        # Screen size via a temporary Tk root. tkinter is imported lazily so the
        # framework still imports on headless machines without Tk (e.g. HPC nodes).
        # Any failure (no Tk, no display, Tk off the main thread, ...) falls back.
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

        min_x, min_y = np.min(self.overall, axis=0)
        max_x, max_y = np.max(self.overall, axis=0)
        self.ax.set_xlim(min_x - RENDER_MARGIN, max_x + RENDER_MARGIN)
        self.ax.set_ylim(min_y - RENDER_MARGIN, max_y + RENDER_MARGIN)
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.set_title("Ship Navigation in a Path Following Environment")
        if self.PLOT_IN_TANK_FRAME:
            # As seen in the tank, like the trajectory plots: y up, labeled y_tank = -y.
            from matplotlib.ticker import FuncFormatter
            self.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{-v + 0.0:g}"))
            self.ax.set_ylabel("Y position (tank frame, starboard +)")
        self.ax.legend()

    def _draw_fixed_landmarks(self) -> None:
        """
        Draw the static features: path, checkpoints, perpendicular lines and map polygons.
        """

        if not hasattr(self, 'ax') or not self.checkpoints:
            return

        path_points = [self.ship_pos] + [cp['pos'] for cp in self.checkpoints] + [self.target_pos]

        for i in range(len(path_points) - 1):
            start_point = path_points[i]
            end_point = path_points[i + 1]
            self.ax.plot([start_point[0], end_point[0]], [start_point[1], end_point[1]],
                         'g-', label='Path' if i == 0 else "")

        for i, checkpoint in enumerate(self.checkpoints):
            circle = patches.Circle((checkpoint['pos'][0], checkpoint['pos'][1]),
                                    1.0, color='black', alpha=0.3)
            self.ax.add_patch(circle)
            start_point, end_point = checkpoint['perpendicular_line']
            self.ax.plot([start_point[0], end_point[0]], [start_point[1], end_point[1]],
                         'g-', label='PerpLine' if i == 0 else "")

        polygon_patch = patches.Polygon(self.obstacles, closed=True, edgecolor='r',
                                        facecolor='none', lw=2, label='Waterway')
        overall_patch = patches.Polygon(self.overall, closed=True, edgecolor='brown',
                                        facecolor='none', lw=2, label=self.OVERALL_CONTOUR_LABEL)
        self.ax.add_patch(polygon_patch)
        self.ax.add_patch(overall_patch)
        for i, island in enumerate(self.islands):
            self.ax.add_patch(patches.Polygon(island, closed=True, edgecolor='r', facecolor='lightgray',
                                              lw=2, label='Island' if i == 0 else None))

        self.target_plot.set_data(self.target_pos[0:1], self.target_pos[1:2])


