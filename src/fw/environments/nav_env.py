"""
ShipNavEnv: the core shared by the ship navigation environments (PySimEnv,
PySimTowingTankEnv): the multi-agent state API, deep copy with a
shared simulator bridge, the start thrust, geometry and LOS helpers, bank and
map cut-off geometry, ray casting, start-position randomization and blitted
rendering. World-specific numbers come from the subclass's WORLD
(fw.environments.core.world).

A subclass provides (among others) checkpoints, ship_pos, phys_sim, ship,
polygon_shape, obstacles, depth_contour, _fh_sim, _rng, start_pos,
initial_ship_pos, randomization_scale and initial_thrust, and the rendering
artists _initialize_rendering() / _draw_fixed_landmarks() create.
"""

import os
import copy
import shapely
import logging
import matplotlib
import matplotlib.pyplot as plt
import gymnasium as gym
import numpy as np

matplotlib.rcParams['figure.raise_window'] = False

from shapely import LineString
from fw.environments.core import geometry
from fw.environments.base_env import BaseEnv
from fw.environments.core.world import WorldConfig
from fw.environments.core.observations import ObservationStrategy
from fw.environments.ray_features import RAY_ANGLES_DEG, RAY_MAX_DISTANCE, ray_world_angles
from shapely.geometry import Point, Polygon, MultiPoint, GeometryCollection
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
from fw.ships.vessel_state import VesselState

if TYPE_CHECKING:
    from fw.simulators.ship_simulator import ShipSimulator

logger = logging.getLogger(__name__)

# Port/starboard beam rays (ray_features layout), used for UGent bank distances.
_PORT_BEAM_RAY_IDX = int(np.flatnonzero(RAY_ANGLES_DEG == 270)[0])
_STARBOARD_BEAM_RAY_IDX = int(np.flatnonzero(RAY_ANGLES_DEG == 90)[0])


class ShipNavEnv(BaseEnv):
    """
    Core of the ship navigation environments; see the module docstring.
    """

    WORLD: WorldConfig
    """
    The world's distances, speeds and files; set by the subclass.
    """

    OBSERVATION: ObservationStrategy
    """
    The path-following observation layout (fw.environments.core.observations); set by the subclass.
    """

    # Instance attributes set by the subclass. Declared without a value on purpose: a
    # default would make the hasattr() checks in render() and close() succeed too early.
    # Any: None at first, or a type that differs per subclass.

    # Simulation
    phys_sim: "ShipSimulator"
    dynamics: Any
    ship: Any
    _fh_sim: Any
    _rng: np.random.Generator

    # Episode state
    ship_pos: Any
    previous_ship_pos: Any
    previous_heading: Any
    performed_action: Any
    previous_action: Any
    step_count: int
    max_steps: int
    _agent_state: Any
    other_agent_states: Dict[str, Any]

    # Path and start position
    checkpoints: List[dict]
    checkpoint_index: int
    _los_guidance_idx: int
    los_lookahead_coeff: float
    start_pos: Any
    initial_ship_pos: np.ndarray
    randomization_scale: float

    # Map
    polygon_shape: Polygon
    depth_contour: str
    _boundary_cache: Any
    _bank_lines_cache: Any

    # Rendering
    initialize_plots: bool
    fig: Any
    ax: Any
    ship_plot: Any
    heading_line: Any
    background: Any

    # -----------------------
    # Implemented by the subclass
    # -----------------------
    def _initialize_simulation(self) -> None:
        """
        Reset the episode state and place the ship at the start.
        """

        raise NotImplementedError

    def _calculate_reward(self) -> Tuple[float, bool]:
        """
        Step reward and whether the episode is done: (reward, done).
        """

        raise NotImplementedError

    def _has_enough_keel_clearance(self, depth_threshold: float = 0.5) -> bool:
        """
        True if the keel clearance is at least depth_threshold [m].
        """

        raise NotImplementedError

    def _initialize_rendering(self) -> None:
        """
        Create the figure, axes and plot artists.
        """

        raise NotImplementedError

    def _draw_fixed_landmarks(self) -> None:
        """
        Draw the static map features.
        """

        raise NotImplementedError

    def _initialize_observation_space(self) -> gym.spaces.Box:
        """
        Observation space of OBSERVATION; COLAV mixins extend it.
        """

        return self.OBSERVATION.space(self)

    def _get_obs(self) -> np.ndarray:
        """
        Normalized float32 observation of OBSERVATION; COLAV mixins extend it.
        """

        return self.OBSERVATION.observe(self)

    # -----------------------
    # Episode template
    # -----------------------
    RENDERS_IN_STEP: bool = False
    """
    True: step() calls render() (which draws only with render_mode "human").
    """

    def reset(self, seed: Optional[int] = None, **kwargs) -> Tuple[np.ndarray, Dict]:
        """
        Reset the episode (re-seeding the env RNG if `seed` is given): env_specific_reset(),
        _initialize_simulation(), then _after_simulation_reset(). Returns (observation, {}).
        """

        if seed is not None:
            self._rng = np.random.default_rng(seed)

        super().reset(seed=seed)

        self.env_specific_reset()
        self._initialize_simulation()
        self._after_simulation_reset()

        return self._get_obs(), {}

    def _after_simulation_reset(self) -> None:
        """
        Hook after _initialize_simulation() in reset(), e.g. to start from an external
        simulator's actual state (PySimEnv with FH, PySimTowingTankEnv with the tank).
        """

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Advance one time step with action [rudder, thrust] in [-1, 1].

        The handover hooks may end the episode before the action
        (_hand_back_if_outside_control_limits) or after the step's own checks
        (_control_handover_after_step); see PySimTowingTankEnv.

        Returns:
            (observation, reward, terminated, truncated, info); after the episode has
            ended, the state is kept and the reward is 0.

        Raises:
            ValueError: If action does not have shape (2,).
        """

        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,):
            raise ValueError(
                f"Expected action shape (2,), got {action.shape}. "
                f"Action values: {action.tolist()}. Use [-1,1] for [rudder, thrust]."
            )

        if self._hand_back_if_outside_control_limits():
            info = {"rewards": 0.0, "terminations": True, "truncations": False}
            return self._get_obs(), 0.0, True, False, info

        if not self.phys_sim.state.terminated and not self.phys_sim.state.truncated:
            self.previous_action = self.performed_action.copy()
            self.previous_ship_pos = self.ship_pos.copy()
            self.previous_heading = self.phys_sim.state.heading

            self.phys_sim.step(action, self.enable_smoothing, self.enable_rudder_angle_scaling)
            self._agent_state = self.phys_sim.state
            self.ship_pos = np.array([self.phys_sim.state.x, self.phys_sim.state.y], dtype=np.float32)
            self.performed_action = self.phys_sim.actuators.current_actuator_state.copy()
            self.step_count += 1

            reward, terminated = self._calculate_reward()

            # Truncate at max_steps unless terminated (step_count restarts at each
            # checkpoint, so max_steps is per checkpoint).
            truncated = False
            if self.step_count >= self.max_steps and not terminated:
                # reward = -250
                truncated = True

            self.phys_sim.state.terminated = terminated
            self.phys_sim.state.truncated = truncated

            terminated, truncated = self._control_handover_after_step(terminated, truncated)
        else:
            reward = 0.0
            terminated = self.phys_sim.state.terminated
            truncated = self.phys_sim.state.truncated

        info = {
            "rewards": reward,
            "terminations": terminated,
            "truncations": truncated,
        }

        # PySimEnv's per-episode end log, deliberately disabled (too much info logging):
        # if terminated or truncated (at this step):
        #     info["episode_outcome"] = self._episode_outcome if terminated else "max_steps"
        #     info["episode_conditions"] = self.dynamics.episode_conditions()
        #     logger.info("%s - episode end: outcome=%s, success=%s, conditions=%s", self.env_name,
        #                 info["episode_outcome"], info["episode_outcome"] in SUCCESS_OUTCOMES,
        #                 info["episode_conditions"])

        if self.RENDERS_IN_STEP:
            self.render()

        # Gymnasium: time-limit cut-off is `truncated` (bootstrap V(s')), a real end is
        # `terminated`; mirrored in `info` for the framework's own agents.
        return self._get_obs(), float(reward), bool(terminated), bool(truncated), info

    def _hand_back_if_outside_control_limits(self) -> bool:
        """
        Handover hook before a step, for envs driving a real ship (see
        PySimTowingTankEnv): True ends the episode without an action. Never here.
        """

        return False

    @staticmethod
    def _control_handover_after_step(terminated: bool, truncated: bool) -> Tuple[bool, bool]:
        """
        Handover hook after the step's own checks, for envs driving a real ship (see
        PySimTowingTankEnv): returns the final (terminated, truncated). Unchanged here.
        """

        return terminated, truncated

    def neutral_action(self):
        """
        Neutral action: zero rudder and thrust action (rudder amidships, thrust midway
        between min_thrust and max_thrust), float32 array of shape (2,).
        """

        return np.zeros(2, dtype=np.float32)

    def get_agent_state(self):
        """
        Current state of this agent (`self.phys_sim.state`).
        """

        return self.phys_sim.state

    def set_other_agents_states(self, agent_states):
        """
        Update `other_agent_states` from a name -> state mapping, skipping this agent's own entry.
        """

        filtered = {
            agent_name: state
            for agent_name, state in agent_states.items()
            if agent_name != self.env_name
        }

        self.other_agent_states.update(filtered)

    @property
    def fh_sim(self):
        """
        The external-simulator bridge passed as `fh_bridge` (the FH engine for
        Model.FH_TABULAR, the RosSyncBridge for Model.ROS_SYNC), or None.
        """

        return self._fh_sim

    def __deepcopy__(self, memo):
        """
        Deep copy, except that the FH bridge (_fh_sim) is shared: it holds non-picklable
        native resources. All other references to the bridge also resolve to the original.
        """

        new_instance = self.__class__.__new__(self.__class__)
        # Register first, so references back to this env (e.g. the UGent bank
        # provider) resolve to the copy instead of recursing.
        memo[id(self)] = new_instance
        if self._fh_sim is not None:
            memo[id(self._fh_sim)] = self._fh_sim

        for key, value in self.__dict__.items():
            if key == '_fh_sim':
                setattr(new_instance, key, value)   # Retain the original reference
            else:
                setattr(new_instance, key, copy.deepcopy(value, memo))  # Deep copy all other attributes

        return new_instance

    def _start_thrust(self, state: VesselState) -> float:
        """
        Thrust the actuators start the episode with: initial_thrust if set, else
        the thrust that holds the start speed (DynamicsBase.steady_thrust), else
        min_thrust. A start speed no thrust can hold is logged once.
        """

        if self.initial_thrust is not None:
            return self.initial_thrust
        specs = self.ship.specifications
        if state.u <= 0.0:
            return specs.min_thrust
        thrust = self.dynamics.steady_thrust(state, specs.min_thrust, specs.max_thrust)
        if thrust is not None:
            return thrust
        if self.dynamics.derives_steady_thrust and not getattr(self, "_warned_start_thrust", False):
            logger.warning(
                "%s: no thrust in [%.3f, %.3f] holds the initial speed %.3f m/s with %s; "
                "starting at min_thrust. Further occurrences are not logged.",
                type(self).__name__, specs.min_thrust, specs.max_thrust, state.u,
                type(self.dynamics).__name__)
            self._warned_start_thrust = True
        return specs.min_thrust

    @staticmethod
    def normalize_angle(angle: float) -> float:
        """
        Wrap an angle [rad] to [-pi, pi) (geometry.normalize_angle).
        """

        return geometry.normalize_angle(angle)

    @staticmethod
    def _safe_heading_from_vector(vec) -> float:
        """
        Heading angle [rad] of a vector, or 0.0 for a zero vector.
        """

        return geometry.safe_heading_from_vector(vec)

    def _calculate_heading_error(self, target_heading: float, current_heading: float,
                                 dead_zone_deg: float = 5.0) -> float:
        """
        Wrapped heading error target - current [rad]; 0 within +-dead_zone_deg.
        """

        return geometry.heading_error(target_heading, current_heading, dead_zone_deg)

    @staticmethod
    def _distance_from_point_to_line(point: np.ndarray, line_start: np.ndarray, line_end: np.ndarray) -> float:
        """
        Perpendicular distance from `point` to the line through line_start and line_end.
        """

        return geometry.distance_from_point_to_line(point, line_start, line_end)

    @staticmethod
    def segment_point_distance(p1, p2, c) -> float:
        """
        Shortest distance from point c to the segment p1-p2.
        """

        return geometry.segment_point_distance(p1, p2, c)

    @staticmethod
    def _segments_intersect(prev_point: np.ndarray, curr_point: np.ndarray, line_start: np.ndarray,
                            line_end: np.ndarray) -> bool:
        """
        True if segment prev_point-curr_point touches or crosses the line through line_start and line_end.
        """

        return geometry.segments_intersect(prev_point, curr_point, line_start, line_end)

    def _is_near_perpendicular_line(self, checkpoint: dict) -> bool:
        """
        True if the last ship move crossed the checkpoint's perpendicular line.
        """

        line_start, line_end = checkpoint['perpendicular_line']
        return self._segments_intersect(self.previous_ship_pos, self.ship_pos, line_start, line_end)

    @staticmethod
    def _logarithmic_scaling(value: float, value_range: tuple, half_value: float = 10):
        """
        Logarithmic scaling of `value` to [0, 1] (geometry.logarithmic_scaling); a value outside
        value_range is clamped.
        """

        return geometry.logarithmic_scaling(value, value_range, half_value, clamp=True)

    @staticmethod
    def _reduce_path(path: np.ndarray, start_pos: np.ndarray, target_pos: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Cut the trajectory from just after start_pos to target_pos (geometry.reduce_path);
        without target_pos, a start_pos at the last point walks it backwards.
        """

        return geometry.reduce_path(path, start_pos, target_pos, walk_back_without_target=True)

    def los_guidance_heading(self, update_guidance_index: bool = False) -> float:
        """
        Desired LOS heading [rad] toward the current path segment (geometry.los_guidance_heading,
        the LOS law of C. Chen's PhD thesis, section 4.3).

        Waypoint selection (thesis 4.3.3): at a bend, once the ship is within 2*Rk of Pk,
        Pk+1 becomes the current waypoint. That switch is kept in self._los_guidance_idx,
        which never runs behind the env's checkpoint_index.

        Args:
            update_guidance_index: Store that switch for the following steps. Pass True
                from exactly one call per step (_calculate_reward); other calls only read.
        """

        current_checkpoint_idx = min(max(self._los_guidance_idx, self.checkpoint_index), len(self.checkpoints) - 1)
        heading, switch = geometry.los_guidance_heading(
            self.ship_pos, self.checkpoints, current_checkpoint_idx,
            self.ship.specifications.length,   # specifications.length is the Lpp
            self.los_lookahead_coeff,
        )
        if update_guidance_index:
            self._los_guidance_idx = current_checkpoint_idx + 1 if switch else current_checkpoint_idx
        return heading

    def ship_in_open_water(self,
                           ship_position: np.ndarray,
                           enable_bank_collision_check: bool = True,
                           enable_ukc_check: bool = True) -> bool:
        """
        True if `ship_position` is inside the river polygon and has keel clearance (each check optional).
        """

        if enable_bank_collision_check:
            x, y = ship_position[0], ship_position[1]
            min_x, min_y, max_x, max_y = self.polygon_shape.bounds
            if not (min_x <= x <= max_x and min_y <= y <= max_y):
                return False

            contains = self.polygon_shape.contains(Point(ship_position))
        else:
            contains = True

        deep_enough = self._has_enough_keel_clearance() if enable_ukc_check else True
        return bool(contains and deep_enough)

    def sample_point_in_river(self, nbr_samples: int = 1, max_tries: int = 20000) -> np.ndarray:
        """
        Sample up to nbr_samples points inside the river polygon (rejection sampling); float32 (N, 2).
        """

        minx, miny, maxx, maxy = self.polygon_shape.bounds
        rng = self._rng
        samples = []
        tries = 0

        while len(samples) < nbr_samples and tries < max_tries:
            tries += 1
            x = rng.uniform(minx, maxx)
            y = rng.uniform(miny, maxy)

            if self.ship_in_open_water(np.array([x, y])):
                samples.append((x, y))

        if len(samples) < nbr_samples:
            logger.warning("Only generated %d points out of requested %d "
                            "(polygon may be thin or max_tries reached).", len(samples), nbr_samples)

        return np.array(samples, dtype=np.float32)

    def bank_segments(
            self,
            edge_tol: float = 0.01,
            min_cutoff_length: float = 50.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Split the river-polygon boundary into real-bank and map cut-off segments.

        Map cut-offs are straight edges where the depth contour is clipped at
        the map limit; they are not banks. A contour in WORLD.no_cutoff_contours
        has none. Uses WORLD.map_cutoff_lines when the contour has an entry
        there; otherwise a cut-off is a run of consecutive segments on one
        bounding-box side, at least `min_cutoff_length` long (short
        touches, e.g. a bend crest, are banks).
        Cut-offs not aligned with the bounding box are not detected.

        Args:
            edge_tol: Tolerance (m) for lying on a bounding-box side.
            min_cutoff_length: Minimum run length (m) to count as cut-off.

        Returns:
            (bank_segments, cutoff_segments): float64 arrays (K, 2, 2).
        """

        contour_name = os.path.basename(str(self.depth_contour))
        if contour_name in self.WORLD.no_cutoff_contours:
            return self._bank_segments_from_lines(())
        explicit_lines = self.WORLD.map_cutoff_lines.get(contour_name)
        if explicit_lines:
            return self._bank_segments_from_lines(explicit_lines)

        minx, miny, maxx, maxy = self.polygon_shape.bounds
        bank_parts, cutoff_parts = [], []

        for ring in [self.polygon_shape.exterior, *self.polygon_shape.interiors]:
            c = np.asarray(ring.coords, dtype=np.float64)[:, :2]
            if len(c) < 2:
                continue
            segs = np.stack([c[:-1], c[1:]], axis=1)
            seg_len = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
            keep = seg_len > 1e-9                      # drop zero-length
            segs, seg_len = segs[keep], seg_len[keep]
            if len(segs) == 0:
                continue

            # Bounding-box side each segment lies on (0 = none, 1..4 = side).
            x, y = segs[..., 0], segs[..., 1]
            side = np.zeros(len(segs), dtype=int)
            for k, (v, ref) in enumerate(((x, minx), (x, maxx), (y, miny), (y, maxy)), start=1):
                side[(side == 0) & np.all(np.abs(v - ref) <= edge_tol, axis=1)] = k

            # Runs of consecutive same-side segments (may wrap around the ring).
            is_cutoff = np.zeros(len(segs), dtype=bool)
            if np.all(side == side[0]) and side[0] != 0:
                runs = [np.arange(len(segs))]          # whole ring on one side
            else:
                start = int(np.flatnonzero(side != np.roll(side, 1))[0]) if np.any(side != np.roll(side, 1)) else 0
                order = np.roll(np.arange(len(segs)), -start)
                runs, current = [], [order[0]]
                for i in order[1:]:
                    if side[i] == side[current[-1]]:
                        current.append(i)
                    else:
                        runs.append(np.array(current)); current = [i]
                runs.append(np.array(current))
            for run in runs:
                if side[run[0]] != 0 and seg_len[run].sum() >= min_cutoff_length:
                    is_cutoff[run] = True

            bank_parts.append(segs[~is_cutoff])
            cutoff_parts.append(segs[is_cutoff])

        def cat(parts):
            """
            Concatenate the non-empty (n, 2, 2) segment arrays (empty (0, 2, 2) if none).
            """

            parts = [p for p in parts if len(p)]
            return np.concatenate(parts) if parts else np.zeros((0, 2, 2))

        return cat(bank_parts), cat(cutoff_parts)

    def _bank_segments_from_lines(
            self,
            lines: Tuple[Tuple[Tuple[float, float], ...], ...],
            tolerance: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        As `bank_segments`, using explicit cut-off lines (WORLD.map_cutoff_lines).

        A segment is a cut-off when its end points and midpoint all lie within
        `tolerance` of the same line. Warns for a line that matches nothing.

        Args:
            lines: Cut-off polylines in world coordinates (m).
            tolerance: Maximum distance (m) to a line; None: the world's
                cutoff_line_tolerance.

        Returns:
            (bank_segments, cutoff_segments): float64 arrays (K, 2, 2).
        """

        if tolerance is None:
            tolerance = self.WORLD.cutoff_line_tolerance
        line_geoms = [LineString(np.asarray(line, dtype=np.float64)) for line in lines]

        segments = []
        for ring in [self.polygon_shape.exterior, *self.polygon_shape.interiors]:
            c = np.asarray(ring.coords, dtype=np.float64)[:, :2]
            if len(c) < 2:
                continue
            segs = np.stack([c[:-1], c[1:]], axis=1)
            segs = segs[np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1) > 1e-9]
            if len(segs):
                segments.append(segs)
        if not segments:
            return np.zeros((0, 2, 2)), np.zeros((0, 2, 2))
        segs = np.concatenate(segments)

        starts = shapely.points(segs[:, 0])
        ends = shapely.points(segs[:, 1])
        mids = shapely.points(segs.mean(axis=1))
        is_cutoff = np.zeros(len(segs), dtype=bool)
        for k, line in enumerate(line_geoms):
            near = np.asarray((shapely.distance(line, starts) <= tolerance)
                              & (shapely.distance(line, ends) <= tolerance)
                              & (shapely.distance(line, mids) <= tolerance), dtype=bool)
            is_cutoff |= near
            if not near.any():
                logger.warning("MAP_CUTOFF_LINES entry %d %s matches no boundary segment within "
                               "%.0f m; check its coordinates.", k, list(line.coords), tolerance)

        return segs[~is_cutoff], segs[is_cutoff]

    def sample_point_near_bank(
            self,
            nbr_samples: int = 1,
            min_distance: float = 20.0,
            max_distance: float = 135.0,
            edge_tol: float = 0.01,
            min_cutoff_length: float = 50.0,
            max_tries: Optional[int] = None,
    ) -> np.ndarray:
        """
        Sample river points whose distance to the nearest real bank is in
        [min_distance, max_distance], stepping perpendicular from random bank points
        into the water. Points closer than max_distance to a map cut-off edge are
        rejected. Uses self._rng.

        Args:
            nbr_samples: Number of points to return.
            min_distance: Lower bound of the distance band to the nearest real bank (m).
            max_distance: Upper bound of that band (m); also the minimum distance to a map cut-off edge.
            edge_tol: Passed to `bank_segments`.
            min_cutoff_length: Passed to `bank_segments`.
            max_tries: Candidate budget; default 200 * nbr_samples + 1000.

        Returns:
            Float32 array (M, 2), M <= nbr_samples (warns when M < nbr_samples).

        Raises:
            ValueError: If the distance band is invalid.
        """

        if nbr_samples <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        if not (0.0 <= min_distance < max_distance):
            raise ValueError(
                f"Need 0 <= min_distance < max_distance, got [{min_distance}, {max_distance}]"
            )

        bank, cutoff = self.bank_segments(edge_tol, min_cutoff_length)
        if len(bank) == 0:
            logger.warning("No real-bank segments found (all boundary segments look like map "
                           "cut-off edges); no near-bank points sampled.")
            return np.zeros((0, 2), dtype=np.float32)

        bank_geom = shapely.multilinestrings(bank)
        cutoff_geom = shapely.multilinestrings(cutoff) if len(cutoff) else None

        a, b = bank[:, 0], bank[:, 1]
        seg_vec = b - a
        seg_len = np.linalg.norm(seg_vec, axis=1)
        unit = seg_vec / seg_len[:, None]
        normal = np.stack([-unit[:, 1], unit[:, 0]], axis=1)   # left-hand normal
        seg_prob = seg_len / seg_len.sum()

        rng = self._rng
        max_tries = int(max_tries) if max_tries is not None else 200 * nbr_samples + 1000
        samples = []
        n_found, tries = 0, 0

        while n_found < nbr_samples and tries < max_tries:
            batch = int(min(max(4 * (nbr_samples - n_found), 64), max_tries - tries))
            tries += batch

            idx = rng.choice(len(bank), size=batch, p=seg_prob)
            foot = a[idx] + rng.uniform(0.0, 1.0, size=(batch, 1)) * seg_vec[idx]
            d = rng.uniform(min_distance, max_distance, size=(batch, 1))

            # Water side is unknown (differs for islands): try left, else right.
            left = foot + normal[idx] * d
            right = foot - normal[idx] * d
            left_in = shapely.contains_xy(self.polygon_shape, left[:, 0], left[:, 1])
            cand = np.where(left_in[:, None], left, right)
            inside = shapely.contains_xy(self.polygon_shape, cand[:, 0], cand[:, 1])
            cand = cand[inside]
            if len(cand) == 0:
                continue

            pts = shapely.points(cand)
            d_bank = shapely.distance(bank_geom, pts)
            ok = (d_bank >= min_distance) & (d_bank <= max_distance)
            if cutoff_geom is not None:
                ok &= shapely.distance(cutoff_geom, pts) >= max_distance

            for p in cand[ok][: nbr_samples - n_found]:
                samples.append(p)
            n_found = len(samples)

        if n_found < nbr_samples:
            logger.warning("Only generated %d near-bank points out of requested %d "
                           "(band [%.1f, %.1f] m may not fit the polygon, or max_tries reached).",
                           n_found, nbr_samples, min_distance, max_distance)

        return np.asarray(samples, dtype=np.float32).reshape(-1, 2)

    def ray_cast_distance(
            self,
            origin: Tuple[float, float],
            end_point: Tuple[float, float],
            max_distance: float = 200.0,
    ) -> float:
        """
        Distance [m] from `origin` to the nearest river-boundary hit on the segment
        origin to end_point, clipped to [0, max_distance] (max_distance if no hit).

        Args:
            origin: (x, y) ray start, world frame [m].
            end_point: (x, y) ray end; place it at least max_distance from origin.
            max_distance: Sensor range [m].
        """

        ray = LineString([origin, end_point])
        hit = self.polygon_shape.boundary.intersection(ray)

        if hit.is_empty:
            return max_distance

        origin_pt = Point(origin)

        if hit.geom_type == 'Point':
            dist = origin_pt.distance(hit)
        elif isinstance(hit, (MultiPoint, GeometryCollection)):
            # Skip a near-zero self-hit (ship exactly on the boundary).
            dists = [origin_pt.distance(g) for g in hit.geoms if not g.is_empty]
            far = [d for d in dists if d > 1e-6]
            dist = min(far) if far else 0.0
        else:
            # (Multi)LineString: ray collinear with a boundary segment.
            dist = origin_pt.distance(hit)

        return float(min(dist, max_distance))

    def ray_cast_distances_batch(
            self,
            origin: Tuple[float, float],
            end_points: np.ndarray,
            max_distance: float = 200.0,
    ) -> np.ndarray:
        """
        Vectorized ray_cast_distance for N rays from a common origin (Shapely 2
        array operations; only MultiPoint/GeometryCollection hits are fixed up in
        Python).

        Args:
            origin: (x, y) start point shared by all rays (world frame).
            end_points: (N, 2) ray end points, each at least max_distance from origin.
            max_distance: Sensor range [m].

        Returns:
            float32 (N,) distances clipped to [0, max_distance].
        """

        # Cache the boundary object to avoid re-extracting it every call.
        if self._boundary_cache is None:
            self._boundary_cache = self.polygon_shape.boundary

        boundary = self._boundary_cache
        origin_pt = Point(origin)
        n = len(end_points)

        origins_arr = np.tile(np.asarray(origin, dtype=np.float64), (n, 1))
        ends_arr = np.asarray(end_points, dtype=np.float64)
        coords = np.stack([origins_arr, ends_arr], axis=1)  # (n, 2, 2)
        rays = shapely.linestrings(coords)

        hits = np.asarray(shapely.intersection(boundary, rays))

        # Correct except for MultiPoint/GeometryCollection hits, which may contain
        # a near-zero self-hit; those are fixed below.
        dists = shapely.distance(origin_pt, hits)

        # NaN (empty hit) means nothing within range.
        dists = np.where(np.isnan(dists), max_distance, dists)

        geom_types = shapely.get_type_id(hits)
        # GEOS type ids: 4 = MultiPoint, 7 = GeometryCollection
        mixed_mask = np.isin(geom_types, (4, 7))
        if mixed_mask.any():
            for i in np.flatnonzero(mixed_mask):
                hit = hits[i]
                assert isinstance(hit, (MultiPoint, GeometryCollection)), (
                    f"GEOS type id {geom_types[i].tolist()} should imply MultiPoint/GeometryCollection"
                )
                sub_dists = [origin_pt.distance(g) for g in hit.geoms if not g.is_empty]
                far = [d for d in sub_dists if d > 1e-6]
                dists[i] = min(far) if far else 0.0

        distances = np.minimum(dists, max_distance).astype(np.float32)
        return distances

    def bank_beam_distances(self, state: Optional[VesselState] = None) -> Tuple[Optional[float], Optional[float]]:
        """
        Distances [m] to the real port and starboard banks along the beam rays (map
        cut-offs ignored). Bank-distance provider of the UGent surrogates, called every sub-step.

        Args:
            state: Vessel state to cast from; defaults to the env's own state.

        Returns:
            (dist_port, dist_starboard); None if no bank within RAY_MAX_DISTANCE.
        """

        if self._bank_lines_cache is None:
            bank_segs, _ = self.bank_segments()
            lines = np.asarray(shapely.linestrings(bank_segs)) if len(bank_segs) else np.empty(0, dtype=object)
            self._bank_lines_cache = (lines, shapely.STRtree(lines))
        lines, tree = self._bank_lines_cache

        if state is None:
            state = self.phys_sim.state
        origin = np.array([state.x, state.y], dtype=np.float64)
        angles = ray_world_angles(state.heading)[[_PORT_BEAM_RAY_IDX, _STARBOARD_BEAM_RAY_IDX]]
        ends = origin + RAY_MAX_DISTANCE * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        rays = np.asarray(shapely.linestrings(np.stack([np.tile(origin, (2, 1)), ends], axis=1)))

        # Nearest hit per ray, among the segments the index returns.
        ray_idx, seg_idx = tree.query(rays, predicate="intersects")
        nearest: List[Optional[float]] = [None, None]
        if len(ray_idx):
            dists = np.asarray(shapely.distance(Point(origin), shapely.intersection(lines[seg_idx], rays[ray_idx])),
                               dtype=np.float64)
            for i, d in zip(ray_idx, dists):
                if not np.isnan(d) and (nearest[i] is None or d < nearest[i]):
                    nearest[i] = float(d)
        return nearest[0], nearest[1]

    def randomize(self, randomization_scale: Optional[float] = None) -> None:
        """
        Perturb the initial position uniformly by up to +-randomization_scale per
        axis. No-op with FH, which always rewinds to its initialization state.

        Args:
            randomization_scale: New scale; None keeps the current one.

        Raises:
            ValueError: If randomization_scale is not positive.
        """

        if self._fh_sim is not None:
            return  # Intentional no-op when driven by the FH Simulator

        if randomization_scale is not None:
            if randomization_scale <= 0:
                raise ValueError("randomization_scale must be positive")

            self.randomization_scale = randomization_scale

        # Use the env's own generator so `reset(seed=...)` makes this reproducible.
        ran_gen = self._rng

        perturbation = ran_gen.uniform(
            low=-self.randomization_scale,
            high=self.randomization_scale,
            size=self.initial_ship_pos.shape
        )

        if self.start_pos is not None:
            self.initial_ship_pos = np.clip(self.start_pos + perturbation,
                                            self.WORLD.min_grid_pos, self.WORLD.max_grid_pos)
        else:
            self.initial_ship_pos = np.clip(np.array([5.0, 5.0], dtype=np.float32) + perturbation,
                                            self.WORLD.min_grid_pos, self.WORLD.max_grid_pos)

    def _on_draw(self, event) -> None:
        """
        Refresh the cached blit background after a redraw (e.g. zoom or pan).
        """

        if event.canvas is self.fig.canvas:
            # noinspection PyUnresolvedReferences
            self.background = self.fig.canvas.copy_from_bbox(self.ax.bbox)

    def render(self) -> None:
        """
        Draw the ship and heading (human render mode only), using blitting where possible.
        """

        if self.render_mode != 'human':
            return

        # Initialize plotting objects once
        if self.initialize_plots and not hasattr(self, 'ship_plot'):
            self._initialize_rendering()
            self._draw_fixed_landmarks()
            plt.show(block=False)
            plt.pause(0.001)
            self.fig.canvas.draw()
            # noinspection PyUnresolvedReferences
            self.background = self.fig.canvas.copy_from_bbox(self.ax.bbox)
            self.fig.canvas.mpl_connect('draw_event', self._on_draw)

        canvas = self.fig.canvas

        def _safe(callable_obj):
            """
            Call `callable_obj()`, ignoring rendering errors so they cannot abort the simulation.
            """

            try:
                callable_obj()
            except (RuntimeError, AttributeError, TypeError, ValueError):
                pass

        # Restore background for blit optimization when available
        if hasattr(self, 'background'):
            # noinspection PyUnresolvedReferences
            _safe(lambda: canvas.restore_region(self.background))

        # Update ship and heading graphics
        heading_line_length = 30.0
        self.ship_plot.set_data(self.ship_pos[0:1], self.ship_pos[1:2])
        heading_x = self.ship_pos[0] + np.cos(self.phys_sim.state.heading) * heading_line_length
        heading_y = self.ship_pos[1] + np.sin(self.phys_sim.state.heading) * heading_line_length
        self.heading_line.set_data([self.ship_pos[0], heading_x], [self.ship_pos[1], heading_y])

        # Try blitting for efficient updates; otherwise draw everything
        try:
            if hasattr(self.fig.canvas, 'blit'):
                self.ax.draw_artist(self.ship_plot)
                self.ax.draw_artist(self.heading_line)
                self.fig.canvas.blit(self.ax.bbox)
            else:
                self.fig.canvas.draw()
        except (RuntimeError, AttributeError, TypeError, ValueError):
            # Fallback to safe full redraw
            _safe(self.fig.canvas.draw)

        # Flush pending GUI events.
        _safe(lambda: self.fig.canvas.start_event_loop(0.0001))

    def close(self) -> None:
        """
        Close the render window, if any.
        """

        if self.render_mode == 'human' and hasattr(self, 'fig'):
            try:
                plt.close(self.fig)
            except (RuntimeError, AttributeError):
                pass
