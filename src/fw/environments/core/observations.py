"""
Path-following observations of the ship navigation environments, one strategy per
layout. An env class names its strategy in OBSERVATION; ShipNavEnv's
_initialize_observation_space() and _get_obs() delegate to it:

    CheckpointObs    PySimEnv: 13 features, plus observed wind and current
    LegacyColavObs   COLAV with the legacy profile: 12 features, plus zero wind/current slots
    CircleObs        PySimTowingTankEnv: 6 + 2N - 1 features for N observation circles

Strategies hold no state: they read the env they are given, so one instance serves
every env and its deep copies.
"""

import math
import numpy as np
import gymnasium as gym

from typing import List, Optional, Sequence, Tuple

EPSILON = 1e-9

# Observation circles [m]: concentric circles centred on the ship. Each uses the first
# forward intersection by cumulative path distance, or the specified look-ahead/endpoint
# fallback. Radii must be positive and strictly increasing; the observation size
# follows their number (N circles -> OBS_BASE_FEATURE_COUNT + N + (N - 1) features).
OBSERVATION_CIRCLE_RADII_M = (3.0, 5.0, 10.0)
# surge, sway, yaw, cross-track error, previous rudder, LOS guidance
OBS_BASE_FEATURE_COUNT = 6
# The last segment is extended beyond the final checkpoint by this multiple of the largest
# observation radius (2 x 10 m = 20 m in the default configuration).
END_EXTENSION_RADIUS_MULTIPLE = 2.0


# -----------------------
# Shared features
# -----------------------
def _checkpoint_position(env, index: int) -> np.ndarray:
    """
    Position of checkpoint `index`; beyond the last one, extrapolated along the last
    path segment.
    """

    last = len(env.checkpoints) - 1
    if index <= last:
        return env.checkpoints[index]['pos']
    return env.checkpoints[last]['pos'] + 2 * (index - last) * env.direction_last_path


def _velocities(env, surge_scale: float, yaw_rate_scale: float) -> np.ndarray:
    """
    Surge, sway and yaw rate over their scales (sway: the ship's limit), clipped to [-1, 1].
    """

    state = env.phys_sim.state
    return np.array([
        np.clip(state.u / surge_scale, -1, 1),
        np.clip(state.v / env.ship.specifications.sway_limits[1], -1, 1),
        np.clip(state.r / yaw_rate_scale, -1, 1)
    ], dtype=np.float32)


def _signed_cross_track_error(env, prev_pos: np.ndarray, current_pos: np.ndarray) -> float:
    """
    Log-scaled cross-track error to the line prev_pos-current_pos, positive to port.
    """

    error = env._logarithmic_scaling(
        value=env._distance_from_point_to_line(env.ship_pos, prev_pos, current_pos),
        value_range=(0, env.WORLD.max_checkpoints_distance),
        half_value=env.WORLD.cross_track_half_value)

    track_vec = current_pos - prev_pos
    ship_vec = env.ship_pos - prev_pos
    # 2-D cross product written out (np.cross on 2-D vectors is deprecated since NumPy 2.0).
    cross_z = track_vec[0] * ship_vec[1] - track_vec[1] * ship_vec[0]
    return error * (1.0 if cross_z >= 0.0 else -1.0)


def _heading_error(env, direction: np.ndarray) -> float:
    """
    Heading error [rad] of the ship to a direction vector, without dead zone.
    """

    return env._calculate_heading_error(env._safe_heading_from_vector(direction), env.phys_sim.state.heading, 0.0)


def _los_heading_error(env) -> float:
    """
    Heading error [rad] of the ship to the LOS guidance heading, without dead zone.
    """

    return env._calculate_heading_error(env.los_guidance_heading(), env.phys_sim.state.heading, 0.0)


def _unit_box(size: int) -> gym.spaces.Box:
    """
    float32 Box [-1, 1] of the given size.
    """

    return gym.spaces.Box(low=np.full(size, -1.0, dtype=np.float32), high=np.full(size, 1.0, dtype=np.float32),
                          dtype=np.float32)


# -----------------------
# Strategies
# -----------------------
class ObservationStrategy:
    """
    A path-following observation layout.
    """

    USES_YAW_RATE_OBS_SCALE: bool = True
    """
    False: ignores env.yaw_rate_obs_scale, so a loaded policy's stored scale is not applied to the env.
    """

    def space(self, env) -> gym.spaces.Box:
        """
        Observation space for `env` (called at the end of its construction).
        """

        raise NotImplementedError

    def observe(self, env) -> np.ndarray:
        """
        Normalized float32 observation of the env's current state.
        """

        raise NotImplementedError


class _CheckpointFeatures(ObservationStrategy):
    """
    Velocities and the checkpoint-based features CheckpointObs and LegacyColavObs share:
    distances to the current and next checkpoint, cross-track error and four heading errors.
    """

    @staticmethod
    def _path_features(env, velocities: np.ndarray) -> List:
        """
        The first 10 features, in FEATURES order.
        """

        current_idx = env.checkpoint_index
        prev_pos = env.checkpoints[max(0, current_idx - 1)]['pos']
        current_pos = _checkpoint_position(env, current_idx)
        next_pos = _checkpoint_position(env, current_idx + 1)

        norm_distance = env._logarithmic_scaling(
            value=float(np.linalg.norm(env.ship_pos - current_pos)),
            value_range=(0, env.WORLD.max_checkpoints_distance),
            half_value=0.5 * env.WORLD.checkpoints_distance)

        norm_next_distance = env._logarithmic_scaling(
            value=float(np.linalg.norm(env.ship_pos - next_pos)),
            value_range=(0, 2 * env.WORLD.max_checkpoints_distance),
            half_value=1.5 * env.WORLD.checkpoints_distance)

        return [
            velocities,
            2 * norm_distance - 1,
            2 * norm_next_distance - 1,
            _signed_cross_track_error(env, prev_pos, current_pos),
            _heading_error(env, current_pos - env.ship_pos) / np.pi,
            _heading_error(env, next_pos - env.ship_pos) / np.pi,
            _heading_error(env, current_pos - prev_pos) / np.pi,
            _heading_error(env, next_pos - prev_pos) / np.pi,
        ]


class CheckpointObs(_CheckpointFeatures):
    """
    PySimEnv's observation: FEATURES, then 2 wind and 2 current features when observed
    (fw.environments.wind_current_obs). Surge is scaled by env._surge_cap(), yaw rate by
    env.yaw_rate_obs_scale; rudder and thrust are the actual values on the scale of the
    policy action (before the first step, thrust shows the start thrust).
    """

    FEATURES: Tuple[str, ...] = (
        "surge velocity", "sway velocity", "yaw rate",
        "distance to current checkpoint", "distance to next checkpoint", "cross-track error",
        "heading error to current checkpoint", "heading error to next checkpoint",
        "heading error to current segment", "heading error to previous-to-next checkpoint line",
        "actual rudder angle", "LOS heading error", "actual thrust",
    )

    def space(self, env) -> gym.spaces.Box:
        """
        Box in [-1, 1]: FEATURES plus the observed wind and current features.
        """

        return _unit_box(len(self.FEATURES) + env.wind_current.obs_dim)

    def observe(self, env) -> np.ndarray:
        """
        Normalized float32 observation.
        """

        # Inverse of ActionMapper.
        specs = env.ship.specifications
        norm_rudder = float(np.clip(env.performed_action[0] / specs.max_rudder_angle, -1.0, 1.0))
        norm_thrust = float(np.clip(2.0 * (env.performed_action[1] - specs.min_thrust)
                                    / (specs.max_thrust - specs.min_thrust) - 1.0, -1.0, 1.0))

        parts = self._path_features(env, _velocities(env, env._surge_cap(), env.yaw_rate_obs_scale))
        parts += [norm_rudder, _los_heading_error(env) / np.pi, norm_thrust]
        if env.wind_current.obs_dim:
            parts.append(env._wind_current_features())
        return np.hstack(parts).astype(np.float32)


class LegacyColavObs(_CheckpointFeatures):
    """
    The legacy COLAV profile's observation, which existing COLAV policies were trained on: FEATURES,
    then 2 zeros each for env.wind and env.current. Velocities are scaled by the ship's
    limits; the rudder is the raw previous rudder angle [rad]; there is no thrust.
    """

    USES_YAW_RATE_OBS_SCALE: bool = False

    FEATURES: Tuple[str, ...] = CheckpointObs.FEATURES[:10] + ("previous rudder angle [rad]", "LOS heading error")

    def space(self, env) -> gym.spaces.Box:
        """
        Box in [-1, 1]: FEATURES plus the wind and current slots.
        """

        return _unit_box(len(self.FEATURES) + 2 * int(env.wind) + 2 * int(env.current))

    def observe(self, env) -> np.ndarray:
        """
        Normalized float32 observation.
        """

        specs = env.ship.specifications
        parts = self._path_features(env, _velocities(env, specs.surge_limits[1], specs.yaw_rate_limits[1]))
        parts += [env.performed_action[0], _los_heading_error(env) / np.pi]
        # Placeholders: the dynamics models of the COLAV envs have no wind or current.
        parts.append(np.zeros(2 * int(env.wind) + 2 * int(env.current), dtype=np.float32))
        return np.hstack(parts).astype(np.float32)


def circle_crossings(polyline: np.ndarray, arc: np.ndarray, centre: np.ndarray,
                     radius: float) -> List[Tuple[np.ndarray, float]]:
    """
    All points of a polyline at distance `radius` from `centre`, in forward order.

    Args:
        polyline: (M, 2) vertices in forward order.
        arc: (M,) cumulative arc length of each vertex [m].
        centre: Circle centre (the ship position).
        radius: Circle radius [m].

    Returns:
        (point, arc_length) per crossing, sorted by arc length. A crossing at a shared vertex
        is listed once.
    """

    found: List[Tuple[np.ndarray, float]] = []
    for i in range(len(polyline) - 1):
        seg_len = arc[i + 1] - arc[i]
        if seg_len <= EPSILON:
            continue
        start = polyline[i]
        direction = polyline[i + 1] - start
        offset = start - centre
        qa = float(direction @ direction)
        qb = 2.0 * float(offset @ direction)
        qc = float(offset @ offset) - radius * radius
        disc = qb * qb - 4.0 * qa * qc
        if disc < 0.0:
            continue
        root = math.sqrt(disc)
        for t in sorted(((-qb - root) / (2.0 * qa), (-qb + root) / (2.0 * qa))):
            if 0.0 <= t <= 1.0:
                s = float(arc[i] + t * seg_len)
                if found and abs(s - found[-1][1]) <= EPSILON:
                    continue
                found.append((start + t * direction, s))
    return found


def validated_circle_radii(radii: Optional[Sequence[float]]) -> Tuple[float, ...]:
    """
    Observation circle radii [m] as a tuple: at least one, all positive, strictly increasing.

    Raises:
        ValueError: No radius, a non-positive radius, or radii not strictly increasing.
    """

    values = tuple(float(r) for r in (OBSERVATION_CIRCLE_RADII_M if radii is None else radii))
    if not values:
        raise ValueError("observation_circle_radii needs at least one radius.")
    if any(r <= 0.0 for r in values):
        raise ValueError(f"Observation circle radii must be positive, got {values}.")
    if any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError(f"Observation circle radii must be strictly increasing, got {values}.")
    return values


class CircleObs(ObservationStrategy):
    """
    PySimTowingTankEnv's observation, with N observation circles
    (env.observation_circle_radii):
      6 base features: surge, sway, yaw velocities, cross-track error, previous rudder
        angle, LOS error;
      N heading errors, one to each circle's selected forward-path target;
      N - 1 parallel heading errors, one per pair of consecutive targets.
    """

    def space(self, env) -> gym.spaces.Box:
        """
        Box in [-1, 1] of 6 + 2N - 1 values.
        """

        n_circles = len(env.observation_circle_radii)
        return _unit_box(OBS_BASE_FEATURE_COUNT + n_circles + (n_circles - 1))

    def observe(self, env) -> np.ndarray:
        """
        Normalized float32 observation. Checkpoints beyond the last one are extrapolated
        along the last path segment (used by the cross-track error and the LOS guidance).
        """

        specs = env.ship.specifications
        prev_pos = env.checkpoints[max(0, env.checkpoint_index - 1)]['pos']
        current_pos = _checkpoint_position(env, env.checkpoint_index)

        # Heading errors to the observation circles' intersections with the forward path,
        # and parallel to the segments joining consecutive intersections
        polyline, arc, points, arc_positions = self._circle_intersections(env)
        ship = np.asarray(env.ship_pos, dtype=np.float64)

        circle_errors = [
            _heading_error(env, point - ship)
            for point in points
        ]

        parallel_errors = []
        final_checkpoint = np.asarray(env.checkpoints[-1]['pos'], dtype=np.float64)
        for k in range(len(points) - 1):
            segment = points[k + 1] - points[k]
            if np.linalg.norm(segment) <= EPSILON:
                both_at_final = (
                    np.linalg.norm(points[k] - final_checkpoint) <= EPSILON
                    and np.linalg.norm(points[k + 1] - final_checkpoint) <= EPSILON
                )
                if both_at_final:
                    # Several circles clamped to the same final checkpoint. Their
                    # connecting vector is zero, so use the tangent of the original path at
                    # the destination (not the virtual extension beyond it).
                    segment = self._final_path_tangent(env)
                else:
                    # Several circles fell back to the ship's projection onto the path
                    # (see _circle_intersections); arc_positions[k + 1] is 0 here, so
                    # _path_direction_at returns the path tangent at the projection.
                    # This branch also covers any other coincident targets (e.g.
                    # tangential intersections reported by adjacent circles).
                    segment = self._path_direction_at(polyline, arc, arc_positions[k + 1])
            parallel_errors.append(_heading_error(env, segment))

        return np.hstack([
            _velocities(env, specs.surge_limits[1], specs.yaw_rate_limits[1]),
            _signed_cross_track_error(env, prev_pos, current_pos),
            env.performed_action[0],                                # Previous rudder angle
            _los_heading_error(env) / np.pi,
            np.asarray(circle_errors, dtype=np.float64) / np.pi,    # Heading error per circle
            np.asarray(parallel_errors, dtype=np.float64) / np.pi,  # Parallel error per segment pair
        ]).astype(np.float32)

    def _circle_intersections(self, env) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[float]]:
        """Select one forward-path target for each observation circle.

        Selection is based on cumulative distance along the remaining reference path, not on
        bearing relative to the ship heading. This makes the selected target unambiguous around
        U-turns, where multiple intersections can have similar bearings.

        Per circle:
          * If an intersection exists at or before the final checkpoint, use the one with the
            smallest cumulative path distance from the projection at the start of the polyline.
          * If intersections exist only beyond the final checkpoint, clamp the target to the
            final checkpoint.
          * If no intersection exists anywhere on the remaining path (including its virtual
            extension), use the ship's projection onto the path: the first vertex of the
            remaining reference path. The ship is off the path in this case (a circle centred
            on the path always intersects the path, and the extension is at least
            2 x max(radii) long, so the circle always reaches either the real path or the
            extension), so the projection is distinct from the ship and the ship-to-target
            heading is well-defined.

        When several circles fall back to the same projection, their connecting vector is zero;
        the parallel-heading calculation in observe resolves the coincidence using the path
        tangent at the projection (see the coincident-target branch there).

        Returns:
            (polyline, arc, target points, arc lengths of the targets).
        """

        polyline, arc, arc_end, _ = self._remaining_reference_path(env)
        centre = np.asarray(env.ship_pos, dtype=np.float64)
        final = np.asarray(env.checkpoints[-1]['pos'], dtype=np.float64)

        points: List[np.ndarray] = []
        arc_positions: List[float] = []

        for radius in env.observation_circle_radii:
            candidates = circle_crossings(polyline, arc, centre, radius)
            before_final = [candidate for candidate in candidates
                            if candidate[1] <= arc_end + EPSILON]

            if before_final:
                # Arc length is the sum of all remaining-path segments from the projection
                # to the intersection. The smallest value is the first forward intersection.
                point, s = min(before_final, key=lambda candidate: candidate[1])
                if s > arc_end:
                    # Numerical tolerance may classify a point infinitesimally beyond the end
                    # as an endpoint intersection.
                    point, s = final.copy(), arc_end
                points.append(np.asarray(point, dtype=np.float64))
                arc_positions.append(float(s))
            elif candidates:
                # The circle intersects only the virtual extension beyond the real destination.
                # Keep the target exactly at the final checkpoint; do not extend it past the end.
                points.append(final.copy())
                arc_positions.append(arc_end)
            else:
                # No intersection: use the ship's projection onto the path (vertex 0 of
                # the remaining reference path). The ship is off the path, so this is a
                # well-defined target distinct from the ship. arc_position 0 lets the
                # parallel-heading fallback in observe use the path tangent at the
                # projection when several circles fall back here.
                points.append(polyline[0].copy())
                arc_positions.append(0.0)

        return polyline, arc, points, arc_positions

    def _remaining_reference_path(self, env) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        """
        The remaining reference path. It starts at the ship's position projected onto its current
        segment (the traversed part is ignored), runs through the checkpoints ahead, and ends with
        the last segment extended beyond the final checkpoint.

        Returns:
            (vertices (M, 2), cumulative arc length (M,) [m], arc length of the final checkpoint [m],
            unit direction of the last path segment).
        """

        last = len(env.checkpoints) - 1
        seg = min(max(0, env.checkpoint_index - 1), last - 1)
        a = np.asarray(env.checkpoints[seg]['pos'], dtype=np.float64)
        b = np.asarray(env.checkpoints[seg + 1]['pos'], dtype=np.float64)
        ship = np.asarray(env.ship_pos, dtype=np.float64)
        d = b - a
        denom = float(d @ d)
        t = 0.0 if denom <= EPSILON else float(np.clip(float((ship - a) @ d) / denom, 0.0, 1.0))
        projection = a + t * d

        final = np.asarray(env.checkpoints[last]['pos'], dtype=np.float64)
        unit_end = self._final_path_tangent(env)
        extension = END_EXTENSION_RADIUS_MULTIPLE * max(env.observation_circle_radii)

        vertices = [projection]
        vertices += [np.asarray(cp['pos'], dtype=np.float64) for cp in env.checkpoints[seg + 1:]]
        vertices.append(final + extension * unit_end)
        polyline = np.array(vertices, dtype=np.float64)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(polyline, axis=0), axis=1))])
        arc_end = float(arc[last - seg])   # vertex 0 is the projection; the final checkpoint is at last - seg
        return polyline, arc, arc_end, unit_end

    @staticmethod
    def _final_path_tangent(env) -> np.ndarray:
        """Return the unit tangent of the original reference path at its final checkpoint."""

        final = np.asarray(env.checkpoints[-1]['pos'], dtype=np.float64)
        for index in range(len(env.checkpoints) - 2, -1, -1):
            previous = np.asarray(env.checkpoints[index]['pos'], dtype=np.float64)
            tangent = final - previous
            tangent_length = float(np.linalg.norm(tangent))
            if math.isfinite(tangent_length) and tangent_length > EPSILON:
                return tangent / tangent_length

        # A completely degenerate reference path has no defined tangent.
        return np.array([1.0, 0.0], dtype=np.float64)

    @staticmethod
    def _path_direction_at(polyline: np.ndarray, arc: np.ndarray, s: float) -> np.ndarray:
        """
        Unit direction of the path at arc length s; the last non-degenerate segment at the end.
        """

        lengths = np.diff(arc)
        valid = np.flatnonzero(lengths > EPSILON)
        if valid.size == 0:
            return np.array([1.0, 0.0], dtype=np.float64)
        for i in valid:
            if arc[i + 1] >= s - EPSILON:
                return (polyline[i + 1] - polyline[i]) / lengths[i]
        i = valid[-1]
        return (polyline[i + 1] - polyline[i]) / lengths[i]
