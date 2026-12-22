"""
Geometry and guidance functions shared by the ship navigation environments
(PySimEnv, PySimTowingTankEnv and the COLAV envs built on them).
Pure functions: they read their arguments and change nothing.
"""

import math
import logging
import numpy as np

from typing import List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

EPSILON = 1e-9

# LOS acceptance-circle coefficient w (Rk = w * Lpp), thesis default (p. 118).
LOS_ACCEPTANCE_COEFF = 0.5

# LOS collinearity tolerance (~1 deg) for previous, current and next waypoint: our
# choice, the thesis gives none.
LOS_COLLINEAR_TOLERANCE = 1.0 / 57.0


def normalize_angle(angle: float) -> float:
    """
    Wrap an angle [rad] to [-pi, pi).
    """

    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def safe_heading_from_vector(vec) -> float:
    """
    Heading angle [rad] of a vector, or 0.0 for a zero vector.
    """

    if np.linalg.norm(vec) > 0.0:
        return float(np.arctan2(vec[1], vec[0]))
    return 0.0


def heading_error(target_heading: float, current_heading: float, dead_zone_deg: float = 5.0) -> float:
    """
    Wrapped heading error target - current [rad]; 0 within +-dead_zone_deg.
    """

    error = normalize_angle(target_heading - current_heading)
    dead_zone = np.radians(dead_zone_deg)
    return 0.0 if abs(error) < dead_zone else error


def distance_from_point_to_line(point: np.ndarray, line_start: np.ndarray, line_end: np.ndarray) -> float:
    """
    Perpendicular distance from `point` to the infinite line through line_start and
    line_end (distance to line_start if they coincide).
    """

    line_vec = line_end - line_start
    point_vec = point - line_start
    line_mag_squared = np.dot(line_vec, line_vec)

    if line_mag_squared == 0.0:
        return float(np.linalg.norm(point - line_start))

    projection_scalar = np.dot(point_vec, line_vec) / line_mag_squared
    projected_point = line_start + projection_scalar * line_vec
    return float(np.linalg.norm(point - projected_point))


def segment_point_distance(p1, p2, c) -> float:
    """
    Shortest distance from point c to the segment p1-p2.
    """

    if np.allclose(p1, p2):
        return float(np.linalg.norm(c - p1))

    v = p2 - p1
    w = c - p1

    t = float(np.dot(w, v) / np.dot(v, v))
    t = min(1.0, max(0.0, t))

    closest = p1 + t * v
    return float(np.linalg.norm(c - closest))


def segments_intersect(prev_point: np.ndarray, curr_point: np.ndarray, line_start: np.ndarray,
                       line_end: np.ndarray) -> bool:
    """
    True if segment prev_point-curr_point touches or crosses the infinite line through
    line_start and line_end.
    """

    def _orientation(a, b, c):
        """
        2D cross product: > 0 if c is left of line ab, < 0 if right, 0 if collinear.
        """

        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1 = _orientation(line_start, line_end, prev_point)
    o2 = _orientation(line_start, line_end, curr_point)

    if abs(o1) <= EPSILON or abs(o2) <= EPSILON:
        return True

    return (o1 > 0 > o2) or (o1 < 0 < o2)


def logarithmic_scaling(value: float, value_range: tuple, half_value: float = 10, clamp: bool = True) -> float:
    """
    Map `value` from value_range = (min, max) to [0, 1] on a logarithmic curve with
    f(min) = 0, f(max) = 1 and f(half_value) = 0.5.

    Args:
        value: Value to scale.
        value_range: (min, max).
        half_value: Value that maps to 0.5.
        clamp: Clamp a value outside value_range (logged at debug level); False
            raises instead.

    Raises:
        ValueError: With clamp False, if value lies outside value_range.
    """

    min_value, max_value = value_range

    if clamp:
        clamped = max(min_value, min(value, max_value))
        if clamped != value:
            logger.debug("Value %s clamped to [%s, %s]", value, min_value, max_value)
    else:
        if value < min_value or value > max_value:
            raise ValueError(f"value {value} exceeded the range [{min_value}, {max_value}]")
        clamped = value

    x = (clamped - min_value) / (max_value - min_value)
    m = (half_value - min_value) / (max_value - min_value)

    if math.isclose(m, 0.5, abs_tol=1e-9):
        return x

    # Curvature k such that log1p(k * m) / log1p(k) = 0.5.
    k = (1 - 2 * m) / (m ** 2)
    return math.log1p(k * x) / math.log1p(k)


def calculate_perpendicular_lines(checkpoints: List[dict], line_length: float) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Perpendicular line, centered on each checkpoint, to the smoothed path tangent.

    Args:
        checkpoints: Checkpoint dicts with a 'pos' entry.
        line_length: Line length [m].

    Returns:
        (start_point, end_point) arrays per checkpoint.
    """

    def smooth_tangent(check_points: List[dict], index: int) -> np.ndarray:
        """
        Unit tangent at a checkpoint, averaging the neighboring segments (x-axis for a single checkpoint).
        """

        if len(check_points) == 1:
            tangent = np.array([1.0, 0.0], dtype=np.float32)
        else:
            if index == 0:
                tangent = check_points[1]['pos'] - check_points[0]['pos']
            elif index == len(check_points) - 1:
                tangent = check_points[-1]['pos'] - check_points[-2]['pos']
            else:
                forward = check_points[index + 1]['pos'] - check_points[index]['pos']
                backward = check_points[index]['pos'] - check_points[index - 1]['pos']
                tangent = 0.5 * (forward + backward)

        norm = np.linalg.norm(tangent)
        # A zero-length tangent stays zero.
        return (tangent / norm if norm != 0.0 else tangent).astype(np.float32)

    lines: List[Tuple[np.ndarray, np.ndarray]] = []
    for i, cp in enumerate(checkpoints):
        pos = np.asarray(cp['pos'], dtype=np.float32)
        smth_tangent = smooth_tangent(checkpoints, i)
        perpendicular = np.array([-smth_tangent[1], smth_tangent[0]], dtype=np.float32)
        offset = perpendicular * (line_length / 2.0)
        lines.append((pos + offset, pos - offset))
    return lines


def reduce_path(path: np.ndarray, start_pos: np.ndarray, target_pos: Optional[np.ndarray] = None,
                walk_back_without_target: bool = True) -> np.ndarray:
    """
    Cut the trajectory to run from just after start_pos to exactly target_pos,
    walking it forwards or backwards, whichever reaches target_pos. Without
    target_pos, it runs to the last point, or (walk_back_without_target) backwards
    to the first point if start_pos is closest to the last one.

    Args:
        path: Full trajectory, (N, 2).
        start_pos: Ship's start position.
        target_pos: End position of the path, or None.
        walk_back_without_target: Without target_pos and with start_pos closest to
            the last point, walk backwards; False raises instead.

    Raises:
        ValueError: Empty result, a one-point trajectory, or start_pos and
            target_pos resolving to the same trajectory point.
    """

    if len(path) == 0:
        raise ValueError("Path is empty.")

    start_distances = np.linalg.norm(path - start_pos, axis=1)
    start_index = int(np.argmin(start_distances))

    if target_pos is None:
        if start_index < len(path) - 1:
            return path[start_index + 1:]

        if not walk_back_without_target:
            raise ValueError(
                f"_reduce_path produced an empty path. The start position "
                f"{np.asarray(start_pos).tolist()} is at or beyond the last point in the trajectory "
                f"(closest index {start_index} of {len(path) - 1}). "
                f"Check that start_pos lies near the beginning of the trajectory."
            )
        if len(path) < 2:
            raise ValueError(
                f"_reduce_path: the trajectory has only one point, so no path "
                f"can be built from start_pos {np.asarray(start_pos).tolist()}."
            )
        logger.info(
            "_reduce_path: start_pos %s is closest to the trajectory's last point "
            "(index %d); walking the trajectory backwards to its first point.",
            np.asarray(start_pos).tolist(), start_index,
        )
        return path[:start_index][::-1].copy()

    target_pos = np.asarray(target_pos)

    # Closest point to target_pos over the whole trajectory (either direction).
    target_distances = np.linalg.norm(path - target_pos, axis=1)
    target_index = int(np.argmin(target_distances))

    if target_index == start_index:
        raise ValueError(
            f"start_pos {np.asarray(start_pos).tolist()} and target_pos "
            f"{target_pos.tolist()} both resolve to the same point on the "
            f"trajectory (closest index {start_index}); no path exists "
            f"between them."
        )

    if target_index > start_index:
        truncated_path = path[start_index + 1: target_index + 1].copy()
    else:
        truncated_path = path[target_index:start_index][::-1].copy()

    if len(truncated_path) == 0:
        raise ValueError(
            f"_reduce_path produced an empty path between start_pos "
            f"{np.asarray(start_pos).tolist()} (index {start_index}) and target_pos "
            f"{target_pos.tolist()} (index {target_index})."
        )

    # End exactly at target_pos, not at the nearest trajectory point.
    truncated_path[-1] = target_pos.astype(truncated_path.dtype)

    return truncated_path


def los_guidance_heading(pos: np.ndarray, checkpoints: Sequence[dict], current_checkpoint_idx: int, l_pp: float,
                         lookahead_coeff: float) -> Tuple[float, bool]:
    """
    Desired LOS heading [rad] toward the path segment ending at checkpoint
    current_checkpoint_idx (same angle convention as the ship heading).

    LOS guidance law of C. Chen's PhD thesis "Numerical and Experimental Study on Ship
    Motion Control Systems in Shallow Water", section 4.3 (printed pp. 117-120).

    Args:
        pos: Ship position (2,).
        checkpoints: Checkpoint dicts with a 'pos' entry (at least 2).
        current_checkpoint_idx: Current waypoint Pk, in [0, len(checkpoints) - 1].
        l_pp: Ship length between perpendiculars [m].
        lookahead_coeff: Look-ahead coefficient c, Eq. (4.15).

    Returns:
        (heading, switch): switch is True when, at a bend, the ship is within 2*Rk
        of Pk, so Pk+1 becomes the current waypoint (thesis 4.3.3); never True for
        the last checkpoint.
    """

    n_checkpoints = len(checkpoints)
    can_switch = current_checkpoint_idx < n_checkpoints - 1

    p_k = checkpoints[current_checkpoint_idx]['pos'].copy()

    if current_checkpoint_idx + 1 > n_checkpoints - 1:
        # Virtual waypoint on the extension of the last segment.
        p_k_plus_1 = checkpoints[-1]['pos'].copy()
        direction = p_k_plus_1 - checkpoints[-2]['pos']
        p_k_plus_1 += direction
    else:
        p_k_plus_1 = checkpoints[current_checkpoint_idx + 1]['pos'].copy()

    x, y = pos[:]
    x_k, y_k = p_k[:]
    x_k_plus_1, y_k_plus_1 = p_k_plus_1[:]

    if current_checkpoint_idx > 0:
        p_k_min_1 = checkpoints[current_checkpoint_idx - 1]['pos'].copy()
    else:
        # Virtual checkpoint behind the first one.
        p_k_min_1 = p_k - (p_k_plus_1 - p_k)
    x_k_min_1, y_k_min_1 = p_k_min_1[:]

    seg_sq = (x_k - x_k_min_1) ** 2 + (y_k - y_k_min_1) ** 2
    if seg_sq < EPSILON:
        # Coincident checkpoints: head for p_k_plus_1.
        return math.atan2(y_k_plus_1 - y, x_k_plus_1 - x), False

    # Orthogonal projection A of the ship onto the line p_k_min_1, p_k, Eq. (4.12)-(4.13).
    proj_scalar = (
                      (x - x_k_min_1) * (x_k - x_k_min_1) +
                      (y - y_k_min_1) * (y_k - y_k_min_1)
                  ) / seg_sq

    x_a = x_k_min_1 + proj_scalar * (x_k - x_k_min_1)
    y_a = y_k_min_1 + proj_scalar * (y_k - y_k_min_1)

    # Look-ahead distance L_A, Eq. (4.14)-(4.15).
    c = lookahead_coeff
    delta_y = math.sqrt((x - x_a) ** 2 + (y - y_a) ** 2)
    l_a_sq = (delta_y + c * l_pp) ** 2 - delta_y ** 2
    l_a = math.sqrt(max(l_a_sq, 0.0))   # clamp against floating-point negatives

    # LOS position Ploss, Eq. (4.16)-(4.17).
    seg_len = math.sqrt(seg_sq)
    x_loss = x_a + ((x_k - x_k_min_1) / seg_len) * l_a
    y_loss = y_a + ((y_k - y_k_min_1) / seg_len) * l_a

    # Acceptance circle radius Rk of the current checkpoint.
    r_k = LOS_ACCEPTANCE_COEFF * l_pp

    heading_p_k_min_1_p_k = safe_heading_from_vector(p_k - p_k_min_1)
    heading_p_k_p_k_plus_1 = safe_heading_from_vector(p_k_plus_1 - p_k)
    heading_difference = normalize_angle(heading_p_k_min_1_p_k - heading_p_k_p_k_plus_1)
    collinear = abs(heading_difference) < LOS_COLLINEAR_TOLERANCE

    if collinear:
        dist_a_pk = math.sqrt((x_a - x_k) ** 2.0 + (y_a - y_k) ** 2.0)
        if dist_a_pk > r_k:  # |A Pk| > Rk, Eq. (4.19)
            return math.atan2(y_loss - y, x_loss - x), False
        # |A Pk| <= Rk: aim at Pk+1 instead of Ploss, Eq. (4.20)
        return math.atan2(y_k_plus_1 - y, x_k_plus_1 - x), False

    dist_p_pk = math.sqrt((x - x_k) ** 2 + (y - y_k) ** 2)
    if dist_p_pk > 2 * r_k:  # |P Pk| > 2*Rk
        # Along-track distance from A to Pk (negative once A has passed Pk).
        dist_a_pk_along = (1.0 - proj_scalar) * seg_len
        if l_a <= dist_a_pk_along:  # L_A does not exceed Pk, Eq. (4.19)
            return math.atan2(y_loss - y, x_loss - x), False

        # Shortened look-ahead L'A along the next segment, Eq. (4.21)-(4.24).
        next_seg_sq = (x_k_plus_1 - x_k) ** 2 + (y_k_plus_1 - y_k) ** 2
        if next_seg_sq < EPSILON:
            return math.atan2(y_k_plus_1 - y, x_k_plus_1 - x), False

        next_seg_len = math.sqrt(next_seg_sq)
        l_accent_a = l_a - dist_a_pk_along
        x_accent_loss = x_k + ((x_k_plus_1 - x_k) / next_seg_len) * l_accent_a
        y_accent_loss = y_k + ((y_k_plus_1 - y_k) / next_seg_len) * l_accent_a
        return math.atan2(y_accent_loss - y, x_accent_loss - x), False

    # |P Pk| < 2*Rk, thesis 4.3.3: the next waypoint becomes the current waypoint
    # (Pk-1 := Pk, Pk := Pk+1).
    x_k_min_1, y_k_min_1 = x_k, y_k
    x_k, y_k = x_k_plus_1, y_k_plus_1

    seg_sq2 = (x_k - x_k_min_1) ** 2 + (y_k - y_k_min_1) ** 2
    if seg_sq2 < EPSILON:
        return math.atan2(y_k - y, x_k - x), can_switch

    proj_scalar2 = (
                       (x - x_k_min_1) * (x_k - x_k_min_1) +
                       (y - y_k_min_1) * (y_k - y_k_min_1)
                   ) / seg_sq2

    x_a = x_k_min_1 + proj_scalar2 * (x_k - x_k_min_1)
    y_a = y_k_min_1 + proj_scalar2 * (y_k - y_k_min_1)

    delta_y = math.sqrt((x - x_a) ** 2 + (y - y_a) ** 2)   # Cross-track error
    l_a_sq = (delta_y + c * l_pp) ** 2 - delta_y ** 2
    l_a = math.sqrt(max(l_a_sq, 0.0))

    seg_len2 = math.sqrt(seg_sq2)
    x_loss = x_a + ((x_k - x_k_min_1) / seg_len2) * l_a
    y_loss = y_a + ((y_k - y_k_min_1) / seg_len2) * l_a
    return math.atan2(y_loss - y, x_loss - x), can_switch
