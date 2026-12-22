"""
fw.environments.core.geometry: the geometry and LOS guidance functions shared by the
ship navigation environments, and the environments using them.
"""

import math
import pytest
import numpy as np

from fw.environments.core import geometry


def _checkpoints(*points):
    """
    Checkpoint dicts (float32 positions, as the environments build them).
    """

    return [{"pos": np.array(p, dtype=np.float32)} for p in points]


def test_angles_wrap_and_heading_error_has_a_dead_zone():
    """
    normalize_angle wraps to [-pi, pi); heading_error is 0 inside the dead zone.
    """

    assert geometry.normalize_angle(3 * math.pi / 2) == pytest.approx(-math.pi / 2)
    assert geometry.normalize_angle(math.pi) == pytest.approx(-math.pi)
    assert geometry.safe_heading_from_vector(np.zeros(2)) == 0.0
    assert geometry.safe_heading_from_vector(np.array([0.0, 2.0])) == pytest.approx(math.pi / 2)
    assert geometry.heading_error(math.radians(4.0), 0.0) == 0.0
    assert geometry.heading_error(math.radians(6.0), 0.0) == pytest.approx(math.radians(6.0))
    assert geometry.heading_error(math.radians(1.0), 0.0, dead_zone_deg=0.0) == pytest.approx(math.radians(1.0))


def test_distances_and_line_crossing():
    """
    Distance to a line and to a segment, and crossing of a line by a step.
    """

    a, b = np.array([0.0, 0.0]), np.array([10.0, 0.0])
    assert geometry.distance_from_point_to_line(np.array([20.0, 3.0]), a, b) == pytest.approx(3.0)
    assert geometry.distance_from_point_to_line(np.array([3.0, 4.0]), a, a) == pytest.approx(5.0)
    assert geometry.segment_point_distance(a, b, np.array([13.0, 4.0])) == pytest.approx(5.0)
    assert geometry.segment_point_distance(a, b, np.array([5.0, -2.0])) == pytest.approx(2.0)
    assert geometry.segments_intersect(np.array([5.0, -1.0]), np.array([5.0, 1.0]), a, b)
    assert geometry.segments_intersect(np.array([5.0, 0.0]), np.array([5.0, 1.0]), a, b)     # touching
    assert not geometry.segments_intersect(np.array([5.0, 1.0]), np.array([6.0, 2.0]), a, b)


def test_logarithmic_scaling_clamps_or_raises():
    """
    f(min) = 0, f(half_value) = 0.5, f(max) = 1; out of range clamps, or raises with clamp=False.
    """

    assert geometry.logarithmic_scaling(0.0, (0, 100), 10) == pytest.approx(0.0)
    assert geometry.logarithmic_scaling(10.0, (0, 100), 10) == pytest.approx(0.5)
    assert geometry.logarithmic_scaling(100.0, (0, 100), 10) == pytest.approx(1.0)
    assert geometry.logarithmic_scaling(250.0, (0, 100), 10) == pytest.approx(1.0)
    assert geometry.logarithmic_scaling(30.0, (0, 100), 50) == pytest.approx(0.3)       # linear at m = 0.5
    with pytest.raises(ValueError, match="exceeded the range"):
        geometry.logarithmic_scaling(250.0, (0, 100), 10, clamp=False)


def test_reduce_path_walks_forwards_or_backwards():
    """
    The path runs from just after start_pos to exactly target_pos, in either
    direction; without a target it walks backwards from the last point, or raises.
    """

    path = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype=np.float32)
    np.testing.assert_array_equal(geometry.reduce_path(path, np.array([0.0, 0.1])), path[1:])
    np.testing.assert_allclose(geometry.reduce_path(path, np.array([0.0, 0.0]), np.array([2.1, 0.0])),
                               [[1.0, 0.0], [2.1, 0.0]])
    np.testing.assert_allclose(geometry.reduce_path(path, np.array([3.0, 0.0]), np.array([1.0, 0.0])),
                               [[2.0, 0.0], [1.0, 0.0]])
    np.testing.assert_array_equal(geometry.reduce_path(path, np.array([3.0, 0.0])), path[2::-1])
    with pytest.raises(ValueError, match="empty path"):
        geometry.reduce_path(path, np.array([3.0, 0.0]), walk_back_without_target=False)
    with pytest.raises(ValueError, match="same point"):
        geometry.reduce_path(path, np.array([1.0, 0.0]), np.array([1.1, 0.0]))


def test_perpendicular_lines_are_centred_and_perpendicular():
    """
    Each line is centred on its checkpoint, perpendicular to the averaged tangent.
    """

    cps = _checkpoints((0.0, 0.0), (10.0, 0.0), (10.0, 10.0))
    lines = geometry.calculate_perpendicular_lines(cps, 4.0)
    start, end = lines[0]
    np.testing.assert_allclose(start, [0.0, 2.0])
    np.testing.assert_allclose(end, [0.0, -2.0])
    start, end = lines[1]   # tangent at the bend: 45 deg
    np.testing.assert_allclose((start + end) / 2, [10.0, 0.0], atol=1e-6)
    assert float(np.dot(end - start, np.array([1.0, 1.0]))) == pytest.approx(0.0, abs=1e-5)
    assert float(np.linalg.norm(end - start)) == pytest.approx(4.0)


def test_los_follows_a_straight_path_and_steers_back_to_it():
    """
    On a straight path the LOS heading runs along it, and points back to it from aside.
    """

    cps = _checkpoints((0.0, 0.0), (100.0, 0.0), (200.0, 0.0))
    heading, switch = geometry.los_guidance_heading(np.array([50.0, 0.0], dtype=np.float32), cps, 1, 10.0, 0.5)
    assert heading == pytest.approx(0.0, abs=1e-9) and not switch
    heading, _ = geometry.los_guidance_heading(np.array([50.0, 5.0], dtype=np.float32), cps, 1, 10.0, 0.5)
    assert -math.pi / 2 < heading < 0.0     # to starboard of the course, back towards y = 0
    # Look-ahead L_A = sqrt((d + c L)^2 - d^2) = sqrt(100 - 25): tan(heading) = -5 / L_A.
    assert heading == pytest.approx(math.atan2(-5.0, math.sqrt(75.0)))


def test_los_switches_to_the_next_waypoint_within_two_acceptance_radii_of_a_bend():
    """
    Thesis 4.3.3: within 2*Rk (Rk = 0.5 Lpp) of a bend's Pk, the switch is reported
    and the heading follows the next segment; never at the last checkpoint.
    """

    cps = _checkpoints((0.0, 0.0), (100.0, 0.0), (100.0, 100.0))
    far, switch_far = geometry.los_guidance_heading(np.array([80.0, 0.0], dtype=np.float32), cps, 1, 10.0, 0.5)
    near, switch_near = geometry.los_guidance_heading(np.array([95.0, 0.0], dtype=np.float32), cps, 1, 10.0, 0.5)
    assert not switch_far and far == pytest.approx(0.0, abs=1e-9)
    assert switch_near and math.pi / 4 < near < math.pi       # heading up the next segment
    _, switch_last = geometry.los_guidance_heading(np.array([100.0, 95.0], dtype=np.float32), cps, 2, 10.0, 0.5)
    assert not switch_last


def test_tank_and_western_scheldt_envs_use_the_same_los_law():
    """
    PySimTowingTankEnv and PySimEnv give the same LOS heading and waypoint switch for
    the same ship, checkpoints and look-ahead (unified guidance).
    """

    from types import SimpleNamespace
    from fw.environments.py_sim_env import PySimEnv
    from fw.environments.py_sim_towing_tank import PySimTowingTankEnv

    cps = _checkpoints((0.0, 0.0), (10.0, 0.0), (10.0, 10.0))
    results = []
    for cls in (PySimEnv, PySimTowingTankEnv):
        env = SimpleNamespace(checkpoints=cps, checkpoint_index=1, _los_guidance_idx=1, los_lookahead_coeff=0.5,
                              ship_pos=np.array([8.5, 0.2], dtype=np.float32),
                              ship=SimpleNamespace(specifications=SimpleNamespace(length=4.32)))
        heading = cls.los_guidance_heading(env, update_guidance_index=True)
        results.append((heading, env._los_guidance_idx))
    assert results[0] == results[1]
    assert results[0][1] == 2       # switched at the bend
