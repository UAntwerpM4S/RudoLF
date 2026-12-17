"""
Checks on the towing-tank routes (fw.common.default_positions.TOWING_TANK_ROUTES:
bell curve (default), straight, step, and Marco's simulation-only training route),
their start, target and shape, the emulated towing-tank handover at the episode
start, and the tank-scale observation constants.
"""

import math

import numpy as np
import pytest

from pathlib import Path

from fw.common.default_positions import (TOWING_TANK_DEFAULT_ROUTE, TOWING_TANK_ROUTES, TOWING_TANK_SHIP_POS,
                                         TOWING_TANK_TANK_ROUTES, TOWING_TANK_TARGET_POS)
from fw.configuration.config_profile import ProfileRegistry
from fw.configuration.profile_applier import apply_profile
from fw.dynamics.dynamics_model import Model
from fw.environments import py_sim_env
from fw.environments import py_sim_towing_tank as tank
from fw.environments.py_sim_towing_tank import PySimTowingTankEnv
from fw.ships.ship_factory import ShipModel

_CONTOURS = dict(overall_contour="env_towing_tank.csv", depth_contour="env_towing_tank_depth.csv")

# Observation index of the signed cross-track error (see _get_obs / observation_space:
# surge, sway, yaw rate, cross-track error, ...).
_CROSS_TRACK_OBS_IDX = 3

# Towing-tank handover (B01_unified.config, run_y_start -5): run start (35, -5) in the
# tank frame (y to starboard) = (35, +5) in the framework frame, heading 0, 0.8 m/s.
_TANK_HANDOVER_POS = (35.0, 5.0)
_TANK_HANDOVER_SPEED = 0.8


def _env(route: str = TOWING_TANK_DEFAULT_ROUTE) -> PySimTowingTankEnv:
    """
    Towing-tank env on one of TOWING_TANK_ROUTES (B01 surrogate, 379 % UKC).
    """

    trajectory, start, target = TOWING_TANK_ROUTES[route]
    return PySimTowingTankEnv(dynamics_model=Model.UGENT_B01_SURROGATE, ship_model=ShipModel.B01,
                              ugent_b01_surrogate_config={"ukc_percent": 379},
                              start_pos=np.array(start), target_pos=np.array(target),
                              trajectory=trajectory, **_CONTOURS)


def _route_rows(route: str) -> np.ndarray:
    """
    Rows (x, y) of a route's CSV.
    """

    return np.loadtxt(Path(tank.__file__).parent / TOWING_TANK_ROUTES[route][0], delimiter=",", skiprows=1)


def test_default_route_is_the_bell_curve():
    """
    The bell curve is the default route, and the default start and target are its ends.
    """

    assert TOWING_TANK_DEFAULT_ROUTE == "bell"
    assert TOWING_TANK_ROUTES["bell"][0] == "trajectory_checkpoints_towing_tank.csv"
    assert (TOWING_TANK_SHIP_POS, TOWING_TANK_TARGET_POS) == TOWING_TANK_ROUTES["bell"][1:]


@pytest.mark.parametrize("route", sorted(TOWING_TANK_ROUTES))
def test_route_start_and_target_are_the_csv_ends(route):
    """
    Each route's start and target are its CSV's first and last rows. The env always
    makes start_pos the first checkpoint and target_pos the last, replacing the nearest
    route point, so a target that is not the last row silently bends the route's end.
    """

    rows = _route_rows(route)
    _, start, target = TOWING_TANK_ROUTES[route]
    np.testing.assert_allclose(rows[0], start, atol=1e-9)
    np.testing.assert_allclose(rows[-1], target, atol=1e-9)


@pytest.mark.parametrize("route", sorted(TOWING_TANK_ROUTES))
def test_checkpoints_are_the_route_as_written(route):
    """
    The checkpoints are exactly the CSV rows (nothing cut, moved or added): no segment
    is longer than CHECKPOINTS_DISTANCE, so none is split.
    """

    env = _env(route)
    checkpoints = np.array([cp["pos"] for cp in env.checkpoints], dtype=float)
    np.testing.assert_allclose(checkpoints, _route_rows(route), atol=1e-4)


@pytest.mark.parametrize("route", TOWING_TANK_TANK_ROUTES)
def test_route_lies_in_open_water_and_inside_the_tank_control_limits(route):
    """
    Every checkpoint lies in open water (clear of the lock) and inside
    ROS_CONTROL_LIMITS, so in FastTime the route can be sailed to its end.
    """

    env = _env(route)
    for cp in env.checkpoints:
        assert env.ship_in_open_water(cp["pos"])
        assert env._inside_ros_control_limits(cp["pos"])


@pytest.mark.parametrize("route", TOWING_TANK_TANK_ROUTES)
def test_episode_start_emulates_the_tank_handover(route):
    """
    With the B01 training profile the episode starts like the tank's handover (run
    TEST0): at the route's start, (35, +5) here (run_y_start -5 in the tank frame,
    y to starboard), heading along the first leg (0 rad) and at 0.8 m/s.
    """

    env = _env(route)
    apply_profile(ProfileRegistry.get("ugent_b01_surrogate_profile"), env=env)
    env.reset(seed=0)
    state = env.phys_sim.state
    expected = _TANK_HANDOVER_POS
    assert tuple(TOWING_TANK_ROUTES[route][1]) == pytest.approx(expected)
    assert (state.x, state.y) == pytest.approx(expected)
    assert state.heading == pytest.approx(0.0, abs=1e-9)
    assert state.u == pytest.approx(_TANK_HANDOVER_SPEED)
    assert (state.v, state.r) == pytest.approx((0.0, 0.0))


def test_route_shapes_and_lane():
    """
    The tank routes start in the tank's run lane, (35, +5) here, and keep to it: the
    bell dips to y -5 at x 60 (towards the lock side, negative y), the step ends at
    y 3 and the straight route stays at y 5.
    """

    bell, straight, step = (_route_rows(r) for r in ("bell", "straight", "step"))
    for rows in (bell, straight, step):
        assert tuple(rows[0]) == pytest.approx((35.0, 5.0))
    dip = bell[np.argmin(bell[:, 1])]
    assert tuple(dip) == pytest.approx((60.0, -5.0))
    assert bell[:, 1].max() == pytest.approx(5.0)
    assert np.all(straight[:, 1] == pytest.approx(5.0))
    assert step[-1, 1] == pytest.approx(3.0)
    assert step[:, 1].min() == pytest.approx(3.0) and step[:, 1].max() == pytest.approx(5.0)


def test_training_route_is_marcos_and_simulation_only():
    """
    "training" is Marco's training route (x 0..140, S-bends between y -5 and +5,
    ending at (140, -3)); it lies in open water (it ends about 2.5 m from the lock)
    but runs past the tank's control limits, so it is not a tank route.
    """

    rows = _route_rows("training")
    assert tuple(rows[0]) == (0.0, -5.0) and tuple(rows[-1]) == (140.0, -3.0)
    assert rows[:, 1].min() == pytest.approx(-5.0) and rows[:, 1].max() == pytest.approx(5.0)
    assert "training" not in TOWING_TANK_TANK_ROUTES
    assert set(TOWING_TANK_TANK_ROUTES) == set(TOWING_TANK_ROUTES) - {"training"}
    env = _env("training")
    assert all(env.ship_in_open_water(cp["pos"]) for cp in env.checkpoints)
    assert not all(env._inside_ros_control_limits(cp["pos"]) for cp in env.checkpoints)


def test_observation_constants_are_the_western_scheldt_ones_scaled_to_the_tank():
    """
    Same dimensionless scaling as PySimEnv (its constants divided by the length ratio),
    except MAX_CHECKPOINTS_DISTANCE: 20 m (Marco, 15 Dec 2026) instead of the scaled 80 m.
    """

    ratio = 110.0 / 4.32
    assert tank.CHECKPOINTS_DISTANCE == pytest.approx(py_sim_env.CHECKPOINTS_DISTANCE / ratio, rel=0.1)
    assert tank.MAX_CHECKPOINTS_DISTANCE == pytest.approx(20.0)
    assert tank.CROSS_TRACK_HALF_VALUE < tank.MAX_CHECKPOINTS_DISTANCE
    assert tank.CROSS_TRACK_HALF_VALUE == pytest.approx(50.0 / ratio, rel=0.1)


@pytest.mark.parametrize("side, expected", [(1.0, 0.5), (-1.0, -0.5)])
def test_cross_track_observation_reads_half_at_the_half_value(side, expected):
    """
    _get_obs uses CROSS_TRACK_HALF_VALUE: a ship that far to port (+y) of the first
    leg, (35, 5) -> (40, 5), reads +0.5; that far to starboard, -0.5.
    """

    env = _env()
    env.reset(seed=0)
    assert env.checkpoint_index == 1
    env.ship_pos = np.array([37.5, 5.0 + side * tank.CROSS_TRACK_HALF_VALUE], dtype=np.float32)
    obs = env._get_obs()
    assert float(obs[_CROSS_TRACK_OBS_IDX]) == pytest.approx(expected, abs=1e-4)
    assert not math.isnan(float(obs.sum()))
