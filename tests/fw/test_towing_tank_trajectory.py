"""
Checks on the towing-tank route (trajectory_checkpoints_towing_tank.csv), its default
start and target, and the tank-scale observation constants.
"""

import numpy as np
import pytest

from pathlib import Path

from fw.common.default_positions import TOWING_TANK_SHIP_POS, TOWING_TANK_TARGET_POS
from fw.dynamics.dynamics_model import Model
from fw.environments import py_sim_env
from fw.environments import py_sim_towing_tank as tank
from fw.environments.py_sim_towing_tank import PySimTowingTankEnv
from fw.ships.ship_factory import ShipModel

_FILES = dict(overall_contour="env_towing_tank.csv", depth_contour="env_towing_tank_depth.csv",
              trajectory="trajectory_checkpoints_towing_tank.csv")

# Observation index of the signed cross-track error (see _get_obs / observation_space).
_CROSS_TRACK_OBS_IDX = 5


def _env():
    """
    Towing-tank env with the default start, target and route (B01 surrogate, 379 % UKC).
    """

    return PySimTowingTankEnv(dynamics_model=Model.UGENT_B01_SURROGATE, ship_model=ShipModel.B01,
                              ugent_b01_surrogate_config={"ukc_percent": 379},
                              start_pos=np.array(TOWING_TANK_SHIP_POS),
                              target_pos=np.array(TOWING_TANK_TARGET_POS), **_FILES)


def _route_rows():
    """
    Rows (x, y) of the towing-tank route CSV.
    """

    return np.loadtxt(Path(tank.__file__).parent / _FILES["trajectory"], delimiter=",", skiprows=1)


def test_default_start_and_target_are_the_route_csv_ends():
    """
    The default start and target are the CSV's first and last rows. The env always
    makes start_pos the first checkpoint and target_pos the last, replacing the nearest
    route point, so a target that is not the last row silently bends the route's end.
    """

    rows = _route_rows()
    np.testing.assert_allclose(rows[0], TOWING_TANK_SHIP_POS, atol=1e-9)
    np.testing.assert_allclose(rows[-1], TOWING_TANK_TARGET_POS, atol=1e-9)


def test_checkpoints_are_the_route_as_written():
    """
    The checkpoints are exactly the CSV rows: nothing cut, moved or added.
    """

    env = _env()
    route = np.array([cp["pos"] for cp in env.checkpoints], dtype=float)
    np.testing.assert_allclose(route, _route_rows(), atol=1e-4)


def test_checkpoint_spacing_suits_the_los_guidance_and_is_not_split():
    """
    Checkpoints are further apart than the LOS switch distance (2 x 0.5 x 0.95 L) and
    no further than CHECKPOINTS_DISTANCE, so the route is not split.
    """

    env = _env()
    spacing = np.linalg.norm(np.diff(_route_rows(), axis=0), axis=1)
    assert spacing.min() > 2 * 0.5 * 0.95 * env.ship.specifications.length
    assert spacing.max() <= tank.CHECKPOINTS_DISTANCE


def test_observation_constants_are_the_western_scheldt_ones_scaled_to_the_tank():
    """
    Same dimensionless scaling as PySimEnv: its constants divided by the length ratio.
    """

    ratio = 110.0 / 4.32
    assert tank.CHECKPOINTS_DISTANCE == pytest.approx(py_sim_env.CHECKPOINTS_DISTANCE / ratio, rel=0.1)
    assert tank.MAX_CHECKPOINTS_DISTANCE == pytest.approx(py_sim_env.MAX_CHECKPOINTS_DISTANCE / ratio, rel=0.1)
    assert tank.CROSS_TRACK_HALF_VALUE == pytest.approx(50.0 / ratio, rel=0.1)


@pytest.mark.parametrize("side, expected", [(1.0, 0.5), (-1.0, -0.5)])
def test_cross_track_observation_reads_half_at_the_half_value(side, expected):
    """
    _get_obs uses CROSS_TRACK_HALF_VALUE: a ship that far to port (+y) of the first
    leg, (30, 5) -> (40, 5), reads +0.5; that far to starboard, -0.5.
    """

    env = _env()
    env.reset(seed=0)
    assert env.checkpoint_index == 1
    env.ship_pos = np.array([35.0, 5.0 + side * tank.CROSS_TRACK_HALF_VALUE], dtype=np.float32)
    obs = env._get_obs()
    assert float(obs[_CROSS_TRACK_OBS_IDX]) == pytest.approx(expected, abs=1e-4)
