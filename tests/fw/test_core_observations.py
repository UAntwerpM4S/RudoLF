"""
fw.environments.core.observations: each env class names its observation layout in
OBSERVATION, and ShipNavEnv delegates its observation space and observation to it.
"""

import copy
import pytest
import numpy as np

from fw.environments.core.observations import (CheckpointObs, CircleObs, LegacyColavObs, circle_crossings,
                                               validated_circle_radii)


def test_env_classes_name_their_observation():
    """
    The path-following bases set OBSERVATION and share ShipNavEnv's two methods; COLAV inherits it.
    """

    from fw.environments.nav_env import ShipNavEnv
    from fw.environments.py_sim_env import PySimEnv
    from fw.environments.py_sim_colav_env import PySimColavLegacyPolarEnv, PySimColavPolarEnv
    from fw.environments.py_sim_colav_planner import PySimColavPlannerEnv
    from fw.environments.py_sim_towing_tank import PySimTowingTankEnv
    from fw.environments.py_sim_towing_tank_multiagent import PySimTowingTankMultiAgentEnv

    assert type(PySimEnv.OBSERVATION) is type(PySimColavPolarEnv.OBSERVATION) is CheckpointObs
    assert type(PySimColavLegacyPolarEnv.OBSERVATION) is type(PySimColavPlannerEnv.OBSERVATION) is LegacyColavObs
    assert type(PySimTowingTankEnv.OBSERVATION) is type(PySimTowingTankMultiAgentEnv.OBSERVATION) is CircleObs
    for cls in (PySimEnv, PySimTowingTankEnv):
        assert cls._get_obs is ShipNavEnv._get_obs
        assert cls._initialize_observation_space is ShipNavEnv._initialize_observation_space


@pytest.mark.parametrize("wind, current, size", [(False, False, 12), (True, False, 14), (True, True, 16)])
def test_legacy_colav_layout_keeps_its_size_and_raw_rudder(wind, current, size):
    """
    The COLAV layout has 12 features plus 2 zero slots each for wind and current, and
    the raw rudder angle [rad] at index 10.
    """

    from fw.environments.py_sim_colav_planner import PySimColavPlannerEnv

    env = PySimColavPlannerEnv(wind=wind, current=current)
    env.reset(seed=0)
    env.performed_action = np.array([0.25, 0.0])
    obs = env._get_obs()
    assert obs.shape == env.observation_space.shape == (size,) and obs.dtype == np.float32
    assert obs[10] == pytest.approx(0.25)
    assert not obs[12:].any()


def test_strategies_hold_no_state():
    """
    One strategy instance serves an env and its deep copy, each observing itself.
    """

    from fw.environments.py_sim_env import PySimEnv

    env = PySimEnv()
    obs, _ = env.reset(seed=0)
    clone = copy.deepcopy(env)
    assert vars(PySimEnv.OBSERVATION) == {} and clone.OBSERVATION is env.OBSERVATION
    clone.ship_pos = clone.ship_pos + np.array([0.0, 40.0], dtype=np.float32)
    assert not np.array_equal(clone._get_obs(), obs)
    np.testing.assert_array_equal(env._get_obs(), obs)


def test_circle_radii_and_crossings():
    """
    Radii must be positive and strictly increasing; crossings come in forward order.
    """

    assert validated_circle_radii(None) == (3.0, 5.0, 10.0)
    for bad in ((), (0.0, 1.0), (2.0, 2.0)):
        with pytest.raises(ValueError):
            validated_circle_radii(bad)
    crossings = circle_crossings(np.array([[-10.0, 0.0], [10.0, 0.0]]), np.array([0.0, 20.0]), np.zeros(2), 4.0)
    assert [s for _, s in crossings] == pytest.approx([6.0, 14.0])
