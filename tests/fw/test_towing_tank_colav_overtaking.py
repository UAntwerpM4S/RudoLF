"""
Overtaking scenario of the towing-tank COLAV env: the target ship (TS) is slower
than the own ship (OS), so the env can be built and an overtaking TS spawns.
"""

import numpy as np
import pytest

from fw.common.default_positions import TOWING_TANK_ROUTES
from fw.dynamics.dynamics_model import Model
from fw.environments.py_sim_towing_tank_multiagent import PySimTowingTankMultiAgentEnv
from fw.ships.ship_factory import ShipModel


def _overtaking_env(route="training"):
    """Towing-tank COLAV env (B01 surrogate) on a towing-tank route, only the overtaking scenario."""
    trajectory, start, target = TOWING_TANK_ROUTES[route]
    return PySimTowingTankMultiAgentEnv(dynamics_model=Model.UGENT_B01_SURROGATE, ship_model=ShipModel.B01,
                                        trajectory=trajectory, ship_pos=np.array(start), target_pos=np.array(target),
                                        ugent_b01_surrogate_config={"ukc_percent": 379},
                                        overall_contour="env_towing_tank.csv",
                                        depth_contour="env_towing_tank_depth.csv",
                                        scenario_types=["overtaking"], scenario_probs=[1.0])


def test_overtaking_ts_speed_range_is_below_the_own_ship_speed():
    """0 < min < max < OS nominal speed, in training and in evaluation."""
    env = _overtaking_env()
    assert 0.0 < env.overtaking_ts_v_min < env.overtaking_ts_v_max < env.os_nominal_speed
    env.set_evaluation_parameters()
    assert 0.0 < env.overtaking_ts_v_min < env.overtaking_ts_v_max < env.os_nominal_speed


@pytest.mark.parametrize("route", ["training", "bell"])
def test_overtaking_episodes_spawn_a_slower_target_ship(route):
    """Resets and steps run; every spawned overtaking TS is within the speed range."""
    env = _overtaking_env(route)
    spawned = 0
    for seed in range(10):
        env.reset(seed=seed)
        for _ in range(20):
            _, _, terminated, truncated, _ = env.step(np.array([0.0, 1.0], dtype=np.float32))
            if terminated or truncated:
                break
        for entity in env.collision_entities:
            speed = float(entity.speed)
            assert env.overtaking_ts_v_min - 1e-6 <= speed <= env.overtaking_ts_v_max + 1e-6
            spawned += 1
    assert spawned > 0
