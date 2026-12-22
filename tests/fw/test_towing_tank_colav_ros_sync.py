"""
PySimTowingTankMultiAgentEnv (towing-tank COLAV) with Model.ROS_SYNC: the bridge
reaches the path-following env, reset() waits for the tank, and step() hands control
back as PySimTowingTankEnv.step() does. Uses the fake RosSync server of test_ros_sync.
"""

import pytest
import numpy as np

from fw.dynamics.dynamics_model import Model
from fw.ships.ship_factory import ShipModel
from fw.simulators.ros_sync_bridge import RosSyncBridge
from fw.common.default_positions import TOWING_TANK_SHIP_POS, TOWING_TANK_TARGET_POS
# noinspection PyUnresolvedReferences
from tests.fw.test_ros_sync import fake_net, _FakeSyncApp, _FakeTankServer, _ROS_CONFIG, _TANK_FILES

_INFO_KEYS = {"rewards", "terminations", "truncations", "collision_info", "colreg_violations",
              "colreg_correct", "min_distance", "classification"}


def _ros_colav_env(bridge, **kwargs):
    """
    PySimTowingTankMultiAgentEnv with Model.ROS_SYNC on the given bridge, no target ships.
    """

    from fw.environments.py_sim_towing_tank_multiagent import PySimTowingTankMultiAgentEnv

    params = dict(time_step=1.0, max_steps=3, ship_pos=np.array(TOWING_TANK_SHIP_POS),
                  target_pos=np.array(TOWING_TANK_TARGET_POS), dynamics_model=Model.ROS_SYNC,
                  ship_model=ShipModel.B01, fh_bridge=bridge, ros_sync_config=dict(_ROS_CONFIG),
                  enable_obstacles=False, random_segment_start=False, **_TANK_FILES)
    params.update(kwargs)
    env = PySimTowingTankMultiAgentEnv(**params)
    # The env's default render_mode is "human"; drawing costs wall time, which the fake tank counts.
    env.render_mode = None
    return env


def test_colav_env_refuses_ros_sync_without_a_bridge():
    """
    The missing bridge is reported by PySimTowingTankEnv, not swallowed as an ignored kwarg.
    """

    with pytest.raises(RuntimeError, match="RosSyncBridge"):
        _ros_colav_env(None)


def test_colav_reset_waits_for_the_tank_and_starts_at_its_pose(fake_net):
    """
    reset() claims a control period and starts at the tank's pose.
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((31.0, 0.5, 10.0, 0.3),))
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_colav_env(bridge)
    env.reset(seed=0)
    assert bridge.has_control
    assert (env.phys_sim.state.x, env.phys_sim.state.y) == pytest.approx((31.0, 0.5), abs=0.1)
    bridge.dispose()


def test_colav_episode_end_hands_control_back(fake_net):
    """
    Truncation at max_steps hands control back (stop request) before step() returns.
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((31.0, 0.5, 0.0, 0.3),))
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_colav_env(bridge)
    env.reset(seed=0)
    for _ in range(3):
        _, _, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert truncated and not terminated
    assert set(info) == _INFO_KEYS
    assert not bridge.has_control and fake_net.instances[0].server.stop_requests >= 1
    bridge.dispose()


def test_colav_episode_is_truncated_when_the_tank_takes_control_back(fake_net):
    """
    The tank ends the period during an episode: truncated, and nothing more is requested.
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(period_s=1.5)
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_colav_env(bridge, max_steps=10)
    env.reset(seed=0)
    results = [env.step(np.array([0.0, 0.0], dtype=np.float32)) for _ in range(2)]
    _, _, terminated, truncated, _ = results[-1]
    assert truncated and not terminated
    assert bridge.control_ended
    assert fake_net.instances[0].server.stop_requests == 0
    bridge.dispose()


def test_colav_episode_ends_one_step_before_the_ship_would_leave_the_limits(fake_net):
    """
    The control limits are checked one step ahead; control is handed back while the
    ship is still inside them, without the settle.
    """

    from fw.environments import py_sim_towing_tank as tank

    y_max = tank.ROS_CONTROL_LIMITS[3]
    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((40.0, y_max - 3.0, 90.0, 0.5),))
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_colav_env(bridge, max_steps=50)
    env.reset(seed=0)

    steps = 0
    terminated = truncated = False
    while not (terminated or truncated) and steps < 10:
        _, _, terminated, truncated, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
        steps += 1
    assert terminated and not truncated
    assert env.ship_pos[1] < y_max
    assert not bridge.has_control
    server = fake_net.instances[0].server
    assert server.t < steps * env.time_step + tank.ROS_HANDBACK_MIN_HOLD_S + 0.3
    bridge.dispose()


def test_colav_ship_handed_over_outside_the_limits_gets_no_policy_action(fake_net):
    """
    Handed over outside the limits: no policy action, terminated with reward 0, the
    full COLAV info dict, and control handed back at once.
    """

    from fw.environments import py_sim_towing_tank as tank

    y_max = tank.ROS_CONTROL_LIMITS[3]
    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((40.0, y_max + 0.5, 0.0, 0.5),))
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_colav_env(bridge, max_steps=50)
    env.reset(seed=0)
    app = fake_net.instances[0]

    _, reward, terminated, truncated, info = env.step(np.array([1.0, 1.0], dtype=np.float32))
    assert terminated and not truncated and reward == 0.0
    assert set(info) == _INFO_KEYS
    assert env.step_count == 0
    assert app.own_ship.control_action["Rudders"]["RUDDER_1"] == pytest.approx(0.0)
    assert app.own_ship.control_action["Propellers"]["PROPELLER_1"] == pytest.approx(0.0)
    assert not bridge.has_control
    assert app.server.t < tank.ROS_HANDBACK_MIN_HOLD_S + 0.3
    bridge.dispose()


# ---- FhRosSyncColavEnv (env_factory) --------------------------------------------

def _colav_framework_config():
    """
    config.py settings with the B01 ship and the test rudder sign / tank rpm.
    """

    from fw.configuration.config import get_config_parameters

    config = dict(get_config_parameters(), ship_model=ShipModel.B01, dynamics_model=Model.UGENT_B01_SURROGATE)
    config["ros_sync_config"] = dict(config["ros_sync_config"], **_ROS_CONFIG)
    return config


def test_fh_ros_sync_colav_environment_builds_without_connecting():
    """
    FhRosSyncColavEnv builds the tank COLAV env on a RosSyncModel without connecting:
    no drawing, no random start segment, the scenario one-hot on; a missing
    rudder_sign is refused.
    """

    from fw.dynamics.ros_sync_model import RosSyncModel
    from fw.environments.py_sim_towing_tank_multiagent import PySimTowingTankMultiAgentEnv
    from fw.configuration.env_factory import (FhRosSyncColavEnvironment, build_fhrossync_colav_config,
                                              resolve_environment_name, ros_sync_colav_env_name)

    assert resolve_environment_name("rossynccolav") == ros_sync_colav_env_name
    assert resolve_environment_name("FHROSSYNCCOLAVENV") == ros_sync_colav_env_name
    config = _colav_framework_config()
    env = FhRosSyncColavEnvironment(ros_sync_colav_env_name, build_fhrossync_colav_config(config)).env
    assert isinstance(env, PySimTowingTankMultiAgentEnv)
    assert env.training_name == ros_sync_colav_env_name
    assert env.dynamics_model == Model.ROS_SYNC and isinstance(env.dynamics, RosSyncModel)
    assert (env.dynamics.tank_max_rpm, env.dynamics.rudder_sign) == (1650.0, -1.0)
    assert isinstance(env.fh_sim, RosSyncBridge) and not env.fh_sim.math_model_initialized
    assert env.render_mode is None and env.random_segment_start is False and env.include_scenario_one_hot

    del config["ros_sync_config"]["rudder_sign"]
    with pytest.raises(ValueError, match="rudder_sign"):
        FhRosSyncColavEnvironment(ros_sync_colav_env_name, build_fhrossync_colav_config(config))


def test_multi_agent_env_keeps_drawing_by_default():
    """
    PySimTowingTankMultiAgentEnv still defaults to render_mode "human" (unchanged).
    """

    from fw.configuration import env_factory

    env = env_factory.build_default_environment(env_factory.py_sim_towingtank_multiagent_name,
                                                _colav_framework_config()).gym_env
    assert env.render_mode == "human"


@pytest.mark.parametrize("action, allowed", [("visualize", True), ("train", False), ("evaluate_reward", False)])
def test_tank_colav_only_visualizes(action, allowed):
    """
    FhRosSyncColavEnv is refused for training and reward evaluation, in main and the trainer.
    """

    from fw.configuration.env_factory import require_ros_sync_visualize_only, ros_sync_colav_env_name
    from fw.scheduling.trainer import Trainer

    if allowed:
        require_ros_sync_visualize_only(action, [ros_sync_colav_env_name])
    else:
        with pytest.raises(ValueError, match="FhRosSyncColavEnv only supports action='visualize'"):
            require_ros_sync_visualize_only(action, ["PySimTowingTankMultiAgentEnv", ros_sync_colav_env_name])
    with pytest.raises(ValueError, match="towing tank"):
        Trainer._build_eval_environment(ros_sync_colav_env_name, {})
    with pytest.raises(ValueError, match="towing tank"):
        Trainer._build_eval_config(ros_sync_colav_env_name, _colav_framework_config(), "default", None)


def test_tank_env_sets_agree():
    """
    The towing-tank env sets of env_factory and wind_current name the same envs, and
    every RosSync env reads 'ros_sync_config' in the pipeline.
    """

    from fw.configuration import env_factory, wind_current
    from fw.scheduling import pipeline_env

    assert wind_current.TOWING_TANK_ENVS == env_factory.TOWING_TANK_ENVS
    assert env_factory.ROS_SYNC_ENVS <= env_factory.TOWING_TANK_ENVS <= env_factory.WIND_CURRENT_ENVS
    assert pipeline_env.TOWING_TANK_CONFIG_ENVS["ros_sync_config"] == env_factory.ROS_SYNC_ENVS
    env_factory.initialize_all_environments()


def test_pipeline_keeps_the_tank_colav_env_visualize_only_and_on_tank_routes(tmp_path):
    """
    A FhRosSyncColavEnv block may only visualize, and only on a route the tank can sail.
    """

    import json
    from fw.scheduling.run_loader import PipelineSpecError, load_pipeline_spec

    def spec(**block_keys):
        """
        A one-block FhRosSyncColavEnv spec file.
        """

        block = {"name": "tank_colav", "env_type": "FhRosSyncColavEnv",
                 "profile": "b01_towing_tank_rossync_profile", **block_keys}
        path = tmp_path / "spec.json"
        path.write_text(json.dumps({"blocks": [block]}), encoding="utf-8")
        return str(path)

    with pytest.raises(PipelineSpecError, match="only supports action='visualize'"):
        load_pipeline_spec(spec(action="train"))
    with pytest.raises(PipelineSpecError, match="cannot be sailed in the towing tank"):
        load_pipeline_spec(spec(action="visualize", towing_tank_config={"route": "training"}))
    load_pipeline_spec(spec(action="visualize", towing_tank_config={"route": "bell"}))


def test_fh_ros_sync_colav_episode_with_a_target_ship_ends_with_the_tank_in_control_again(fake_net):
    """
    A whole episode of the factory-built env on the fake tank, with its simulated
    head-on target ship: it ends (any way) and control is handed back.
    """

    from fw.configuration.env_factory import (FhRosSyncColavEnvironment, build_fhrossync_colav_config,
                                              ros_sync_colav_env_name)

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((35.0, 5.0, 0.0, 0.3),))
    fake_net.wall_per_message = 0.002
    config = dict(_colav_framework_config(), max_steps=40)
    config["ros_sync_config"].update(control_timeout=5.0)
    env = FhRosSyncColavEnvironment(ros_sync_colav_env_name, build_fhrossync_colav_config(config)).env
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert len(env.collision_entities) == 1
    bridge = env.fh_sim
    done, steps = False, 0
    while not done and steps < 200:
        _, _, terminated, truncated, info = env.step(np.array([0.0, 0.5], dtype=np.float32))
        done = terminated or truncated
        steps += 1
    assert done and set(info) == _INFO_KEYS
    assert not bridge.has_control and fake_net.instances[0].server.stop_requests >= 1
    bridge.dispose()
