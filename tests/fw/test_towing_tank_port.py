"""
Tests for the towing-tank port onto main: the tank-only settings (B01 limits,
spawn rules, hyperparameters, config section, pipeline overrides, allowed
dynamics models, wind/current) and that the Western Scheldt envs keep main's.
"""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from fw.collision_avoidance.scenario_builder import ScenarioBuilder
from fw.common.default_positions import DEFAULT_FRAMEWORK_SHIP_POS, TOWING_TANK_ROUTES
from fw.configuration.config import get_config_parameters
from fw.configuration import env_factory
from fw.dynamics.dynamics_model import Model
from fw.environments.py_sim_towing_tank import PySimTowingTankEnv, TANK_DYNAMICS_MODELS
from fw.scheduling import pipeline_env
from fw.scheduling.run_loader import PipelineSpecError, load_pipeline_spec
from fw.ships.ship_factory import ShipModel, create_ship

_TANK_FILES = dict(overall_contour="env_towing_tank.csv", depth_contour="env_towing_tank_depth.csv")


def _bell_env(**kwargs):
    """
    A PySimTowingTankEnv on the bell route (B01 surrogate unless overridden).
    """

    trajectory, start, target = TOWING_TANK_ROUTES["bell"]
    args = dict(dynamics_model=Model.UGENT_B01_SURROGATE, ship_model=ShipModel.B01,
                ugent_b01_surrogate_config={"ukc_percent": 379}, trajectory=trajectory,
                start_pos=np.array(start), target_pos=np.array(target), **_TANK_FILES)
    args.update(kwargs)
    return PySimTowingTankEnv(**args)


# ---- B01 limits -------------------------------------------------------------------

def test_b01_preset_has_the_tank_limits():
    """
    ShipModel.B01: rudder rate 28.8 deg/s and surge capped at 0.8 m/s (Marco).
    """

    spec = create_ship(ShipModel.B01).specifications
    assert math.degrees(spec.max_rudder_rate) == pytest.approx(28.8)
    assert spec.surge_limits == pytest.approx((0.0, 0.8))


def test_western_scheldt_envs_still_refuse_b01():
    """
    The full-scale check is kept: PySimEnv refuses the model-scale B01.
    """

    from fw.environments.py_sim_env import PySimEnv

    with pytest.raises(ValueError, match="model-scale"):
        PySimEnv(dynamics_model=Model.UGENT_B01_SURROGATE, ship_model=ShipModel.B01)


# ---- Spawn rules ------------------------------------------------------------------

def _eligible_segments(n_checkpoints, **env_attributes):
    """
    ScenarioBuilder's eligible dynamic-TS segments on a straight route.
    """

    env = SimpleNamespace(checkpoints=[{"pos": np.array([10.0 * i, 0.0])} for i in range(n_checkpoints)],
                          **env_attributes)
    ScenarioBuilder(env).cache_checkpoint_segments()
    return list(env._eligible_dynamic_seg_indices)


def test_default_spawn_rules_are_main_s():
    """
    Without the tank attributes, dynamic TS skip the first 2 and last 5 segments.
    """

    assert _eligible_segments(21) == list(range(2, 20 - 5))    # 21 checkpoints: 20 segments


def test_tank_spawn_rules_come_from_the_env():
    """
    The tank COLAV envs skip the first 10 segments and none at the end, with a
    2 m head-on jitter; ScenarioBuilder reads these from the env.
    """

    from fw.environments.py_sim_towing_tank_multiagent import PySimTowingTankMultiAgentEnv

    trajectory, start, target = TOWING_TANK_ROUTES["bell"]
    env = PySimTowingTankMultiAgentEnv(dynamics_model=Model.UGENT_B01_SURROGATE, ship_model=ShipModel.B01,
                                       ugent_b01_surrogate_config={"ukc_percent": 379},
                                       start_pos=np.array(start), target_pos=np.array(target),
                                       trajectory=trajectory, **_TANK_FILES)
    assert (env.dynamic_spawn_skip_first_segments, env.dynamic_spawn_skip_last_segments) == (10, 0)
    assert env.headon_lateral_jitter == 2.0
    assert _eligible_segments(21, dynamic_spawn_skip_first_segments=10,
                              dynamic_spawn_skip_last_segments=0) == list(range(10, 20))


def test_western_scheldt_colav_uses_main_s_classifier():
    """
    The tank COLAV envs use the branch's classifier module; main's is unchanged.
    """

    from fw.collision_avoidance import scenario_classifier, towing_tank_scenario_classifier
    from fw.environments import py_sim_towing_tank_colav_base

    assert py_sim_towing_tank_colav_base.ScenarioClassifier is towing_tank_scenario_classifier.ScenarioClassifier
    assert scenario_classifier.ScenarioClassifier is not towing_tank_scenario_classifier.ScenarioClassifier


# ---- Dynamics models and wind/current ---------------------------------------------

def test_tank_dynamics_models():
    """
    The tank supports the model-scale B01 surrogate and the real tank (ROS_SYNC) only.
    """

    assert TANK_DYNAMICS_MODELS == {Model.UGENT_B01_SURROGATE, Model.ROS_SYNC}


def test_b01_runs_in_the_tank():
    """
    The B01 surrogate builds and steps in the tank.
    """

    env = _bell_env()
    env.reset(seed=0)
    obs, *_ = env.step(np.zeros(env.action_space.shape, dtype=np.float32))
    assert np.all(np.isfinite(obs))


@pytest.mark.parametrize("model", [Model.FOSSEN, Model.FOSSEN_SWAY_FLIP, Model.NOMOTO, Model.UANTWERP,
                                   Model.UGENT_SURROGATE, Model.FH_TABULAR])
def test_full_scale_dynamics_models_are_refused_in_the_tank(model):
    """
    Fossen, Nomoto, UAntwerp, UGent (Tripoli) and FH are full-scale models: refused
    in the model-scale towing tank, also with the B01 ship.
    """

    with pytest.raises(ValueError, match="supports"):
        _bell_env(dynamics_model=model)


@pytest.mark.parametrize("ship", [ShipModel.MYZAKO_37, ShipModel.TRIPOLI_38])
def test_full_scale_ships_are_refused_in_the_tank(ship):
    """
    The towing tank is model scale: full-scale ship presets are refused.
    """

    with pytest.raises(ValueError, match="full-scale"):
        _bell_env(ship_model=ship)


def test_tank_defaults_are_model_scale():
    """
    Without dynamics/ship arguments the tank envs use the B01 surrogate and ship.
    """

    from fw.environments.py_sim_towing_tank_multiagent import PySimTowingTankMultiAgentEnv

    trajectory, start, target = TOWING_TANK_ROUTES["bell"]
    for cls in (PySimTowingTankEnv, PySimTowingTankMultiAgentEnv):
        env = cls(trajectory=trajectory, start_pos=np.array(start), target_pos=np.array(target),
                  ugent_b01_surrogate_config={"ukc_percent": 379}, **_TANK_FILES)
        assert (env.dynamics_model, env.ship_model) == (Model.UGENT_B01_SURROGATE, ShipModel.B01)


@pytest.mark.parametrize("flags", [dict(wind=True), dict(current=True)])
def test_tank_refuses_wind_and_current(flags):
    """
    Wind and current are not used in the towing tank.
    """

    with pytest.raises(ValueError, match="wind and current"):
        _bell_env(**flags)


def test_tank_wrapper_refuses_wind_current_settings():
    """
    A wind_current setting other than all off is refused by the tank wrapper.
    """

    config = get_config_parameters()
    config["wind_current"] = dict(config["wind_current"], observe_wind="actual", wind="random")
    with pytest.raises(ValueError, match="towing tank\\) does not use wind and current"):
        env_factory.PySimTowingTankEnvironment(env_factory.py_sim_env_towingtank_name,
                                               env_factory.build_towing_tank_config(config))


# ---- Config section ---------------------------------------------------------------

@pytest.mark.parametrize("route", sorted(TOWING_TANK_ROUTES))
def test_towing_tank_config_route_sets_the_geometry(route):
    """
    The route of towing_tank_config sets trajectory, start and target; the
    framework config itself (Western Scheldt) is left unchanged.
    """

    config = get_config_parameters()
    config["towing_tank_config"] = dict(config["towing_tank_config"], route=route)
    tank = env_factory.towing_tank_framework_config(config)
    trajectory, start, target = TOWING_TANK_ROUTES[route]
    assert (tank["trajectory"], tank["start_pos"], tank["target_pos"]) == (trajectory, start, target)
    assert tank["overall_contour"] == "env_towing_tank.csv"
    assert tuple(config["start_pos"]) == tuple(DEFAULT_FRAMEWORK_SHIP_POS)


def test_unknown_route_is_refused():
    """
    A misspelled route raises instead of falling back to the bell route.
    """

    config = dict(get_config_parameters(), towing_tank_config={"route": "belll"})
    with pytest.raises(ValueError, match="route"):
        env_factory.towing_tank_framework_config(config)


def test_pysim_env_keeps_the_western_scheldt_geometry():
    """
    PySimEnv's builder still reads config.py's Western Scheldt keys; the tank
    builders read the tank section.
    """

    config = get_config_parameters()
    pysim = env_factory.ENVIRONMENT_CONFIG_BUILDERS[env_factory.py_sim_env_name](config)
    tank = env_factory.ENVIRONMENT_CONFIG_BUILDERS[env_factory.py_sim_env_towingtank_name](config)
    multi = env_factory.ENVIRONMENT_CONFIG_BUILDERS[env_factory.py_sim_towingtank_multiagent_name](config)
    ros = env_factory.ENVIRONMENT_CONFIG_BUILDERS[env_factory.ros_sync_env_name](config)
    assert pysim["overall_contour"] == config["overall_contour"] != "env_towing_tank.csv"
    for cfg in (tank, multi, ros):
        assert cfg["overall_contour"] == "env_towing_tank.csv"
        assert cfg["trajectory"] == TOWING_TANK_ROUTES["bell"][0]
    assert ros["ros_sync_config"] == config["ros_sync_config"]


# ---- Pipeline overrides -----------------------------------------------------------

def _spec(tmp_path, **block_keys):
    """
    A one-block spec file (B01 PySimTowingTankEnv block unless overridden).
    """

    block = {"name": "tank", "env_type": "PySimTowingTankEnv", "profile": "ugent_b01_surrogate_profile",
             **block_keys}
    path = tmp_path / "spec.json"
    path.write_text(json.dumps({"blocks": [block]}), encoding="utf-8")
    return str(path)


def test_pipeline_block_overrides_the_tank_route(tmp_path):
    """
    A block's towing_tank_config merges over config.py's and reaches the env config.
    """

    block = load_pipeline_spec(_spec(tmp_path, towing_tank_config={"route": "step"})).blocks[0]
    cfg = pipeline_env.block_framework_config(block, pipeline_env.resolve_block_profile(block))
    assert cfg["towing_tank_config"]["route"] == "step"
    assert cfg["towing_tank_config"]["overall_contour"] == "env_towing_tank.csv"   # kept from config.py
    env_cfg = pipeline_env._CONFIG_BUILDERS[env_factory.py_sim_env_towingtank_name](cfg)
    assert env_cfg["trajectory"] == TOWING_TANK_ROUTES["step"][0]


def test_pipeline_builds_a_tank_block(tmp_path):
    """
    The pipeline builds a tank env from a block.
    """

    block = load_pipeline_spec(_spec(tmp_path)).blocks[0]
    cfg = pipeline_env.block_framework_config(block, pipeline_env.resolve_block_profile(block))
    env, name = pipeline_env.build_block_environment(block, cfg)
    assert name == env_factory.py_sim_env_towingtank_name
    assert env.gym_env.training_name == "tank"


def test_pipeline_refuses_unknown_tank_keys(tmp_path):
    """
    Unknown keys in towing_tank_config are refused at load time.
    """

    with pytest.raises(PipelineSpecError, match="unknown key"):
        load_pipeline_spec(_spec(tmp_path, towing_tank_config={"rout": "step"}))


def test_pipeline_refuses_tank_config_on_other_envs(tmp_path):
    """
    towing_tank_config on a Western Scheldt block and ros_sync_config on a
    simulated tank block are refused.
    """

    with pytest.raises(PipelineSpecError, match="towing_tank_config"):
        load_pipeline_spec(_spec(tmp_path, env_type="PySimEnv", profile="default_profile",
                                 towing_tank_config={"route": "step"}))
    with pytest.raises(PipelineSpecError, match="ros_sync_config"):
        load_pipeline_spec(_spec(tmp_path, ros_sync_config={"rudder_sign": 1.0}))


# ---- Review follow-ups ------------------------------------------------------------

def test_tank_multi_agent_env_builds_from_config():
    """
    PySimTowingTankMultiAgentEnv builds through the factory (main.py) and its
    config carries no legacy wind/current keys.
    """

    config = dict(get_config_parameters(), dynamics_model=Model.UGENT_B01_SURROGATE, ship_model=ShipModel.B01)
    env_cfg = env_factory.build_towing_tank_multiagent_config(config)
    assert "wind" not in env_cfg and "current" not in env_cfg
    wrapper = env_factory.build_default_environment(env_factory.py_sim_towingtank_multiagent_name, config)
    assert type(wrapper.gym_env).__name__ == "PySimTowingTankMultiAgentEnv"


def test_pipeline_builds_a_tank_multi_agent_block(tmp_path):
    """
    A tank multi-agent block loads and builds in the pipeline (main_pipeline.py
    itself refuses to train it, as it does for MultiPolicyColavEnv).
    """

    block = load_pipeline_spec(_spec(tmp_path, env_type="PySimTowingTankMultiAgentEnv",
                                     profile="ugent_b01_surrogate_profile")).blocks[0]
    cfg = pipeline_env.block_framework_config(block, pipeline_env.resolve_block_profile(block))
    _, name = pipeline_env.build_block_environment(block, cfg)
    assert name == env_factory.py_sim_towingtank_multiagent_name


def test_main_pipeline_refuses_the_tank_multi_agent_env(tmp_path):
    """
    main_pipeline.py only runs single-policy PPO: a tank multi-agent block is
    refused before anything runs.
    """

    import subprocess
    import sys
    from pathlib import Path

    src = Path(env_factory.__file__).resolve().parents[2]
    spec = _spec(tmp_path, env_type="PySimTowingTankMultiAgentEnv", profile="ugent_b01_surrogate_profile")
    before = {p for d in ("logs", "run_archives") for p in (src / d).glob("spec_*")}
    result = subprocess.run([sys.executable, "-m", "fw.main_pipeline", "--spec", spec], cwd=src,
                            capture_output=True, text=True, timeout=300,
                            env={**__import__("os").environ, "PYTHONPATH": str(src), "MPLBACKEND": "Agg"})
    for leftover in {p for d in ("logs", "run_archives") for p in (src / d).glob("spec_*")} - before:
        leftover.unlink()   # the refused run's log and run bundle
    assert result.returncode == 1
    assert "needs a multi-policy agent" in result.stdout + result.stderr


@pytest.mark.parametrize("action, ok", [("train", False), ("evaluate_reward", False), ("visualize", True)])
def test_pipeline_keeps_the_real_tank_visualize_only(tmp_path, action, ok):
    """
    An FhRosSyncEnv block may only visualize, as in main.py.
    """

    extra = {"reward_configs": [{"type": "FhRosSyncEnv"}]} if action == "evaluate_reward" else {}
    spec = _spec(tmp_path, env_type="FhRosSyncEnv", profile="b01_towing_tank_rossync_profile", action=action, **extra)
    if ok:
        load_pipeline_spec(spec)
    else:
        with pytest.raises(PipelineSpecError, match="only supports action='visualize'"):
            load_pipeline_spec(spec)


def test_tank_multi_agent_checkpoint_with_frozen_slot_reloads(tmp_path, monkeypatch):
    """
    A saved tank COLAV agent (slot 0: the frozen, narrower path-following policy)
    loads again (visualize / reuse), and the frozen slot is re-frozen and
    re-checksummed from the archive.
    """

    from fw.configuration.config import get_hyperparameters, MULTI_POLICY_SINGLE_NAME
    from fw.configuration.config_profile import ProfileRegistry
    from fw.policies.ppo_policy import PPOPolicy
    from fw.scheduling import agent_manager as am

    config = dict(get_config_parameters(), dynamics_model=Model.UGENT_B01_SURROGATE, ship_model=ShipModel.B01)
    env = env_factory.build_default_environment(env_factory.py_sim_towingtank_multiagent_name, config).gym_env
    path_policy = tmp_path / "path_following.zip"
    PPOPolicy(env.path_following_obs_dim, 2, "cpu").save(str(path_policy))
    monkeypatch.setattr(am, "TOWING_TANK_PATH_POLICY_FILE", str(path_policy))   # absolute: Path / abs = abs

    hp = dict(get_hyperparameters(MULTI_POLICY_SINGLE_NAME, env_name="PySimTowingTankMultiAgentEnv"),
              model_dir=str(tmp_path / "models"))
    agent = am.AgentManager(MULTI_POLICY_SINGLE_NAME, ProfileRegistry.get("ugent_b01_surrogate_profile"),
                            hp)._build_multi_policy_single_agent(env)
    assert 0 in agent.frozen_pids
    assert agent.policies[0].input_dim == env.path_following_obs_dim < agent.policy_obs_dim

    agent.save_policy("ckpt")
    agent.load_policy("ckpt")
    assert agent.policies[0].input_dim == env.path_following_obs_dim
    assert not any(p.requires_grad for p in agent.policies[0].network.parameters())
    agent._assert_frozen_policy_integrity()
    obs, _ = env.reset(seed=0)
    assert np.all(np.isfinite(agent.predict(obs, deterministic=True)[0]))


def test_western_scheldt_multi_policy_load_keeps_main_s_size_check(tmp_path):
    """
    Without path_following_obs_dim (Western Scheldt), a narrower policy is still
    refused, as on main.
    """

    from fw.policies.multi_policy_single_agent import MultiPolicySingleAgent
    from fw.policies.ppo_policy import PPOPolicy

    agent = SimpleNamespace(env=SimpleNamespace(), policy_obs_dim=20, output_dim=2)
    with pytest.raises(ValueError, match="observation/action size"):
        MultiPolicySingleAgent._require_slot_policy_dims(agent, PPOPolicy(11, 2, "cpu"), "narrow")


# ---- Second review follow-ups -----------------------------------------------------

def test_reward_evaluation_refuses_the_tank_colav_env():
    """
    evaluate_reward does not support the tank COLAV env (it needs MPSA with the
    frozen slot); the single-agent tank env is still supported.
    """

    from fw.scheduling.trainer import Trainer

    config = dict(get_config_parameters(), dynamics_model=Model.UGENT_B01_SURROGATE, ship_model=ShipModel.B01)
    for build in (lambda name: Trainer._build_eval_config(name, config, "default", None),
                  lambda name: Trainer._build_eval_environment(name, {})):
        with pytest.raises(ValueError, match="reward evaluation does not support it"):
            build("PySimTowingTankMultiAgentEnv")
    cfg = Trainer._build_eval_config("PySimTowingTankEnv", config, "default", None)
    assert cfg["trajectory"] == TOWING_TANK_ROUTES["bell"][0]


def test_ros_sync_block_may_override_and_log_the_b01_config(tmp_path):
    """
    An FhRosSyncEnv block may set ugent_b01_surrogate_config (n_max_rpm) and the
    run record logs it; other non-B01 blocks are still refused.
    """

    spec = _spec(tmp_path, env_type="FhRosSyncEnv", profile="b01_towing_tank_rossync_profile", action="visualize",
                 ugent_b01_surrogate_config={"n_max_rpm": 1650})
    block = load_pipeline_spec(spec).blocks[0]
    cfg = pipeline_env.block_framework_config(block, pipeline_env.resolve_block_profile(block))
    described = pipeline_env.describe_block_config(block, cfg)
    assert described["ugent_b01_surrogate_config"]["n_max_rpm"] == 1650
    assert "ros_sync_config" in described and "towing_tank_config" in described
    with pytest.raises(PipelineSpecError, match="only read by dynamics model ROS_SYNC or UGENT_B01_SURROGATE"):
        load_pipeline_spec(_spec(tmp_path, env_type="PySimEnv", profile="ugent_surrogate_profile",
                                 ugent_b01_surrogate_config={"n_max_rpm": 1650}))


def test_pipeline_checks_the_tank_route_at_load(tmp_path):
    """
    An unknown route is refused when the spec loads, and so is a route that cannot
    be sailed in the tank on an FhRosSyncEnv block.
    """

    with pytest.raises(PipelineSpecError, match="unknown route"):
        load_pipeline_spec(_spec(tmp_path, towing_tank_config={"route": "belll"}))
    with pytest.raises(PipelineSpecError, match="cannot be sailed in the towing tank"):
        load_pipeline_spec(_spec(tmp_path, env_type="FhRosSyncEnv", profile="b01_towing_tank_rossync_profile",
                                 action="visualize", towing_tank_config={"route": "training"}))
    load_pipeline_spec(_spec(tmp_path, towing_tank_config={"route": "training"}))    # simulation: fine


def _render_one_episode(env, tmp_path):
    """
    Render a short synthetic episode of *env* with MatplotlibRenderer.
    """

    import matplotlib.pyplot as plt
    from fw.postprocessing.matplotlib_renderer import MatplotlibRenderer
    from fw.postprocessing.metrics_computer import MetricsComputer
    from fw.postprocessing.ship_episode_data import ShipEpisodeData

    n = 20
    start = np.asarray(env.checkpoints[0]["pos"], dtype=float)
    episode = ShipEpisodeData(ship_id="ship", episode=0, path=start + np.outer(np.arange(n), [1.0, 0.0]),
                              cross_errors=np.zeros(n), rudder_actions=np.zeros(n), rudder_changes=np.zeros(n),
                              thrust_actions=np.zeros(n), thrust_changes=np.zeros(n), heading_errors=np.zeros(n),
                              velocities=np.ones(n), ukc_measurements=np.ones(n), reward=0.0)
    data = {"ship": [episode]}
    metrics = {"ship": MetricsComputer._compute_ship("ship", [episode])}
    MatplotlibRenderer.render(data, metrics, env, save_path=str(tmp_path / "image.png"), show_plots=False)
    plt.close("all")


def test_western_scheldt_hatching_uses_main_s_code(monkeypatch, tmp_path):
    """
    Western Scheldt trajectory plots draw the hatched area with main's
    create_hashed_area; only the towing tank uses create_hatched_area_paths.
    """

    from fw.environments.py_sim_env import PySimEnv
    from fw.postprocessing.matplotlib_renderer import MatplotlibRenderer

    calls = []
    for name in ("create_hashed_area", "create_hatched_area_paths"):
        original = getattr(MatplotlibRenderer, name).__func__
        monkeypatch.setattr(MatplotlibRenderer, name, classmethod(
            lambda cls, *a, _n=name, _f=original, **k: calls.append(_n) or _f(cls, *a, **k)))
    _render_one_episode(PySimEnv(), tmp_path)
    assert calls == ["create_hashed_area"]
    calls.clear()
    _render_one_episode(_bell_env(), tmp_path)
    assert calls == ["create_hatched_area_paths"]


def test_surrogate_config_check_uses_config_py_model_when_profile_has_none(tmp_path):
    """
    A block whose profile sets no dynamics model (default_profile) is checked
    against config.py's model: a surrogate config for another model gives a
    PipelineSpecError, not an AttributeError.
    """

    config_model = get_config_parameters()["dynamics_model"]
    with pytest.raises(PipelineSpecError, match=f"but this block uses {config_model.name}"):
        load_pipeline_spec(_spec(tmp_path, env_type="PySimEnv", profile="default_profile",
                                 ugent_b01_surrogate_config={"n_max_rpm": 1650}))
