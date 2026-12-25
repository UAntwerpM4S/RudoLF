"""
Tests for the standalone AirSim training entry point helpers.
"""

from __future__ import annotations

import pytest

from pathlib import Path


def test_build_training_env_config_uses_runtime_settings(tmp_path):
    """
    Training env config is built from the runtime settings.
    """

    from airsim.train.train_airsim import _build_training_env_config

    runtime_settings = {
        "training": {
            "no_rendering_mode": True,
            "load_world_on_start": True,
            "capture_live_start_pose": False,
            "use_pause_stepping": True,
            "use_sim_time_stepping": True,
            "sim_time_per_action": 0.15,
            "frames_per_step": 12,
            "time_step": 0.2,
            "physics_update_timeout": 2.0,
            "state_poll_interval": 0.01,
            "draw_calibration_reference": False,
            "simulation_speed": 33.0,
            "episode_log_path": "logs/custom_episode_log.csv",
            "normalize_reward": False,
            "reward_normalization_scale": 95.0,
            "reset_mode": "bridge_reset",
            "progress_log_interval_steps": 321,
            "log_pause_watchdog_warnings": True,
            "max_steps": 9876,
            "curriculum_enabled": True,
            "curriculum_window_size": 5,
            "curriculum_frontier_increment": 3,
            "curriculum_window_increment": 4,
            "curriculum_success_patience": 6,
            "curriculum_randomization_scale": 7.5,
            "guidance_assist_enabled": True,
            "guidance_residual_steering_scale": 0.42,
            "guidance_residual_throttle_scale": 0.57,
            "steering_dynamics_enabled": False,
            "steering_smoothing_alpha": 0.8,
            "max_steering_rate_per_second": 1.75,
            "control_interface": "car_physics",
            "observation_profile": "ppo_route_relative_car",
            "latency_warning_threshold": 1.25,
        },
        "airsim": {
            "use_airsim": True,
            "ip": "127.0.0.1",
            "port": 41451,
            "timeout": 2.5,
            "max_retries": 7,
            "health_check_interval": 11.0,
            "csv_log_path": "bridge.csv",
            "save_slot": "slot_two",
            "simulation_speed": 99.0,
        },
    }

    config = _build_training_env_config(runtime_settings)

    assert config["training_mode"] is True
    assert config["use_airsim"] is True
    assert config["ip"] == "127.0.0.1"
    assert config["port"] == 41451
    assert config["timeout"] == 2.5
    assert config["max_retries"] == 7
    assert config["health_check_interval"] == 11.0
    assert config["csv_log_path"] == "bridge.csv"
    assert config["save_slot"] == "slot_two"
    assert config["load_world_on_start"] is True
    assert config["capture_live_start_pose"] is False
    assert config["no_rendering_mode"] is True
    assert config["use_pause_stepping"] is True
    assert config["use_sim_time_stepping"] is True
    assert config["sim_time_per_action"] == 0.15
    assert config["frames_per_step"] == 12
    assert config["time_step"] == 0.15
    assert config["physics_update_timeout"] == 2.0
    assert config["state_poll_interval"] == 0.01
    assert config["draw_calibration_reference"] is False
    assert config["simulation_speed"] == 33.0
    assert config["normalize_reward"] is False
    assert config["reward_normalization_scale"] == 95.0
    assert config["reset_mode"] == "bridge_reset"
    assert config["progress_log_interval_steps"] == 321
    assert config["log_pause_watchdog_warnings"] is True
    assert config["max_steps"] == 9876
    assert config["curriculum_enabled"] is True
    assert config["curriculum_window_size"] == 5
    assert config["curriculum_frontier_increment"] == 3
    assert config["curriculum_window_increment"] == 4
    assert config["curriculum_success_patience"] == 6
    assert config["curriculum_randomization_scale"] == 7.5
    assert config["guidance_assist_enabled"] is True
    assert config["guidance_residual_steering_scale"] == 0.42
    assert config["guidance_residual_throttle_scale"] == 0.57
    assert config["steering_dynamics_enabled"] is False
    assert config["steering_smoothing_alpha"] == 0.8
    assert config["max_steering_rate_per_second"] == 1.75
    assert config["control_interface"] == "car_physics"
    assert config["observation_profile"] == "ppo_route_relative_car"
    assert config["latency_warning_threshold"] == 1.25

    expected_suffix = Path("logs/custom_episode_log.csv")
    assert Path(config["episode_log_path"]).is_absolute()
    assert Path(config["episode_log_path"]).as_posix().endswith(expected_suffix.as_posix())


def test_run_visualization_runs_the_trained_policy_live(monkeypatch):
    """
    The AirSimEnv policy runs with the visualization settings, and no longer than
    training.max_steps.
    """

    import airsim.inference.run_inference as run_inference_module
    from airsim.train.train_airsim import run_visualization

    called = {}
    monkeypatch.setattr(run_inference_module, "run_inference", lambda **kwargs: called.update(kwargs))
    run_visualization({
        "training": {"max_steps": 3000},
        "visualization": {"draw_calibration_reference": False, "max_steps": 60000, "episodes": 2,
                          "inference_model_path": "models/Some_AirSimEnv_policy.zip"},
        "airsim": {"ip": "10.0.0.2", "port": 5000},
    })
    assert Path(called["model_path"]).name == "Some_AirSimEnv_policy.zip"
    assert (called["ip"], called["port"]) == ("10.0.0.2", 5000)
    assert (called["max_steps"], called["num_episodes"]) == (3000, 2)
    assert called["draw_calibration_reference"] is False


def test_unknown_speed_profile_is_refused():
    """
    A removed or misspelled profile does not silently fall back to other settings.
    """

    from airsim.train.train_airsim import _build_training_env_config

    with pytest.raises(ValueError, match="turbo"):
        _build_training_env_config({"training": {"speed_profile": "turbo"}})


def test_build_training_env_config_defaults_to_direct_policy_control():
    """
    Defaults: no guidance assist, car-physics control and the car observation profile.
    """

    from airsim.train.train_airsim import _build_training_env_config

    config = _build_training_env_config({"training": {}, "airsim": {}})

    assert config["guidance_assist_enabled"] is False
    assert config["control_interface"] == "car_physics"
    assert config["observation_profile"] == "ppo_route_relative_car"
    assert config["normalize_reward"] is True
    assert config["reset_mode"] == "rewind_pose"
    assert config["curriculum_enabled"] is False
    assert config["load_world_on_start"] is True
    assert config["capture_live_start_pose"] is True
    assert config["steering_dynamics_enabled"] is True
    assert config["steering_smoothing_alpha"] == 0.65
    assert config["max_steering_rate_per_second"] == 3.2


def test_speed_profiles_with_timed_steps_stay_below_the_ue5_clock_limit():
    """
    Above the limit UE5's clock is stuck, so a timed step never ends.
    """

    from airsim.train.train_airsim import TRAINING_SPEED_PROFILES
    from airsim.communication.airsim_bridge import max_ue5_clock_speed

    for name, profile in TRAINING_SPEED_PROFILES.items():
        if profile.get("use_sim_time_stepping"):
            assert profile["simulation_speed"] < max_ue5_clock_speed(), name


def test_build_training_env_config_applies_speed_profile_defaults():
    """
    Named speed profiles set their training defaults.
    """

    from airsim.train.train_airsim import _build_training_env_config

    config = _build_training_env_config(
        {
            "training": {
                "speed_profile": "safe",
            },
            "airsim": {},
        }
    )

    assert config["simulation_speed"] == 10.0
    assert config["use_pause_stepping"] is True
    assert config["use_sim_time_stepping"] is True
    assert config["sim_time_per_action"] == 2.0
    assert config["time_step"] == 2.0
    assert config["frames_per_step"] == 8
    assert config["physics_update_timeout"] == 1.2
    assert config["state_poll_interval"] == 0.003
    assert config["load_world_on_start"] is True
    assert config["capture_live_start_pose"] is True


def test_build_training_stop_condition_uses_runtime_settings():
    """
    The policy-update budget comes from the runtime settings.
    """

    from airsim.train.train_airsim import _build_training_stop_condition
    from fw.configuration.stop_condition import Criterion

    stop_condition = _build_training_stop_condition(
        {
            "training": {
                "max_policy_updates": 1750,
            },
            "airsim": {},
        }
    )

    assert stop_condition.stop_criterion == Criterion.NBR_POLICY_UPDATES
    assert stop_condition.max_time_steps == 1750


def test_invalid_runtime_settings_json_is_refused(tmp_path, monkeypatch):
    """
    A typo must not start a training with other settings; a missing file means the defaults.
    """

    import airsim.config.airsim_config as airsim_config

    runtime_path = tmp_path / "runtime_settings.json"
    monkeypatch.setattr(airsim_config, "_RUNTIME_SETTINGS_PATH", runtime_path)
    assert airsim_config.get_runtime_settings() == airsim_config.get_default_runtime_settings()
    runtime_path.write_text('{"training": {"max_policy_updates": 400,}}', encoding="utf-8")
    with pytest.raises(ValueError, match="runtime_settings.json.*line 1"):
        airsim_config.get_runtime_settings()


def test_ignored_timing_settings_are_reported(caplog):
    """
    A named speed_profile overrides the timing keys, not silently.
    """

    from airsim.config.airsim_config import get_runtime_settings, merge_runtime_settings
    from airsim.train.train_airsim import _build_training_env_config

    def _warnings(**training) -> list[str]:
        """
        Warnings about ignored settings.
        """

        caplog.clear()
        with caplog.at_level("WARNING"):
            _build_training_env_config({"training": {"episode_log_path": "", **training}})
        return [record.getMessage() for record in caplog.records if "is ignored" in record.getMessage()]

    assert len(_warnings(speed_profile="safe", sim_time_per_action=1.0, simulation_speed=5.0)) == 2
    assert not _warnings(speed_profile="custom", sim_time_per_action=1.0, simulation_speed=5.0)
    assert not _warnings(speed_profile="safe")
    assert not _warnings(**merge_runtime_settings(get_runtime_settings())["training"] | {"episode_log_path": ""})


@pytest.mark.parametrize("in_config", ({}, {"steps_per_update": 512, "eval_frequency": 7, "episode_return_metric": False}))
def test_training_settings_reach_the_agent(monkeypatch, in_config):
    """
    steps_per_update, the checkpoint interval and the measure for Best_ reach the PPO
    agent of AirSimEnv only; a value in config.py takes precedence.
    """

    import fw.scheduling.trainer as trainer_module
    from types import SimpleNamespace
    from airsim.train import train_airsim
    from fw.configuration import config, env_factory

    monkeypatch.setitem(config.AIRSIM_HYPERPARAMETER_OVERRIDES, "PPO", {"gamma": 0.99, **in_config})
    env = SimpleNamespace(gym_env=SimpleNamespace(type_name="AirSimEnv", close=lambda: None))
    monkeypatch.setattr(env_factory, "get", lambda *args, **kwargs: env)
    monkeypatch.setattr("fw.configuration.profile_applier.apply_profile", lambda *args, **kwargs: None)
    seen = {}

    class _Trainer:
        """
        Keeps the hyperparameters a real one would use.
        """

        def __init__(self, *args) -> None:
            """
            Ignore the arguments.
            """

        @staticmethod
        def train(_stop_conditions) -> dict:
            """
            Read the hyperparameters.
            """

            seen.update(config.get_hyperparameters("PPO", "AirSimEnv"))
            return {}

    monkeypatch.setattr(trainer_module, "Trainer", _Trainer)
    train_airsim.run_training({"training": {"steps_per_update": 1000, "checkpoint_every_updates": 3,
                                            "episode_log_path": ""}})
    expected = {"steps_per_update": 1000, "eval_frequency": 3, "episode_return_metric": True, **in_config}
    assert {key: seen[key] for key in expected} == expected
    other = config.get_hyperparameters("PPO", "PySimEnv")
    assert other["eval_frequency"] == 100 and "episode_return_metric" not in other


def test_steering_settings_reach_the_env_and_inference_uses_the_training_step(monkeypatch):
    """
    The wrapper forwards the steering settings, and a trained policy runs with the
    training's step duration and steering dynamics.
    """

    from fw.configuration import env_factory
    from airsim.train.train_airsim import (
        _build_training_env_config,
        policy_env_settings,
    )

    runtime = {"training": {"speed_profile": "safe", "steering_dynamics_enabled": False,
                            "steering_smoothing_alpha": 0.1, "max_steering_rate_per_second": 0.5}}
    captured = {}

    class _Env:
        """
        AirSimEnv stand-in.
        """

        def __init__(self, **kwargs):
            """
            Keep the arguments.
            """

            captured.update(kwargs)

    monkeypatch.setattr(env_factory, "AirSimEnv", _Env)
    env_factory.AirSimEnvironment("AirSimEnv", _build_training_env_config(runtime))
    settings = policy_env_settings(runtime)
    for source in (captured, settings):
        assert source["steering_dynamics_enabled"] is False
        assert source["steering_smoothing_alpha"] == 0.1
        assert source["max_steering_rate_per_second"] == 0.5
        assert source["time_step"] == 2.0


def test_training_stops_at_the_time_limit(monkeypatch):
    """
    max_training_hours ends the training after the first policy update past it; 0 or
    no value means no limit.
    """

    from fw.configuration import stop_condition as module
    from airsim.train.train_airsim import _build_training_stop_condition

    now = [100.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    limited = _build_training_stop_condition({"training": {"max_policy_updates": 400, "max_training_hours": 14.0}})
    unlimited = _build_training_stop_condition({"training": {"max_policy_updates": 400, "max_training_hours": 0}})
    now[0] += 13.9 * 3600
    assert not limited.should_stop(5, 0.0, 0.0)[0]
    now[0] += 0.2 * 3600
    assert limited.should_stop(5, 0.0, 0.0)[0] and "14 hours" in limited.should_stop(5, 0.0, 0.0)[1]
    assert not unlimited.should_stop(5, 0.0, 0.0)[0]
    assert "at most 14 hours" in str(limited)
    limited.reset()
    assert not limited.should_stop(5, 0.0, 0.0)[0]


def test_a_failed_training_gives_exit_code_1():
    """
    run_training() reports a failure in its metrics.
    """

    from airsim.train.train_airsim import exit_code

    assert exit_code({"AirSimEnv": {"status": "failure", "error": "RPC timeout"}}) == 1
    assert exit_code({"AirSimEnv": {"status": "success", "duration": 1.0}}) == 0
    assert exit_code({}) == 1     # UE5 not reachable: nothing trained
