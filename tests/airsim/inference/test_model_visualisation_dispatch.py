"""
Tests for model-visualization dispatch through fw.main_with_airsim.
"""

import runpy
import pytest


def test_main_with_airsim_dispatches_model_visualisation(monkeypatch):
    """
    With model_visualise enabled, main_with_airsim calls run_visualise_models with the
    runtime-setting arguments (not run_inference) and exits with code 0.
    """

    runtime = {
        "visualization": {
            "model_visualise": True,
            "inference_visualise": False,
            "model_path": "src/models/PySimEnv_PPO_policy.zip",
            "environment_name": "auto",
            "episodes": 2,
            "max_steps": 123,
            "device": "cpu",
            "log_every": 7,
            "draw_calibration_reference": True,
            "mirror_controls_in_ue5": False,
            "animate_steering_in_ue5": True,
            "animate_throttle_in_ue5": False,
            "render_interpolation_steps": 8,
            "steering_visual_gain": 0.35,
            "throttle_visual_gain": 1.0,
            "use_kinematics_in_ue5": False,
            "min_render_hz": 90.0,
            "max_translation_step": 0.15,
            "max_yaw_step_deg": 1.5,
            "lock_path_in_ue5": False,
            "vehicle_object_name": "",
        },
        "airsim": {
            "ip": "",
            "port": 41451,
            "save_slot": "simulator_1",
            "simulation_speed": 10.0,
        },
    }

    import airsim.config.airsim_config as airsim_config
    monkeypatch.setattr(airsim_config, "get_runtime_settings", lambda: runtime)

    called = {}

    import airsim.inference.run_visualise_models as run_visualise_models_module

    def _fake_run_visualise_models(**kwargs):
        """
        Record the call arguments.
        """

        called.update(kwargs)

    monkeypatch.setattr(run_visualise_models_module, "run_visualise_models", _fake_run_visualise_models)

    import airsim.inference.run_inference as run_inference_module

    def _fail_run_inference(**kwargs):
        """
        Fail if called.
        """

        raise AssertionError("run_inference should not be called when model_visualise=True")

    monkeypatch.setattr(run_inference_module, "run_inference", _fail_run_inference)

    import multiprocessing
    monkeypatch.setattr(multiprocessing, "set_start_method", lambda *args, **kwargs: None)

    with pytest.raises(SystemExit) as exc:
        runpy.run_module("fw.main_with_airsim", run_name="__main__")

    from pathlib import Path

    assert exc.value.code == 0
    assert Path(called["model_path"]).name == "PySimEnv_PPO_policy.zip"
    assert "models" in Path(called["model_path"]).parts
    assert called["env_name"] == "auto"
    assert called["port"] == 41451
    assert called["num_episodes"] == 2
    assert called["max_steps"] == 123
    assert called["simulation_speed"] == 10.0


def test_main_with_airsim_model_visualisation_exits_cleanly_when_ue5_is_unreachable(monkeypatch, capsys):
    """
    A ConnectionError from the model visualizer becomes SystemExit(1) with a message
    explaining that UE5 is not reachable.
    """

    runtime = {
        "visualization": {
            "model_visualise": True,
            "inference_visualise": False,
        },
        "airsim": {
            "ip": "",
            "port": 41451,
        },
    }

    import airsim.config.airsim_config as airsim_config
    monkeypatch.setattr(airsim_config, "get_runtime_settings", lambda: runtime)

    import airsim.inference.run_visualise_models as run_visualise_models_module

    def _raise_connection_error(**kwargs):
        """
        Simulate an unreachable UE5.
        """

        raise ConnectionError("AirSimBridge could not connect to UE5 at 127.0.0.1:41451.")

    monkeypatch.setattr(
        run_visualise_models_module,
        "run_visualise_models",
        _raise_connection_error,
    )

    import multiprocessing
    monkeypatch.setattr(multiprocessing, "set_start_method", lambda *args, **kwargs: None)

    with pytest.raises(SystemExit) as exc:
        runpy.run_module("fw.main_with_airsim", run_name="__main__")

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "UE5-dependent AirSim visualisation was requested" in captured.out
    assert "AirSimBridge could not connect to UE5" in captured.out


def test_visualize_without_flags_runs_the_airsim_policy(monkeypatch):
    """
    A visualize action from fw.main with both visualise flags off runs the trained
    AirSimEnv policy through run_inference.
    """

    import multiprocessing
    import airsim.config.airsim_config as airsim_config
    import airsim.inference.run_inference as run_inference_module

    called = {}
    monkeypatch.setenv("FW_MAIN_ACTION_OVERRIDE", "visualize")
    monkeypatch.setattr(airsim_config, "get_runtime_settings", lambda: {
        "visualization": {"model_visualise": False, "inference_visualise": False}})
    monkeypatch.setattr(run_inference_module, "run_inference", lambda **kwargs: called.update(kwargs))
    monkeypatch.setattr(multiprocessing, "set_start_method", lambda *args, **kwargs: None)

    with pytest.raises(SystemExit) as exc:
        runpy.run_module("fw.main_with_airsim", run_name="__main__")
    assert exc.value.code == 0
    assert called["model_path"].endswith("AirSimEnv_PPO_policy.zip")


@pytest.mark.parametrize("metrics, code", (({"AirSimEnv": {"status": "success"}}, 0),
                                           ({"AirSimEnv": {"status": "failure"}}, 1), ({}, 1)))
def test_main_with_airsim_reports_a_failed_training(monkeypatch, metrics, code):
    """
    fw.main sees from the exit code whether the training succeeded.
    """

    import multiprocessing
    import airsim.train.train_airsim as train_airsim

    monkeypatch.setenv("FW_MAIN_ACTION_OVERRIDE", "train")
    monkeypatch.setattr(train_airsim, "run_training", lambda *args, **kwargs: metrics)
    monkeypatch.setattr(multiprocessing, "set_start_method", lambda *args, **kwargs: None)
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("fw.main_with_airsim", run_name="__main__")
    assert exc.value.code == code
