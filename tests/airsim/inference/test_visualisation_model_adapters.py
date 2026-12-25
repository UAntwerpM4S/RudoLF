"""
Tests for the model-visualisation adapters.
"""

from __future__ import annotations

import pytest
import numpy as np
import airsim.inference.visualisation_models.model_adapters as module

from types import SimpleNamespace
from fw.configuration import env_factory
from fw.ships.ship_factory import ShipModel
from fw.dynamics.dynamics_model import Model
from fw.environments.py_sim_env import PySimEnv
from fw.configuration.config import load_config_parameters
from fw.configuration.config_profile import ProfileRegistry
from fw.configuration.profile_applier import apply_profile
from airsim.inference.run_visualise_models import _segment_duration
from airsim.inference.visualisation_models.model_adapters import (
    FhSimVisualisationAdapter,
    PySimVisualisationAdapter,
    get_supported_environment_names,
    get_supported_model_families,
    resolve_visualisation_adapter,
)


class _FakeCoordTransform:
    """
    Small coordinate-transform stub for adapter motion-state tests.
    """

    def framework_to_airsim(self, x: float, y: float, z: float):
        """
        Shift the position by a fixed offset.
        """

        return x + 100.0, y - 50.0, z

    def framework_heading_to_airsim_yaw(self, heading: float) -> float:
        """
        Shift the heading by a fixed offset.
        """

        return heading + 0.25

    def framework_velocity_to_airsim(self, vx: float, vy: float):
        """
        Shift the velocity by a fixed offset.
        """

        return vx + 1.0, vy - 2.0

    def framework_yaw_rate_to_airsim(self, yaw_rate: float) -> float:
        """
        Shift the yaw rate by a fixed offset.
        """

        return yaw_rate - 0.1


def _framework_env(
    *,
    ship_pos=None,
    heading: float = 0.3,
    u: float = 4.0,
    v: float = 1.5,
    r: float = 0.2,
    performed_action=None,
):
    """
    Build a lightweight framework-environment double for adapter tests.
    """

    return SimpleNamespace(
        ship_pos=np.array([12.0, 34.0], dtype=np.float32) if ship_pos is None else ship_pos,
        phys_sims=[SimpleNamespace(state=SimpleNamespace(heading=heading, u=u, v=v, r=r))],
        performed_action=performed_action,
        ships=[
            SimpleNamespace(
                specifications=SimpleNamespace(
                    max_rudder_angle=1.0,
                    min_thrust=-1.0,
                    max_thrust=1.0,
                    surge_limits=(0.0, 5.0),
                )
            )
        ],
    )


def _bridge(*, connected: bool = True):
    """
    Build a lightweight bridge double for adapter tests.
    """

    return SimpleNamespace(
        coord_transform=_FakeCoordTransform(),
        render_z=-7.5,
        is_connected=connected,
        airsim=SimpleNamespace(CarControls=lambda: SimpleNamespace()),
        set_pose=lambda *args, **kwargs: None,
        set_kinematics=lambda *args, **kwargs: None,
        set_object_pose=lambda *args, **kwargs: None,
        set_controls=lambda *args, **kwargs: None,
        get_vehicle_pose=lambda: None,
    )


def test_supported_model_families_are_exposed():
    """
    The registry should expose the public adapter families.
    """

    assert get_supported_model_families() == ("pysim", "fhsim")


def test_supported_environment_names_are_exposed():
    """
    The registry should expose the registered framework environments.
    """

    assert get_supported_environment_names() == ("FhSimEnv", "PySimEnv")


def test_auto_detects_fhsim_adapter_from_model_name():
    """
    FHSim model names should select the FHSim adapter automatically.
    """

    adapter = resolve_visualisation_adapter(
        model_family="auto",
        model_path="models/FhSimEnv_PPO_policy.zip",
        env_name="auto",
    )
    assert isinstance(adapter, FhSimVisualisationAdapter)


def test_auto_detects_pysim_adapter_from_model_name():
    """
    PySim model names should select the PySim adapter automatically.
    """

    adapter = resolve_visualisation_adapter(
        model_family="auto",
        model_path="models/PySimEnv_PPO_policy.zip",
        env_name="auto",
    )
    assert isinstance(adapter, PySimVisualisationAdapter)


def test_explicit_environment_selects_matching_adapter():
    """
    A concrete framework environment should pick the owning adapter.
    """

    adapter = resolve_visualisation_adapter(
        model_family="auto",
        model_path="models/custom_policy.zip",
        env_name="FhSimEnv",
    )
    assert isinstance(adapter, FhSimVisualisationAdapter)


def test_fhsim_adapter_rejects_pysim_environment():
    """
    Conflicting family/environment combinations should fail loudly.
    """

    adapter = resolve_visualisation_adapter(
        model_family="fhsim",
        model_path="models/FhSimEnv_PPO_policy.zip",
        env_name="auto",
    )
    with pytest.raises(ValueError):
        adapter.resolve_environment_name("models/FhSimEnv_PPO_policy.zip", "PySimEnv")


def test_single_environment_adapter_resolves_auto_mode():
    """
    Adapters with one supported env should resolve "auto" themselves.
    """

    adapter = PySimVisualisationAdapter()
    assert adapter.resolve_environment_name("models/PySimEnv_PPO_policy.zip", "auto") == "PySimEnv"


def _use_config(monkeypatch, profile_name: str) -> dict:
    """
    Make the adapters read config.py with another profile applied; returns that config.
    """

    config = load_config_parameters()
    config["profile"] = profile_name
    apply_profile(ProfileRegistry.get(profile_name), config=config)
    monkeypatch.setattr(module, "get_config_parameters", lambda: config)
    return config


def test_pysim_adapter_builds_the_configured_environment(monkeypatch):
    """
    Ship, dynamics, start position, profile and time step are those fw.main uses.
    """

    config = _use_config(monkeypatch, "ugent_surrogate_profile")
    adapter = PySimVisualisationAdapter()
    env = adapter.build_environment("PySimEnv", max_steps=321)

    assert (env.ship_model, env.dynamics_model) == (ShipModel.TRIPOLI_38, Model.UGENT_SURROGATE)
    assert env.time_step == 2.0
    assert env.max_steps == 321
    np.testing.assert_allclose(env.initial_ship_pos, config["start_pos"])
    assert env.ship.specifications.max_rudder_angle == pytest.approx(np.radians(35.0))


def test_fhsim_adapter_builds_pysim_env_on_the_fh_bridge(monkeypatch):
    """
    The FH replay env gets its bridge (not the deprecated FhSimEnv class), which cleanup disposes.
    """

    class _Bridge:
        """
        FhSimBridge stand-in: calm exercise, no math model.
        """

        simulates_wind = simulates_current = random_wind = False

        def __init__(self, ship_model, fh_scenario, random_wind):
            """
            Keep the arguments.
            """

            self.ship_model, self.fh_scenario, self.disposed = ship_model, fh_scenario, 0

        def dispose(self):
            """
            Count the calls.
            """

            self.disposed += 1

    monkeypatch.setattr(env_factory, "FhSimBridge", _Bridge)
    _use_config(monkeypatch, "fh_simulator_profile")
    adapter = FhSimVisualisationAdapter()
    env = adapter.build_environment("FhSimEnv", max_steps=100)

    assert type(env) is PySimEnv
    assert env.dynamics_model == Model.FH_TABULAR
    assert env.fh_sim.ship_model == ShipModel.MYZAKO_37
    adapter.cleanup_environment(env)
    assert env.fh_sim.disposed == 1


def test_adapter_applies_the_profile_to_actions():
    """
    A fixed-thrust profile replaces the policy's thrust; without a profile nothing changes.
    """

    adapter = PySimVisualisationAdapter()
    action = np.array([0.2, -0.5], dtype=np.float32)
    np.testing.assert_allclose(adapter.adapt_action(action), action)
    adapter.profile = ProfileRegistry.get("tripoli_pysim_to_fhsim_transfer_profile")
    np.testing.assert_allclose(adapter.adapt_action(action), [0.2, 1.0])


@pytest.mark.parametrize("remaining, expected", [(0.2, 0.1), (0.08, 0.08), (0.01, 0.05), (-3.0, 0.05)])
def test_segment_duration_catches_up_without_jumping(remaining, expected):
    """
    Behind schedule a segment is shortened, but to no less than half its nominal duration.
    """

    assert _segment_duration(0.1, remaining) == pytest.approx(expected)


def test_motion_state_from_env_supports_flat_ship_position():
    """
    Adapter motion extraction should not require ship_pos[0].
    """

    adapter = PySimVisualisationAdapter()
    env = _framework_env(ship_pos=np.array([12.0, 34.0], dtype=np.float32))

    motion_state = adapter.motion_state_from_env(env, _bridge())

    expected_vx = 4.0 * np.cos(0.3) - 1.5 * np.sin(0.3)
    expected_vy = 4.0 * np.sin(0.3) + 1.5 * np.cos(0.3)
    np.testing.assert_allclose(
        motion_state,
        np.array(
            [
                112.0,
                -16.0,
                0.55,
                expected_vx + 1.0,
                expected_vy - 2.0,
                0.1,
            ],
            dtype=np.float64,
        ),
    )


def test_motion_state_from_env_supports_single_ship_attribute_layout():
    """
    Adapter extraction should support envs exposing phys_sim and ship.
    """

    adapter = PySimVisualisationAdapter()
    env = SimpleNamespace(
        ship_pos=np.array([12.0, 34.0], dtype=np.float32),
        phys_sim=SimpleNamespace(state=SimpleNamespace(heading=0.3, u=4.0, v=1.5, r=0.2)),
        performed_action=np.array([0.2, 0.6], dtype=np.float32),
        ship=SimpleNamespace(
            specifications=SimpleNamespace(
                max_rudder_angle=1.0,
                min_thrust=-1.0,
                max_thrust=1.0,
                surge_limits=(0.0, 5.0),
            )
        ),
    )

    motion_state = adapter.motion_state_from_env(env, _bridge())
    expected_vx = 4.0 * np.cos(0.3) - 1.5 * np.sin(0.3)
    expected_vy = 4.0 * np.sin(0.3) + 1.5 * np.cos(0.3)
    np.testing.assert_allclose(
        motion_state,
        np.array(
            [
                112.0,
                -16.0,
                0.55,
                expected_vx + 1.0,
                expected_vy - 2.0,
                0.1,
            ],
            dtype=np.float64,
        ),
    )

    specs = adapter.extract_ship_specifications(env)
    assert specs.max_rudder_angle == 1.0


def test_extract_actuator_state_supports_flat_action_vector():
    """
    Actuator extraction should not require performed_action[0].
    """

    adapter = PySimVisualisationAdapter()
    env = _framework_env(performed_action=np.array([0.15, -0.4], dtype=np.float32))

    actuator_state = adapter.extract_actuator_state(env)

    np.testing.assert_allclose(actuator_state, np.array([0.15, -0.4], dtype=np.float32))


def test_animate_state_returns_flat_action_vector_when_bridge_disconnects():
    """
    Disconnect-safe animation should still propagate the latest actuator state.
    """

    adapter = PySimVisualisationAdapter()
    env = _framework_env(performed_action=np.array([0.25, 0.75], dtype=np.float32))
    target_motion_state = np.array([1.0, 2.0, 0.3, 4.0, 5.0, 0.6], dtype=np.float64)

    motion_state, actuator_state = adapter.animate_state(
        env,
        _bridge(connected=False),
        target_motion_state=target_motion_state,
        previous_motion_state=None,
        total_duration=0.0,
        interpolation_steps=1,
        mirror_controls_in_ue5=False,
        animate_steering_in_ue5=False,
        animate_throttle_in_ue5=False,
        previous_actuator_state=None,
    )

    np.testing.assert_allclose(motion_state, target_motion_state)
    np.testing.assert_allclose(actuator_state, np.array([0.25, 0.75], dtype=np.float32))


def test_visual_update_interval_adapts_to_short_fast_replay_segments():
    """
    Fast replay should tighten pose-update cadence instead of snapping to 90 Hz.
    """

    interval = module._resolve_visual_update_interval(
        total_duration=0.02,
        interpolation_steps=20,
        min_render_hz=90.0,
    )

    assert interval == pytest.approx(1.0 / 240.0, abs=1e-9)


@pytest.mark.parametrize(
    (
        "mirror_controls_in_ue5",
        "animate_steering_in_ue5",
        "animate_throttle_in_ue5",
        "expected_throttle",
        "expected_brake",
    ),
    [
        (True, False, False, 0.8, 0.0),
        (False, True, False, 0.0, 1.0),
        (False, False, True, 0.8, 0.0),
    ],
)
def test_visual_replay_controls_hold_brake_during_pose_mirroring(
    mirror_controls_in_ue5: bool,
    animate_steering_in_ue5: bool,
    animate_throttle_in_ue5: bool,
    expected_throttle: float,
    expected_brake: float,
):
    """
    Replay controls release the brake and set the throttle from the framework speed.
    """

    adapter = PySimVisualisationAdapter()
    env = _framework_env()

    controls = module._build_visual_controls(
        adapter=adapter,
        env=env,
        bridge=_bridge(),
        actuator_state=np.array([0.25, 0.5], dtype=np.float32),
        mirror_controls_in_ue5=mirror_controls_in_ue5,
        animate_steering_in_ue5=animate_steering_in_ue5,
        animate_throttle_in_ue5=animate_throttle_in_ue5,
        steering_visual_gain=0.35,
        throttle_visual_gain=1.0,
    )

    assert controls is not None
    assert controls.brake == pytest.approx(expected_brake)
    assert controls.throttle == pytest.approx(expected_throttle)


def test_visual_replay_controls_apply_throttle_gain_to_mirrored_controls():
    """
    Mirrored replay throttle should scale from framework speed, not raw thrust.
    """

    adapter = PySimVisualisationAdapter()
    env = _framework_env()

    controls = module._build_visual_controls(
        adapter=adapter,
        env=env,
        bridge=_bridge(),
        actuator_state=np.array([0.25, 0.5], dtype=np.float32),
        mirror_controls_in_ue5=True,
        animate_steering_in_ue5=False,
        animate_throttle_in_ue5=False,
        steering_visual_gain=0.35,
        throttle_visual_gain=0.5,
    )

    assert controls is not None
    assert controls.brake == pytest.approx(0.0)
    assert controls.throttle == pytest.approx(0.4)


def test_replay_follows_ue5_height_and_roll_within_a_segment():
    """
    Every pose of one segment reads UE5's height, roll and pitch anew, so the ship
    keeps moving on UE5's water.
    """

    from airsim.communication.airsim_bridge import AirSimBridge, _quaternion_from_euler

    class _BobbingClient:
        """
        UE5 client whose ship height changes at every read.
        """

        def __init__(self):
            """
            No reads yet.
            """

            self.reads, self.heights = 0, []

        def simGetVehiclePose(self):
            """
            Pose with a new height.
            """

            self.reads += 1
            x, y, z, w = _quaternion_from_euler(0.01 * self.reads, 0.0, 0.0)
            return SimpleNamespace(position=SimpleNamespace(z_val=float(self.reads)),
                                   orientation=SimpleNamespace(x_val=x, y_val=y, z_val=z, w_val=w))

        def simSetVehiclePose(self, pose, ignore_collision=True):
            """
            Record the height set.
            """

            self.heights.append(pose[0][2])

    client = _BobbingClient()
    bridge = SimpleNamespace(
        is_connected=True, render_z=0.0, _client=client, _ensure_connected=lambda: True,
        _airsim=SimpleNamespace(Vector3r=lambda *v: v, Quaternionr=lambda *q: q, Pose=lambda p, q: (p, q)),
    )
    bridge.set_pose = lambda *args, **kwargs: AirSimBridge.set_pose(bridge, *args, **kwargs)
    module._animate_framework_state(
        SimpleNamespace(extract_actuator_state=lambda env: None), None, bridge,
        target_motion_state=np.array([8.0, 0.0, 0.0, 4.0, 0.0, 0.0]),
        previous_motion_state=np.zeros(6),
        total_duration=0.1, interpolation_steps=8, animate_steering_in_ue5=False,
    )
    assert len(client.heights) > 2
    assert client.heights == sorted(set(client.heights))


def test_replay_loop_keeps_its_schedule_and_adapts_the_actions(monkeypatch, tmp_path):
    """
    The loop passes the policy's action through adapt_action, plays a step in its
    remaining time (at least half of it) when it lags, and drops a backlog of over 1 s
    instead of rushing through it.
    """

    import airsim.inference.run_visualise_models as runner
    from unittest.mock import MagicMock

    clock, durations, actions = [0.0], [], []
    slow_steps = {3: 0.06, 6: 5.0}   # policy delay [s] per step; a step lasts 0.1 s

    class _Env:
        """
        Environment that only counts its steps.
        """

        time_step = 2.0
        action_space = SimpleNamespace(shape=(2,))
        ship_model = dynamics_model = None

        def reset(self):
            """
            First observation.
            """

            return np.zeros(3, dtype=np.float32), {}

        def step(self, action):
            """
            Record the action; done after 60 steps.
            """

            actions.append(np.array(action))
            return np.zeros(3, dtype=np.float32), 0.0, len(actions) == 60, False, {}

    def _predict(obs, deterministic=True):
        """
        Zero action, with the delays above.
        """

        clock[0] += slow_steps.get(len(actions) + 1, 0.0)
        return np.zeros(2, dtype=np.float32), None, None

    def _animate(env, bridge, **kwargs):
        """
        Take the time asked for.
        """

        if actions:
            durations.append(kwargs["total_duration"])
        clock[0] += kwargs["total_duration"]
        return np.zeros(6), None

    adapter = SimpleNamespace(
        family="pysim", model_origin="pysim", cleanup_environment=lambda env: None, animate_state=_animate,
        extract_pose=lambda env: (0.0, 0.0, 0.0), extract_velocity=lambda env: (0.0, 0.0, 0.0),
        adapt_action=lambda action: action + 0.25,
    )
    exporter = MagicMock(export_dir=tmp_path, bridge_log_path=tmp_path / "b.csv", telemetry_path=tmp_path / "s.csv")
    exporter.__enter__.return_value = exporter
    replay = runner.VisualiseModelsRunner(adapter)
    monkeypatch.setattr(runner, "time", SimpleNamespace(
        perf_counter=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s)))
    monkeypatch.setattr(runner, "AirSimBridge", lambda config: MagicMock(is_connected=True))
    monkeypatch.setattr(runner, "AirSimSessionExporter", lambda **kwargs: exporter)
    for name in ("build_run_summary_from_csv", "render_side_by_side_trajectory_plot",
                 "build_framework_visualisation_row", "format_performance_summary", "_prepare_policy_for_env"):
        monkeypatch.setattr(runner, name, MagicMock())
    monkeypatch.setattr(replay, "_resolve_environment_name", lambda *args: "PySimEnv")
    monkeypatch.setattr(replay, "_load_policy", lambda *args, **kwargs: SimpleNamespace(predict=_predict))
    monkeypatch.setattr(replay, "_build_environment", lambda *args, **kwargs: _Env())
    monkeypatch.setattr(replay, "_motion_state_from_env", lambda *args: np.zeros(6))
    replay.run("models/some_policy.zip", simulation_speed=20.0, draw_ship_trail_in_ue5=False)

    assert np.allclose(actions, 0.25)
    assert np.allclose(durations[:5], [0.1, 0.1, 0.05, 0.09, 0.1])   # step 3 lags 0.06 s, caught up in 2 steps
    assert min(durations) == pytest.approx(0.05)
    # Of the 5 s stall only 1 s is caught up (20 steps at double speed), then the pace is normal again.
    assert durations[-1] == pytest.approx(0.1)
