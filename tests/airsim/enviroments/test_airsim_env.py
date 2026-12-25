"""
Tests for AirSimEnv (with a fake AirSim bridge).
"""

from __future__ import annotations

import pytest
import numpy as np

from types import SimpleNamespace
from airsim.communication.coord_transform import CoordTransform


class _FakeCarControls:
    """
    Tiny stand-in for cosysairsim.CarControls.
    """

    def __init__(self) -> None:
        """
        Initialize neutral control values.
        """

        self.steering = 0.0
        self.throttle = 0.0
        self.brake = 0.0
        self.is_manual_gear = False
        self.manual_gear = 0
        self.gear_immediate = False


class _FakeQuaternion:
    """
    Small quaternion helper storing a planar yaw rotation.
    """

    def __init__(self, yaw: float) -> None:
        """
        Build a zero-roll, zero-pitch quaternion from yaw.
        """

        self.w_val = float(np.cos(yaw / 2.0))
        self.x_val = 0.0
        self.y_val = 0.0
        self.z_val = float(np.sin(yaw / 2.0))


class _FakeBridge:
    """
    Small AirSim bridge double for deterministic env tests.
    """

    def __init__(self, config) -> None:
        """
        Store a couple of runtime fields used by AirSimEnv.
        """

        self.config = config
        self.is_connected = True
        self.airsim = SimpleNamespace(CarControls=_FakeCarControls)
        self.client = object()
        self.coord_transform = None
        self.render_z = 0.0
        self.simulation_speed = 1.0
        self.paused = False
        self.current_controls = None
        self.collision = False
        self.x = 0.0
        self.y = 0.0
        self.pose_x = 0.0
        self.pose_y = 0.0
        self.yaw = 0.0
        self.ang_vel_z = 0.0
        self.speed = 0.0
        self.timestamp = 0
        self.last_continue_mode = None
        self.last_continue_value = None
        self.pose_updates_state = True
        self.pause_after_advance = True
        self.freeze_progress = False
        self.fail_state_reads = False
        self.fail_pose_reads = False
        self.fail_collision_reads = False
        self.reconnect_calls = 0
        self.can_reconnect = True
        self.reset_calls = 0
        self.load_world_save_calls = 0

    def reconnect(self) -> bool:
        """
        Renew the fake connection.
        """

        self.reconnect_calls += 1
        self.is_connected = self.can_reconnect
        return self.is_connected

    def load_world_save(self, save_slot: str) -> None:
        """
        Record the active save slot.
        """

        self.save_slot = save_slot
        self.load_world_save_calls += 1

    def set_simulation_speed(self, simulation_speed: float) -> None:
        """
        Record the requested simulation speed.
        """

        self.simulation_speed = float(simulation_speed)

    def set_rendering_enabled(self, is_enabled: bool, force: bool = False) -> bool:
        """
        Store the requested render state.
        """

        self.rendering_enabled = bool(is_enabled)
        return True

    def set_pause(self, is_paused: bool) -> None:
        """
        Toggle the fake paused state.
        """

        self.paused = bool(is_paused)

    def is_paused(self) -> bool:
        """
        Return the fake paused state.
        """

        return self.paused

    def continue_for_time(self, seconds: float) -> None:
        """
        Advance the fake vehicle for one sim-time step.
        """

        self.last_continue_mode = "time"
        self.last_continue_value = float(seconds)
        self._advance()

    def continue_for_frames(self, frames: int) -> None:
        """
        Advance the fake vehicle for one frame step.
        """

        self.last_continue_mode = "frames"
        self.last_continue_value = int(frames)
        self._advance()

    def _advance(self) -> None:
        """
        Move the fake vehicle forward based on throttle and steering.
        """

        if self.freeze_progress:
            self.paused = bool(self.pause_after_advance)
            return
        throttle = float(getattr(self.current_controls, "throttle", 0.0))
        steering = float(getattr(self.current_controls, "steering", 0.0))
        self.ang_vel_z = steering * 0.15
        self.yaw += self.ang_vel_z
        self.speed = throttle * 6.0
        self.pose_x += throttle * 120.0
        self.pose_y += 0.0
        self.x = self.pose_x
        self.y = self.pose_y
        self.timestamp += 1
        self.paused = bool(self.pause_after_advance)

    def set_controls(self, controls) -> None:
        """
        Store the latest control object.
        """

        self.current_controls = controls

    def get_state(self) -> dict:
        """
        Return a telemetry payload matching AirSimBridge.get_state().
        """

        if self.fail_state_reads:
            return {
                "state_read_failed": True,
                "error": "synthetic read failure",
            }
        return {
            "pos_x": self.x,
            "pos_y": self.y,
            "speed": self.speed,
            "yaw": self.yaw,
            "ang_vel_z": self.ang_vel_z,
            "timestamp": self.timestamp,
        }

    def get_collision_info(self):
        """
        Return a minimal collision-info payload.
        """

        if self.fail_collision_reads:
            raise RuntimeError("synthetic collision read failure")
        return SimpleNamespace(has_collided=self.collision)

    def get_vehicle_pose(self):
        """
        Return a minimal pose object with position and orientation.
        """

        if self.fail_pose_reads:
            raise RuntimeError("synthetic pose failure")
        return SimpleNamespace(
            position=SimpleNamespace(
                x_val=self.pose_x,
                y_val=self.pose_y,
                z_val=self.render_z,
            ),
            orientation=_FakeQuaternion(self.yaw),
        )

    def set_pose(
        self,
        x: float,
        y: float,
        z: float,
        yaw: float,
        preserve_current_z: bool = False,
        preserve_roll_pitch: bool = False,
    ) -> None:
        """
        Teleport the fake vehicle.
        """

        self.pose_x = float(x)
        self.pose_y = float(y)
        if self.pose_updates_state:
            self.x = self.pose_x
            self.y = self.pose_y
        self.render_z = float(z)
        self.yaw = float(yaw)

    def reset(self) -> None:
        """
        Reset the fake vehicle timing state.
        """

        self.reset_calls += 1
        self.speed = 0.0
        self.ang_vel_z = 0.0
        self.paused = True

    def disconnect(self) -> None:
        """
        Mark the bridge as disconnected.
        """

        self.is_connected = False


def _patch_env_dependencies(monkeypatch) -> None:
    """
    Install the fake bridge and simple route assets for AirSimEnv tests.
    """

    import airsim.environments.airsim_env as airsim_env_module

    identity_transform = CoordTransform(
        {
            "scale": 1.0,
            "rotation": 0.0,
            "framework_origin": [0.0, 0.0],
            "airsim_origin": [0.0, 0.0],
        }
    )
    route = np.array([[0.0, 0.0], [250.0, 0.0], [500.0, 0.0]], dtype=np.float32)
    outline = np.array(
        [[-50.0, -50.0], [250.0, -50.0], [250.0, 50.0], [-50.0, 50.0]],
        dtype=np.float32,
    )

    monkeypatch.setattr(airsim_env_module, "AirSimBridge", _FakeBridge)
    monkeypatch.setattr(airsim_env_module, "_CONNECTION_RETRY_WAITS_S", (0.0,) * 4)
    monkeypatch.setattr(
        airsim_env_module,
        "load_saved_calibration_reference",
        lambda *args, **kwargs: (identity_transform, {}),
    )
    monkeypatch.setattr(
        airsim_env_module.AirSimEnv,
        "_load_route_points",
        lambda self, target_pos=None: route.copy(),
    )
    monkeypatch.setattr(
        airsim_env_module.AirSimEnv,
        "_load_outline_points",
        lambda self, path: outline.copy(),
    )


def test_reset_returns_valid_ppo_observation(monkeypatch):
    """
    AirSimEnv should expose a fixed PPO-friendly observation space.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        use_pause_stepping=True,
        use_sim_time_stepping=True,
    )
    obs, info = env.reset()

    assert env.action_space.shape == (2,)
    assert env.observation_space.shape == (18,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert info["outcome"] == "reset"
    assert info["mdp_step_seconds"] == 0.1
    assert info["guidance_assist_enabled"] is False
    assert info["control_interface"] == "car_physics"
    assert info["observation_profile"] == "ppo_route_relative_car"
    assert env.checkpoint_index == 1

    env.close()


def test_step_advances_route_with_pause_stepping(monkeypatch):
    """
    A normal step should move the ship forward and keep PPO outputs usable.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        use_pause_stepping=True,
        use_sim_time_stepping=True,
        sim_time_per_action=0.2,
    )
    env.reset()

    obs, reward, terminated, truncated, info = env.step(
        np.array([0.0, 1.0], dtype=np.float32)
    )

    assert not terminated
    assert not truncated
    assert env.ship_pos[0] > 0.0
    assert env.last_controls["throttle"] > 0.0
    assert env.bridge.last_continue_mode == "time"
    assert env.bridge.last_continue_value == 0.2
    assert env.observation_space.contains(obs)
    assert -1.0 <= reward <= 1.0
    assert info["checkpoint_index"] >= 1
    assert "cross_track_error_delta" in info
    assert "yaw_rate" in info
    assert info["state_update_reliable"] is True
    assert info["repeated_state_count"] == 0
    assert info["reward"] == pytest.approx(reward)
    assert info["raw_reward"] != pytest.approx(reward)

    env.close()


def test_step_accepts_progress_when_pause_flag_does_not_return(monkeypatch):
    """
    Paused sim-time stepping should still succeed when telemetry advances but simIsPause stays false.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        use_pause_stepping=True,
        use_sim_time_stepping=True,
        physics_update_timeout=0.05,
        state_poll_interval=0.001,
    )
    env.reset()
    env.bridge.pause_after_advance = False

    obs, reward, terminated, truncated, info = env.step(
        np.array([0.0, 1.0], dtype=np.float32)
    )

    assert env.observation_space.contains(obs)
    assert reward != 0.0
    assert terminated is False
    assert truncated is False
    assert info["pause_timeout"] is False

    env.close()


def test_steering_dynamics_rate_limit_blocks_snap_reversal(monkeypatch):
    """
    Steering dynamics should bound abrupt left-right rudder reversals.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        use_pause_stepping=True,
        use_sim_time_stepping=True,
        sim_time_per_action=0.1,
        steering_smoothing_alpha=1.0,
        max_steering_rate_per_second=2.0,
    )
    env.reset()

    first = env._compose_effective_action(np.array([1.0, 1.0], dtype=np.float32))
    env.performed_action = first.copy()
    second = env._compose_effective_action(np.array([-1.0, 1.0], dtype=np.float32))

    assert first[0] == pytest.approx(0.2)
    assert second[0] == pytest.approx(0.0, abs=1e-6)
    assert first[1] == pytest.approx(1.0)
    assert second[1] == pytest.approx(1.0)
    assert env.last_steering_rate_limited is True

    env.close()


def test_step_reaches_target_and_terminates(monkeypatch):
    """
    AirSimEnv should terminate successfully when the route target is reached.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        max_throttle=1.0,
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        use_pause_stepping=True,
        use_sim_time_stepping=True,
    )
    env.reset()

    for _ in range(4):
        _, reward, terminated, truncated, info = env.step(
            np.array([0.0, 1.0], dtype=np.float32)
        )
        if terminated:
            break

    assert terminated is True
    assert truncated is False
    assert reward > 0.0
    assert info["outcome"] == "success"

    env.close()


def test_default_rewind_reset_does_not_call_bridge_reset(monkeypatch):
    """
    The default reset mode should rewind by pose without the heavier bridge reset.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        reset_mode="rewind_pose",
        use_sim_time_stepping=True,
    )

    env.reset()
    env.reset()

    assert env.bridge.reset_calls == 0

    env.close()


def test_step_times_out_when_pause_mode_reports_no_progress(monkeypatch):
    """
    Paused stepping should truncate when physics never advances.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        use_pause_stepping=True,
        use_sim_time_stepping=True,
        physics_update_timeout=0.02,
        state_poll_interval=0.001,
    )
    env.reset()
    env.bridge.freeze_progress = True

    obs, reward, terminated, truncated, info = env.step(
        np.array([0.0, 1.0], dtype=np.float32)
    )

    assert env.observation_space.contains(obs)
    assert terminated is False
    assert truncated is True
    assert reward < 0.0
    assert info["pause_timeout"] is True

    env.close()


def test_step_truncates_when_no_valid_state_snapshot_is_available(monkeypatch):
    """
    A failed AirSim state read should truncate instead of using fake zero telemetry.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        use_pause_stepping=True,
        use_sim_time_stepping=True,
    )
    env.reset()
    env.bridge.fail_state_reads = True
    env.bridge.fail_pose_reads = True

    obs, reward, terminated, truncated, info = env.step(
        np.array([0.0, 1.0], dtype=np.float32)
    )

    assert env.observation_space.contains(obs)
    assert terminated is False
    assert truncated is True
    assert reward < 0.0
    assert info["outcome"] == "state_unavailable"
    assert info["state_update_reliable"] is False

    env.close()


def test_reset_raises_when_post_teleport_state_never_becomes_reliable(monkeypatch):
    """
    Reset should fail fast when AirSim cannot provide a valid initial state.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        use_pause_stepping=True,
        use_sim_time_stepping=True,
    )
    env.bridge.fail_state_reads = True
    env.bridge.fail_pose_reads = True
    monkeypatch.setattr("airsim.environments.airsim_env._RESET_SETTLE_TIMEOUT_S", 0.05)

    with pytest.raises(RuntimeError, match="5 times in a row.*(initial simulator state|post-teleport state)"):
        env.reset()
    assert env.bridge.reconnect_calls == 4

    env.close()


def test_step_truncates_when_collision_info_cannot_be_read(monkeypatch):
    """
    Collision read failures should truncate instead of pretending there was no collision.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        training_mode=False,
    )
    env.reset()
    env.bridge.fail_collision_reads = True

    obs, reward, terminated, truncated, info = env.step(
        np.array([0.0, 1.0], dtype=np.float32)
    )

    assert env.observation_space.contains(obs)
    assert terminated is False
    assert truncated is True
    assert reward < 0.0
    assert info["outcome"] == "collision_unavailable"

    env.close()


def test_training_mode_does_not_reload_world_on_start(monkeypatch):
    """
    Training should default to in-session startup without simRequestLoad().
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        training_mode=True,
        save_slot="slot_two",
        use_sim_time_stepping=True,
    )

    env.reset()

    assert env.bridge.load_world_save_calls == 0

    env.close()


def test_visual_mode_still_loads_world_on_start(monkeypatch):
    """
    Non-training AirSimEnv instances should still load the configured save slot.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        training_mode=False,
        save_slot="slot_two",
        use_pause_stepping=False,
    )

    env.reset()

    assert env.bridge.load_world_save_calls == 1

    env.close()


def test_training_mode_captures_live_startup_pose_without_world_reload(monkeypatch):
    """
    Training should adopt the live simulator spawn pose as the reset anchor.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        training_mode=True,
        load_world_on_start=False,
        capture_live_start_pose=True,
        use_sim_time_stepping=True,
    )
    env.bridge.pose_x = 15.0
    env.bridge.pose_y = -25.0
    env.bridge.render_z = -2.0
    env.bridge.yaw = 0.35

    obs, info = env.reset()

    assert env.observation_space.contains(obs)
    assert info["outcome"] == "reset"
    assert env.bridge.load_world_save_calls == 0
    assert env._captured_startup_pose_airsim is not None
    assert np.allclose(env.initial_ship_pos, np.array([15.0, -25.0], dtype=np.float32))
    assert np.allclose(env.ship_pos, np.array([15.0, -25.0], dtype=np.float32))
    assert env.ship_heading == pytest.approx(0.35)
    assert env.bridge.pose_x == pytest.approx(15.0)
    assert env.bridge.pose_y == pytest.approx(-25.0)

    env.close()


def test_training_mode_loads_world_once_then_respawns_from_captured_anchor(monkeypatch):
    """
    Training can one-shot load a save slot, capture that pose, and reuse it on later resets.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        training_mode=True,
        save_slot="simulator_1",
        load_world_on_start=True,
        capture_live_start_pose=True,
        use_sim_time_stepping=True,
    )
    env.bridge.pose_x = 30.0
    env.bridge.pose_y = -45.0
    env.bridge.render_z = 2.0
    env.bridge.yaw = 0.4

    obs, info = env.reset()
    events = env.drain_run_events()
    event_types = [event["event_type"] for event in events]

    assert env.observation_space.contains(obs)
    assert info["outcome"] == "reset"
    assert env.bridge.load_world_save_calls == 1
    assert env._captured_startup_pose_airsim is not None
    assert np.allclose(env.initial_ship_pos, np.array([30.0, -45.0], dtype=np.float32))
    assert "world_loaded" in event_types
    assert "startup_anchor_captured" in event_types

    env.bridge.pose_x = 999.0
    env.bridge.pose_y = 999.0
    env.reset()

    assert env.bridge.load_world_save_calls == 1
    assert np.allclose(env.ship_pos, np.array([30.0, -45.0], dtype=np.float32))

    env.close()


def test_training_run_events_include_startup_and_respawn(monkeypatch):
    """
    AirSimEnv should expose queued startup and respawn diagnostics for PPO logging.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        training_mode=True,
        load_world_on_start=False,
        capture_live_start_pose=True,
        use_sim_time_stepping=True,
    )
    env.bridge.pose_x = 12.0
    env.bridge.pose_y = -8.0
    env.bridge.render_z = -1.5
    env.bridge.yaw = 0.2

    env.reset()
    events = env.drain_run_events()
    event_types = [event["event_type"] for event in events]

    assert "startup_anchor_captured" in event_types
    assert "world_prepared" in event_types
    assert "respawn" in event_types
    assert env.drain_run_events() == []

    env.close()


def test_training_run_events_include_checkpoint_and_episode_end(monkeypatch):
    """
    Checkpoint crossings and episode outcomes should be exposed in the run-event buffer.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        max_throttle=1.0,
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        use_pause_stepping=True,
        use_sim_time_stepping=True,
    )
    env.reset()
    env.drain_run_events()

    for _ in range(4):
        _, _, terminated, _, _ = env.step(np.array([0.0, 1.0], dtype=np.float32))
        if terminated:
            break
    events = env.drain_run_events()
    event_types = [event["event_type"] for event in events]

    assert "checkpoint_passed" in event_types
    assert "episode_finished" in event_types

    env.close()


def test_bridge_reset_mode_invokes_bridge_reset(monkeypatch):
    """
    Optional bridge-reset mode should still be available for heavier rewinds.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        reset_mode="bridge_reset",
        use_sim_time_stepping=True,
    )

    env.reset()
    env.step(np.array([0.0, 0.0], dtype=np.float32))
    env.reset()

    assert env.bridge.reset_calls == 2

    env.close()


def test_reward_normalization_can_be_disabled(monkeypatch):
    """
    Callers should be able to inspect the raw shaped reward directly.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        normalize_reward=False,
        use_pause_stepping=True,
        use_sim_time_stepping=True,
    )
    env.reset()

    _, reward, _, _, info = env.step(np.array([0.0, 1.0], dtype=np.float32))

    assert reward == pytest.approx(info["raw_reward"])
    assert info["reward"] == pytest.approx(info["raw_reward"])

    env.close()


def test_reward_penalizes_wide_fast_checkpoint_farming(monkeypatch):
    """
    Wide, fast, worsening tracking should score worse than centered tracking.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        normalize_reward=False,
        use_pause_stepping=True,
        use_sim_time_stepping=True,
    )
    env.reset()
    env._route_progress_m = 120.0
    env.performed_action = np.array([0.0, 1.0], dtype=np.float32)
    env.previous_action = np.array([0.0, 1.0], dtype=np.float32)
    env.last_policy_action = np.array([0.0, 1.0], dtype=np.float32)

    env.ship_speed = 5.6
    env.ship_yaw_rate = 0.0
    env.heading_error = np.deg2rad(4.0)
    env.cross_error = 18.0
    prev_centered = {"cross_track_error": 16.0, "route_progress_m": 118.0}
    curr_centered = {"cross_track_error": 18.0, "route_progress_m": 120.0}
    centered_reward = env.calculate_reward(
        previous_state=prev_centered,
        current_state=curr_centered,
        checkpoint_reward=8.0,
    )

    prev_wide = {"cross_track_error": 140.0, "route_progress_m": 118.0}
    curr_wide = {"cross_track_error": 180.0, "route_progress_m": 120.0}
    wide_reward = env.calculate_reward(
        previous_state=prev_wide,
        current_state=curr_wide,
        checkpoint_reward=8.0,
    )

    assert centered_reward > wide_reward

    env.close()


def _place(env, x: float, y: float, yaw: float = 0.0) -> None:
    """
    Put the fake ship somewhere; the next step moves it on from there.
    """

    env.bridge.x, env.bridge.y, env.bridge.yaw = x, y, yaw
    env.bridge.pose_x, env.bridge.pose_y = x, y


@pytest.mark.parametrize("side", (1.0, -1.0))
@pytest.mark.parametrize("episode", (1, 2000))
@pytest.mark.parametrize("x", (10.0, 200.0, 300.0))
def test_the_episode_ends_90_m_off_the_route(monkeypatch, side, episode, x):
    """
    On both sides, in every episode and at any distance to the next checkpoint.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(normalize_reward=True)
    env.reset()
    env._episode_index = episode
    env.step_count = 20
    monkeypatch.setattr(env.bridge, "continue_for_time", lambda seconds: setattr(
        env.bridge, "timestamp", env.bridge.timestamp + int(seconds * 1e9)))
    _place(env, x, side * 88.0)
    _, _, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert not terminated and not truncated
    _place(env, x, side * 92.0)
    _, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert terminated and not truncated
    assert info["outcome"] == "offtrack" and reward <= -0.8


def test_calculate_reward_offtrack_penalty_is_shaped(monkeypatch):
    """
    Off-track reward should remain strongly negative without hard clipping to -1.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        normalize_reward=True,
        reward_normalization_scale=5.0,
        use_pause_stepping=True,
        use_sim_time_stepping=True,
    )
    env.reset()
    env.step_count = 20

    previous_state = {"cross_track_error": 20.0, "route_progress_m": 100.0}
    current_state = {"cross_track_error": 220.0, "route_progress_m": 101.0}

    raw_reward, offtrack = env.calculate_reward(
        previous_state=previous_state,
        current_state=current_state,
        checkpoint_reward=0.0,
    )

    assert offtrack is True
    assert raw_reward <= -3.0
    assert -1.0 < env._normalize_reward(raw_reward) < -0.5

    env.close()


def test_step_terminates_on_collision(monkeypatch):
    """
    Collisions should terminate the episode with collision metadata.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        training_mode=False,
    )
    env.reset()
    env.bridge.collision = True

    _, reward, terminated, truncated, info = env.step(
        np.array([0.0, 1.0], dtype=np.float32)
    )

    assert terminated is True
    assert truncated is False
    assert reward < 0.0
    assert info["outcome"] == "collision"

    env.close()


def test_reset_prefers_vehicle_pose_when_car_state_lags(monkeypatch):
    """
    Reset should succeed even when CarState still reports the old spawn pose.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    env = AirSimEnv(
        ship_pos=[0.0, 0.0],
        target_pos=[500.0, 0.0],
        use_pause_stepping=True,
        use_sim_time_stepping=True,
    )
    env.bridge.x = 4000.0
    env.bridge.y = -2500.0
    env.bridge.pose_updates_state = False

    obs, info = env.reset()

    assert env.observation_space.contains(obs)
    assert info["outcome"] == "reset"
    assert np.linalg.norm(env.ship_pos - np.array([0.0, 0.0], dtype=np.float32)) < 1e-3
    assert abs(env.cross_error) < 1e-3

    env.close()


def test_training_mode_rejects_pause_frame_stepping(monkeypatch):
    """
    Training should use an explicit sim-time RL step, not ambiguous frame stepping.
    """

    _patch_env_dependencies(monkeypatch)
    from airsim.environments.airsim_env import AirSimEnv

    with pytest.raises(ValueError, match="use_sim_time_stepping=True"):
        AirSimEnv(
            ship_pos=[0.0, 0.0],
            target_pos=[500.0, 0.0],
            training_mode=True,
            use_pause_stepping=True,
            use_sim_time_stepping=False,
        )


def _stepping_env(**kwargs):
    """
    Training env with timed pause stepping on the fake bridge.
    """

    from airsim.environments.airsim_env import AirSimEnv

    return AirSimEnv(ship_pos=[0.0, 0.0], target_pos=[500.0, 0.0], use_pause_stepping=True,
                     use_sim_time_stepping=True, physics_update_timeout=0.05, **kwargs)


def test_training_refuses_a_ue5_whose_timed_steps_never_end(monkeypatch):
    """
    No re-pause and a stuck clock: a step has no duration, so the first reset raises.
    """

    import airsim.environments.airsim_env as module

    _patch_env_dependencies(monkeypatch)
    monkeypatch.setattr(module, "_STEPPING_CHECK_TIMEOUT_S", 0.02)
    env = _stepping_env()
    env.bridge.freeze_progress = True
    env.bridge.pause_after_advance = False
    with pytest.raises(RuntimeError, match="clock is stuck"):
        env.reset()


def test_step_at_rest_completes_on_the_pause_when_the_clock_is_stuck(monkeypatch):
    """
    UE5 pauses again but its timestamp is constant: a ship at rest is not a timeout.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env()
    env.bridge.freeze_progress = True
    env.reset()
    _, _, _, truncated, info = env.step(np.array([0.0, -1.0], dtype=np.float32))
    assert info["pause_timeout"] is False
    assert not truncated


def test_step_waits_until_ue5_pauses_again(monkeypatch):
    """
    A changed state alone does not end a step: UE5 may still be in the middle of it.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env()
    env.reset()
    answers = iter([False, False, True])
    polls = []
    monkeypatch.setattr(env.bridge, "is_paused", lambda: polls.append(1) or next(answers))
    env.step(np.array([0.0, 1.0], dtype=np.float32))
    assert len(polls) == 3


def test_training_writes_the_episode_log(monkeypatch, tmp_path):
    """
    episode_log_path holds each episode's last step, readable by analyze_training_log;
    outside training nothing is written.
    """

    from airsim.train.training_log_analysis import analyze_training_log

    _patch_env_dependencies(monkeypatch)
    path = tmp_path / "logs" / "episodes.csv"
    env = _stepping_env(episode_log_path=str(path), max_steps=2)
    for _ in range(2):
        env.reset()
        while not any(env.step(np.array([0.0, -0.9], dtype=np.float32))[2:4]):
            pass
    env.close()
    summary = analyze_training_log(path)
    assert (summary.episode_count, summary.total_rows) == (2, 2)

    other = tmp_path / "other.csv"
    env = _stepping_env(episode_log_path=str(other), max_steps=1, training_mode=False)
    env.reset()
    env.step(np.array([0.0, 1.0], dtype=np.float32))
    env.close()
    assert not other.exists()


def _run_with_a_real_time_clock(env, monkeypatch, pauses_again: bool = True) -> dict[str, float]:
    """
    Give the env's fake bridge a clock that runs in (fake) real time x simulation speed.
    Returns the mutable state: "wall" and "ue5" time [s].
    """

    import airsim.environments.airsim_env as module

    state = {"wall": 0.0, "ue5": 0.0, "end": float("inf")}
    bridge = env.bridge

    def _sleep(seconds: float) -> None:
        """
        Advance real time, and UE5's unless it is paused.
        """

        state["wall"] += seconds
        if not bridge.paused:
            state["ue5"] += seconds * env.simulation_speed
            if pauses_again and state["ue5"] >= state["end"]:
                bridge.paused = True
        bridge.timestamp = int(state["ue5"] * 1e9)

    def _continue_for_time(seconds: float) -> None:
        """
        Run on until the requested duration has passed.
        """

        state["end"] = state["ue5"] + seconds
        bridge.paused = False

    monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter=lambda: state["wall"], sleep=_sleep))
    monkeypatch.setattr(bridge, "continue_for_time", _continue_for_time)
    return state


@pytest.mark.parametrize("speed", [1.0, 1.5, 10.0])
def test_a_timed_step_lasts_its_full_duration_at_every_speed(monkeypatch, speed):
    """
    2.0 s steps also last 2.0 s when that takes longer than physics_update_timeout.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(sim_time_per_action=2.0, simulation_speed=speed)
    state = _run_with_a_real_time_clock(env, monkeypatch)
    env.reset()
    before = state["ue5"]
    _, _, _, _, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert state["ue5"] - before == pytest.approx(2.0, abs=0.01 * speed)
    assert info["pause_timeout"] is False


def test_a_ue5_that_never_pauses_is_refused_and_reported(monkeypatch, caplog):
    """
    If UE5 runs on although its clock runs, the first reset raises; a later step that
    does not end in time is reported.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(sim_time_per_action=2.0, simulation_speed=10.0)
    _run_with_a_real_time_clock(env, monkeypatch, pauses_again=False)
    with pytest.raises(RuntimeError, match="did not pause again"):
        env.reset()
    env._stepping_checked = True
    env.reset()
    env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert "duration is not exact" in caplog.text


def test_policy_file_holds_the_settings_it_was_trained_with(monkeypatch, tmp_path):
    """
    The env offers the settings inference needs, and they survive saving and loading;
    a file without them loads with None.
    """

    from fw.policies.ppo_policy import PPOPolicy
    from airsim.train.train_airsim import policy_env_settings

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(sim_time_per_action=0.7, steering_smoothing_alpha=0.2)
    assert set(env.policy_settings) == set(policy_env_settings({}))
    policy = PPOPolicy(4, 2)
    policy.save(str(tmp_path / "old"))
    policy.env_settings = env.policy_settings
    policy.save(str(tmp_path / "new"))
    assert PPOPolicy.load(str(tmp_path / "old")).env_settings is None
    loaded = PPOPolicy.load(str(tmp_path / "new")).env_settings
    assert (loaded["time_step"], loaded["steering_smoothing_alpha"]) == (0.7, 0.2)


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_offtrack_rate_counts_both_sides(tmp_path, side):
    """
    The cross-track error in the log is signed.
    """

    from airsim.train.training_log_analysis import analyze_training_log

    path = tmp_path / "log.csv"
    path.write_text(f"episode,step,checkpoint_index,cross_track_error,speed\n1,1,0,{100 * side},5.0\n",
                    encoding="utf-8")
    assert analyze_training_log(path).high_speed_offtrack_ratio == 1.0


def _sailing_bridge(env, monkeypatch) -> dict:
    """
    Let the env's fake bridge sail as the measured UE5 ship: it keeps its velocity in the
    world frame over a teleport, sideways drift and turns die out in a few seconds, and it
    slows down only by drag. Returns its state (surge, sway [m/s], yaw rate [rad/s]).
    """

    bridge, state = env.bridge, {"u": 0.0, "v": 0.0, "r": 0.0, "time": 0.0, "poses": []}
    set_pose, get_state = bridge.set_pose, bridge.get_state

    def _advance(seconds: float) -> None:
        """
        Integrate one step.
        """

        controls = bridge.current_controls
        for _ in range(int(round(seconds / 0.1))):
            state["u"] += 0.1 * (2.5 * controls.throttle - 0.0185 * state["u"])
            state["v"] -= 0.1 * state["v"] / 5.0
            state["r"] += 0.1 * (0.03 * controls.steering - state["r"]) / 5.0
        state["time"] += seconds
        bridge.timestamp += int(seconds * 1e9)
        bridge.paused = True

    def _set_pose(x, y, z, yaw, **kwargs) -> None:
        """
        Turn the ship under its velocity.
        """

        turn = yaw - bridge.yaw
        u, v = state["u"], state["v"]
        state["u"], state["v"] = u * np.cos(turn) + v * np.sin(turn), v * np.cos(turn) - u * np.sin(turn)
        state["poses"].append(state["time"])
        set_pose(x, y, z, yaw, **kwargs)

    def _get_state() -> dict:
        """
        Telemetry with the velocity in the world frame.
        """

        c, s = np.cos(bridge.yaw), np.sin(bridge.yaw)
        return {**get_state(), "speed": state["u"], "ang_vel_z": state["r"],
                "vel_x": state["u"] * c - state["v"] * s, "vel_y": state["u"] * s + state["v"] * c}

    monkeypatch.setattr(bridge, "continue_for_time", _advance)
    monkeypatch.setattr(bridge, "set_pose", _set_pose)
    monkeypatch.setattr(bridge, "get_state", _get_state)
    return state


def test_episodes_start_straight_with_a_random_speed(monkeypatch):
    """
    Whatever the heading, speed and turn at the end of an episode, the next one starts
    without turn or sideways drift, at a speed spread over 0 to max_start_speed_ms, and
    at the start pose.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(sim_time_per_action=2.0, max_start_speed_ms=4.5)
    env.reset(seed=3)
    state, speeds = _sailing_bridge(env, monkeypatch), []
    start = env.bridge.x, env.bridge.y
    for end_heading in np.linspace(-3.0, 3.0, 25):
        env.step(np.array([0.0, 0.0], dtype=np.float32))
        env.bridge.yaw, state["u"], state["v"], state["r"] = float(end_heading), 4.0, 0.0, 0.02
        env.reset()
        assert abs(state["v"]) < 0.15 and abs(np.degrees(state["r"])) < 0.15
        assert (env.bridge.x, env.bridge.y) == start
        assert state["poses"][-1] == state["time"]       # put back after sailing
        speeds.append(state["u"])
    assert min(speeds) < 1.0 and max(speeds) > 3.5 and max(speeds) <= 4.8
    assert min(speeds) > -0.35     # not astern


def test_outside_training_the_start_speed_is_left_alone(monkeypatch):
    """
    Inference only straightens the ship, for at most 20 s.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(sim_time_per_action=2.0, training_mode=False)
    env.reset()
    state = _sailing_bridge(env, monkeypatch)
    state["u"], state["r"] = 4.0, 0.02
    env.reset()
    assert 0.0 < state["time"] <= 20.0
    assert state["u"] > 2.5 and abs(np.degrees(state["r"])) < 0.15


def test_a_second_reset_without_a_step_does_nothing(monkeypatch):
    """
    The VecEnv and the PPO rollout both reset between two episodes.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env()
    env.reset()
    env.step(np.array([0.0, 1.0], dtype=np.float32))
    first, _ = env.reset()
    state = _sailing_bridge(env, monkeypatch)
    episode = env._episode_index
    env.drain_run_events()
    env.mark_explicit_reset_context(True)
    second, _ = env.reset()
    assert np.array_equal(first, second)
    assert state["time"] == 0.0 and not state["poses"] and env._episode_index == episode
    assert [event["event_type"] for event in env.drain_run_events()] == ["respawn"]
    env.step(np.array([0.0, 1.0], dtype=np.float32))
    env.reset()
    assert env._episode_index == episode + 1 and state["poses"]


def _discounted(rewards: list[float]) -> float:
    """
    Discounted return with the training's gamma.
    """

    return float(sum(reward * 0.99 ** k for k, reward in enumerate(rewards)))


def test_arriving_pays_more_than_waiting_or_circling_before_the_target(monkeypatch):
    """
    From any distance, sailing on to the target scores higher than lying still for the
    rest of the episode, slowing down, or sailing back and forth over the same water.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(sim_time_per_action=2.0, normalize_reward=True)
    env.reset()

    def _return(distance: float, speed: float, turn_back_m: float = 0.0) -> float:
        """
        Discounted return over 2000 steps, including the arrival.
        """

        env._best_route_progress_m = progress = 1000.0
        direction, rewards = 1.0, []
        for _ in range(2000):
            if turn_back_m and not 1000.0 <= progress + 2.0 * direction * speed <= 1000.0 + turn_back_m:
                direction = -direction
            env.ship_speed, env.heading_error = speed, 0.0 if direction > 0 else np.pi
            new = progress + 2.0 * direction * speed
            reward = env.calculate_reward({"cross_track_error": 0.0, "route_progress_m": new},
                                          {"cross_track_error": 0.0, "route_progress_m": progress})[0]
            env._best_route_progress_m = max(env._best_route_progress_m, new)
            progress = new
            if progress >= 1000.0 + distance:
                return _discounted([*rewards, env._normalize_reward(reward) + env._normalize_reward(5.0)])
            rewards.append(env._normalize_reward(reward))
        return _discounted(rewards)

    for distance in (50.0, 300.0, 900.0, 5000.0):
        arrive = _return(distance, 4.0)
        assert arrive > _return(distance, 0.0) + 0.5
        assert arrive > _return(distance, 2.0)
        assert arrive > _return(1e9, 4.0, turn_back_m=min(distance, 300.0) - 10.0)
    assert abs(_return(1e9, 0.0)) < 1e-6


def test_the_reward_is_highest_at_the_target_speed(monkeypatch):
    """
    On the route, sailing faster or slower than the target speed scores lower, also
    with the progress made at that speed.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(sim_time_per_action=2.0, target_speed_ms=4.0)
    env.reset()
    env.heading_error = 0.0

    def _reward(speed: float) -> float:
        """
        Reward of a step at a constant speed.
        """

        env.ship_speed = speed
        return env.calculate_reward({"cross_track_error": 0.0, "route_progress_m": 2.0 * speed},
                                    {"cross_track_error": 0.0, "route_progress_m": 0.0})[0]

    rewards = {speed: _reward(speed) for speed in (0.0, 2.0, 3.5, 4.0, 4.5, 5.6)}
    assert max(rewards, key=rewards.get) == 4.0
    # Reaching checkpoints sooner (0.9 per 80 m) does not make up for sailing too fast.
    assert rewards[4.0] + 0.9 * 8.0 / 80.0 > rewards[5.6] + 0.9 * 11.2 / 80.0 + 0.1


def test_the_policy_throttle_covers_the_range_ue5_responds_to(monkeypatch):
    """
    The highest throttle action is max_throttle in UE5, the lowest none.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(max_throttle=0.1)
    env.reset()
    for action, throttle in ((-1.0, 0.0), (0.0, 0.05), (1.0, 0.1)):
        env.step(np.array([0.0, action], dtype=np.float32))
        assert env.bridge.current_controls.throttle == pytest.approx(throttle)
    with pytest.raises(ValueError, match="max_throttle"):
        _stepping_env(max_throttle=0.0)


def test_a_collision_while_coasting_does_not_end_the_next_episode(monkeypatch):
    """
    UE5 reports a collision until it is read once.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env()
    env.reset()

    def _read_and_clear():
        """
        As simGetCollisionInfo.
        """

        collided, env.bridge.collision = env.bridge.collision, False
        return SimpleNamespace(has_collided=collided)

    monkeypatch.setattr(env.bridge, "get_collision_info", _read_and_clear)
    env.step(np.array([0.0, 0.0], dtype=np.float32))
    env.bridge.collision = True
    env.reset()
    _, _, terminated, _, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert not terminated


def test_training_settings_reach_the_env_that_is_trained(monkeypatch):
    """
    Settings that differ from the defaults survive runtime settings, factory and the
    deep copy that the VecEnv trains; none is silently replaced by a default.
    """

    import copy
    from fw.configuration import env_factory
    from airsim.train.train_airsim import _build_training_env_config, policy_env_settings

    _patch_env_dependencies(monkeypatch)
    monkeypatch.setattr(env_factory, "AirSimEnv", __import__("airsim.environments.airsim_env", fromlist=["x"]).AirSimEnv)
    runtime = {"training": {"speed_profile": "custom", "use_pause_stepping": True, "use_sim_time_stepping": True,
                            "sim_time_per_action": 1.5, "simulation_speed": 5.0, "target_speed_ms": 3.0,
                            "max_throttle": 0.2, "max_start_speed_ms": 2.0, "steering_smoothing_alpha": 0.3,
                            "max_steering_rate_per_second": 0.4, "steering_dynamics_enabled": False}}
    env = copy.deepcopy(env_factory.AirSimEnvironment("AirSimEnv", _build_training_env_config(runtime)).env)
    assert (env.simulation_speed, env.max_start_speed_ms) == (5.0, 2.0)
    assert (env.target_speed_ms, env.max_throttle, env.mdp_step_seconds) == (3.0, 0.2, 1.5)
    assert env.policy_settings == policy_env_settings(runtime)


def test_shipped_settings_can_run_on_the_measured_ue5():
    """
    runtime_settings.json: training below UE5's clock limit, in its useful throttle
    range, with a time limit.
    """

    from airsim.communication.airsim_bridge import max_ue5_clock_speed
    from airsim.config.airsim_config import get_runtime_settings

    training = get_runtime_settings()["training"]
    assert training["simulation_speed"] < max_ue5_clock_speed()
    assert 0.05 <= training["max_throttle"] <= 0.3
    assert 0 < training["max_training_hours"] <= 15
    assert training["steps_per_update"] >= 1024


def test_arrival_adds_its_full_bonus_to_the_reward_of_the_step(monkeypatch):
    """
    The bonus of 5 (1.0 after scaling) is not clipped away.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(normalize_reward=True, max_throttle=1.0)
    env.reset()
    dense = []
    calculate = env.calculate_reward

    def _calculate(**kwargs):
        """
        Keep the reward before the bonus.
        """

        result = calculate(**kwargs)
        dense.append(result[0])
        return result

    monkeypatch.setattr(env, "calculate_reward", _calculate)
    for _ in range(10):
        _, reward, terminated, _, info = env.step(np.array([0.0, 1.0], dtype=np.float32))
        if terminated:
            break
    assert info["outcome"] == "success"
    assert reward == pytest.approx(env._normalize_reward(dense[-1]) + 1.0)


def test_the_track_penalties_scale_with_the_offtrack_limit(monkeypatch):
    """
    Lying still 45 m off the route costs 0.25 x 45 / 90, moving away to there also 0.20 x 45 / 90.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env()
    env.reset()
    env.heading_error = 0.0
    on, off = ({"cross_track_error": cte, "route_progress_m": 0.0} for cte in (0.0, 45.0))
    still = env.calculate_reward(on, on)[0]
    assert env.calculate_reward(off, off)[0] - still == pytest.approx(-0.125)
    assert env.calculate_reward(off, on)[0] - still == pytest.approx(-0.225)


def test_checkpoints_pay(monkeypatch):
    """
    The same step scores higher when it passes a checkpoint.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env()
    env.reset()
    states = {"cross_track_error": 0.0, "route_progress_m": 8.0}, {"cross_track_error": 0.0, "route_progress_m": 0.0}
    assert env.calculate_reward(*states, checkpoint_reward=1.0)[0] > env.calculate_reward(*states)[0] + 0.5


def test_metres_already_sailed_do_not_count_again(monkeypatch):
    """
    step() remembers the furthest point of the episode.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(sim_time_per_action=2.0)
    env.reset()
    monkeypatch.setattr(env.bridge, "continue_for_time", lambda seconds: setattr(
        env.bridge, "timestamp", env.bridge.timestamp + int(seconds * 1e9)))
    rewards = []
    for x in (30.0, 38.0, 30.0, 38.0, 46.0):
        _place(env, x, 0.0)
        rewards.append(env.step(np.array([0.0, 0.0], dtype=np.float32))[1])
    assert rewards[1] > 0.1 and rewards[4] > 0.1
    assert rewards[3] < 0.01


def test_the_step_limit_truncates(monkeypatch):
    """
    PPO bootstraps the value after a truncation, not after a termination.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(max_steps=2)
    env.reset()
    for expected in (False, True):
        _, _, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        assert not terminated and truncated is expected
        assert not info["terminations"] and info["truncations"] is expected     # what PPO reads


def test_observed_turn_and_guidance_point_the_right_way(monkeypatch):
    """
    The yaw rate has the sign of the heading change, and beside the route the
    line-of-sight error points back to it.
    """

    from airsim.environments.airsim_env import _OBSERVATION_FIELDS_BY_PROFILE

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(target_speed_ms=4.0)
    env.reset()
    fields = list(_OBSERVATION_FIELDS_BY_PROFILE[env.observation_profile])

    def _observe(**state) -> dict:
        """
        Observation for the given bridge state.
        """

        for name, value in state.items():
            setattr(env.bridge, name, value)
        env._refresh_state_from_bridge(track_sync=False)
        return dict(zip(fields, env._build_observation()))

    before = (_observe(yaw=0.0), env.ship_heading)[1]
    turning = _observe(yaw=0.02, ang_vel_z=np.radians(1.0), speed=4.0)
    assert np.sign(turning["yaw_rate"]) == np.sign(env.ship_heading - before) != 0.0
    assert abs(turning["yaw_rate"]) == pytest.approx(0.5)     # of 2 deg/s
    assert turning["forward_speed"] == pytest.approx(0.5)             # of twice the target speed
    for y in (30.0, -30.0):
        beside = _observe(x=100.0, y=y, pose_x=100.0, pose_y=y, yaw=0.0, ang_vel_z=0.0)
        assert np.sign(beside["los_heading_error"]) == -np.sign(y)


def test_a_start_speed_that_is_not_reached_is_reported(monkeypatch, caplog):
    """
    The episode starts anyway; the log and the respawn event show the requested speed.
    """

    import airsim.environments.airsim_env as module

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(sim_time_per_action=2.0)
    env.reset()
    env.step(np.array([0.0, 0.0], dtype=np.float32))
    state = _sailing_bridge(env, monkeypatch)
    monkeypatch.setattr(module, "_MAX_START_SPEED_TIME_S", 4.0)
    monkeypatch.setattr(env, "_rng", SimpleNamespace(uniform=lambda low, high: 1.0))
    state["u"] = 5.0
    env.drain_run_events()
    env.mark_explicit_reset_context(True)
    with caplog.at_level("WARNING"):
        env.reset()
    assert "requested 1.00 m/s" in caplog.text
    respawn = [event for event in env.drain_run_events() if event["event_type"] == "respawn"][-1]
    assert respawn["requested_start_speed"] == 1.0


@pytest.mark.parametrize("call", ("set_pause", "continue_for_time", "is_paused", "get_collision_info"))
def test_a_failed_call_to_ue5_ends_only_the_episode(monkeypatch, call):
    """
    The step truncates the episode, and the next reset renews the connection.
    """

    from airsim.environments.airsim_env import _MsgpackRPCError

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env()
    env.reset()
    working = getattr(env.bridge, call)

    def _time_out(*args):
        """
        As a call that UE5 does not answer in time.
        """

        raise _MsgpackRPCError("Request timed out")

    monkeypatch.setattr(env.bridge, call, _time_out)
    _, reward, terminated, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert truncated and not terminated and info["truncations"] and reward < 0.0
    assert env.bridge.reconnect_calls == 0
    monkeypatch.setattr(env.bridge, call, working)
    env.reset()
    assert env.bridge.reconnect_calls == 1
    _, _, terminated, truncated, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert not terminated and not truncated
    env.reset()
    assert env.bridge.reconnect_calls == 1      # only after a failure


def test_a_failed_call_during_the_reset_is_retried(monkeypatch):
    """
    Also at the end of an episode, where the VecEnv resets.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env()
    env.reset()
    env.step(np.array([0.0, 0.0], dtype=np.float32))
    set_speed, calls = env.bridge.set_simulation_speed, []

    def _fail_twice(speed):
        """
        The third attempt works.
        """

        calls.append(speed)
        if len(calls) <= 2:
            raise ConnectionError("no answer")
        set_speed(speed)

    monkeypatch.setattr(env.bridge, "set_simulation_speed", _fail_twice)
    env.reset()
    assert len(calls) == 3 and env.bridge.reconnect_calls == 2


@pytest.mark.parametrize("steps_between, ends", ((3, True), (60, False)))
def test_the_training_ends_after_five_failures_in_a_row(monkeypatch, steps_between, ends):
    """
    An episode of 50 good steps starts the count again.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(max_steps=1000)
    monkeypatch.setattr(env.bridge, "continue_for_time", lambda seconds: setattr(
        env.bridge, "timestamp", env.bridge.timestamp + int(seconds * 1e9)))
    advance = env._advance_simulation

    def _fail():
        """
        UE5 does not answer.
        """

        raise ConnectionError("no answer")

    def _run() -> None:
        """
        Eight episodes that all end with a failed call.
        """

        for _ in range(8):
            env.reset()
            for _ in range(steps_between):
                assert not env.step(np.array([0.0, 0.0], dtype=np.float32))[3]
            env._advance_simulation = _fail
            assert env.step(np.array([0.0, 0.0], dtype=np.float32))[3]
            env._advance_simulation = advance

    if ends:
        with pytest.raises(RuntimeError, match="5 times in a row.*no answer"):
            _run()
    else:
        _run()


def test_ue5_that_stays_away_ends_the_training(monkeypatch):
    """
    No endless reconnecting.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env()
    env.reset()
    env.bridge.is_connected = env.bridge.can_reconnect = False
    _, _, terminated, _, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert terminated and info["outcome"] == "disconnected"
    with pytest.raises(RuntimeError, match="no connection to UE5"):
        env.reset()


@pytest.mark.parametrize("beside", (62.0, 80.0, -62.0))
def test_passing_the_target_beside_the_route_ends_off_the_route(monkeypatch, beside):
    """
    Beyond the end of the route the distance to its end counts.
    """

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env()
    env.reset()
    env.step_count = 20
    monkeypatch.setattr(env.bridge, "continue_for_time", lambda seconds: setattr(
        env.bridge, "timestamp", env.bridge.timestamp + int(seconds * 1e9)))
    for x in range(440, 600, 8):
        _place(env, float(x), beside)
        _, _, terminated, _, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        if terminated:
            break
    assert info["outcome"] == "offtrack"
    assert np.hypot(x - 500.0, beside) == pytest.approx(90.0, abs=8.0)
    assert np.sign(env.cross_error) == np.sign(beside)


def test_the_route_starts_and_ends_in_its_own_direction():
    """
    Route points beside or behind the start or target do not bend the route back.
    """

    from fw.common.default_positions import DEFAULT_FRAMEWORK_TARGET_POS
    from airsim.environments.airsim_env import _DEFAULT_TRAJECTORY_CSV, _join_route, _safe_load_csv

    path = _safe_load_csv(_DEFAULT_TRAJECTORY_CSV, fallback=np.zeros((2, 2), dtype=np.float32))
    start = np.array([2234.24, -66.2], dtype=np.float32)      # UE5's spawn position
    target = np.array(DEFAULT_FRAMEWORK_TARGET_POS, dtype=np.float32)
    route = _join_route(target, _join_route(start, path[4:])[::-1])[::-1]
    assert np.array_equal(route[0], start) and np.array_equal(route[-1], target)
    headings = np.degrees(np.unwrap(np.arctan2(*np.diff(route, axis=0).T[::-1])))
    assert headings[0] == pytest.approx(57.0, abs=2.0)        # as the ship lies there
    assert np.abs(np.diff(headings)).max() < 20.0
    straight = np.array([[10.0, 0.0], [20.0, 0.0]], dtype=np.float32)
    assert np.array_equal(_join_route(np.zeros(2), straight), [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    assert np.array_equal(_join_route(np.array([10.0, 0.0]), straight), straight)


@pytest.mark.parametrize("stalled", ("simulation", "state"))
def test_a_ue5_that_answers_but_stands_still_ends_the_training(monkeypatch, stalled):
    """
    Not an endless series of episodes of one step.
    """

    _patch_env_dependencies(monkeypatch)
    monkeypatch.setattr("airsim.environments.airsim_env._RESET_SETTLE_TIMEOUT_S", 0.05)
    env = _stepping_env(state_poll_interval=0.001)
    env.reset()
    if stalled == "simulation":
        monkeypatch.setattr(env.bridge, "continue_for_time", lambda seconds: None)
        monkeypatch.setattr(env, "_rng", SimpleNamespace(uniform=lambda low, high: high))
    else:
        env.bridge.fail_state_reads = env.bridge.fail_pose_reads = True
    _, _, terminated, truncated, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert truncated and not terminated and env._connection_failures == 1
    cause = "simulation does not advance" if stalled == "simulation" else "post-teleport state"
    with pytest.raises(RuntimeError, match=f"5 times in a row.*{cause}"):
        env.reset()


def test_the_waits_between_attempts_grow(monkeypatch):
    """
    UE5 gets time to recover or to be started again; its world is then prepared anew.
    """

    import airsim.environments.airsim_env as module

    waits = module._CONNECTION_RETRY_WAITS_S
    assert waits[0] == 0.0 and list(waits) == sorted(waits) and sum(waits) >= 60.0
    assert len(waits) == module._MAX_CONNECTION_FAILURES - 1
    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(load_world_on_start=True)
    env.reset()
    env.step(np.array([0.0, 0.0], dtype=np.float32))
    loads = env.bridge.load_world_save_calls
    monkeypatch.setattr(module, "_CONNECTION_RETRY_WAITS_S", (1.0, 2.0, 3.0, 4.0))
    slept, sleep = [], module.time.sleep

    def _sleep(seconds: float) -> None:
        """
        UE5 is back after the second wait.
        """

        if seconds < 1.0:
            sleep(seconds)
            return
        slept.append(seconds)
        env.bridge.can_reconnect = len(slept) >= 2

    monkeypatch.setattr(module.time, "sleep", _sleep)
    env._note_connection_failure("gone")
    env._unused_reset = None
    env.reset()
    assert slept == [1.0, 2.0]
    assert env.bridge.load_world_save_calls == loads + 1


@pytest.mark.parametrize("part", ("calibration", "world", "start pose"))
def test_a_failed_call_while_preparing_the_world_is_retried(monkeypatch, part):
    """
    A training never starts in another coordinate frame or at another start because of one timeout.
    """

    import airsim.environments.airsim_env as module

    _patch_env_dependencies(monkeypatch)
    env = _stepping_env(load_world_on_start=True, capture_live_start_pose=True)
    target, name = {"calibration": (module, "load_saved_calibration_reference"),
                    "world": (env.bridge, "load_world_save"),
                    "start pose": (env, "_capture_startup_anchor_if_needed")}[part]
    if part == "start pose":
        target, name = env.bridge, "get_vehicle_pose"
    working, calls = getattr(target, name), []

    def _fail_once(*args, **kwargs):
        """
        One timeout; the start pose is the second one read with the calibration loaded.
        """

        if part != "start pose" or env.bridge.coord_transform is not None:
            calls.append(1)
        if len(calls) == (2 if part == "start pose" else 1) and not failed:
            failed.append(1)
            raise module._MsgpackRPCError("Request timed out")
        return working(*args, **kwargs)

    failed = []
    monkeypatch.setattr(target, name, _fail_once)
    env.bridge.yaw = 0.1
    env.reset()
    assert failed and env._connection_failures == env.bridge.reconnect_calls == 1
    assert env.coord_transform.framework_to_airsim_2d(3.0, 4.0) == pytest.approx((3.0, 4.0))
    assert env._captured_startup_pose_airsim is not None


def test_the_env_trims_false_route_ends(monkeypatch):
    """
    The route the env sails has no point beside or behind its start and target.
    """

    _patch_env_dependencies(monkeypatch)
    raw = np.array([[-5.0, 10.0], [250.0, 0.0], [500.4, 0.3]], dtype=np.float32)
    monkeypatch.setattr("airsim.environments.airsim_env.AirSimEnv._load_route_points",
                        lambda self, target_pos=None: raw.copy())
    env = _stepping_env()
    headings = np.degrees(np.arctan2(*np.diff(env.route_points, axis=0).T[::-1]))
    assert np.abs(headings).max() < 5.0
    assert np.array_equal(env.route_points[0], [0.0, 0.0]) and np.array_equal(env.route_points[-1], [500.0, 0.0])
