"""
Behaviour of the ship navigation envs that trained policies depend on, against values worked
out by hand on a simple path: observation layout and signs, LOS waypoint handling, COLREG
reward terms, episode end and COLAV settings.

A failure here means that existing policies see or learn something else. Change an expected
value only for an intended behaviour change.
"""

import math
import types
import pytest
import dataclasses
import numpy as np

from fw.environments.core import geometry
from fw.ships.ship_factory import ShipModel
from fw.dynamics.dynamics_model import Model
from fw.environments.py_sim_env import PySimEnv
from fw.environments.colav.colav_mixin import ColavMixin
from fw.environments.py_sim_towing_tank import PySimTowingTankEnv
from fw.environments.py_sim_colav_base import WESTERN_SCHELDT_COLAV
from fw.environments.py_sim_towing_tank_colav_base import TOWING_TANK_COLAV
from fw.environments.py_sim_colav_env import PySimColavLegacyPolarEnv, PySimColavPolarEnv, WESTERN_SCHELDT_POLAR
from fw.environments.py_sim_towing_tank_multiagent import PySimTowingTankMultiAgentEnv, TOWING_TANK_POLAR
from fw.common.default_positions import TOWING_TANK_SHIP_POS, TOWING_TANK_TARGET_POS

_START = np.array([2245.0, -47.0], dtype=np.float32)
_TARGET = np.array([-1559.0, 11990.0], dtype=np.float32)
_TANK = dict(target_pos=np.array(TOWING_TANK_TARGET_POS), overall_contour="env_towing_tank.csv",
             depth_contour="env_towing_tank_depth.csv", trajectory="trajectory_checkpoints_towing_tank.csv",
             ugent_b01_surrogate_config={"ukc_percent": 379})
_B01_LENGTH = 4.32
_COLAV_ENVS = [PySimColavPolarEnv, PySimColavLegacyPolarEnv, PySimTowingTankMultiAgentEnv]


def _env(cls, **kwargs):
    """
    An env of the given class after reset, without drawing.
    """

    if issubclass(cls, PySimTowingTankEnv):
        start = {"ship_pos" if issubclass(cls, ColavMixin) else "start_pos": np.array(TOWING_TANK_SHIP_POS)}
        settings = {**_TANK, **start}
    else:
        start = {"ship_pos" if issubclass(cls, ColavMixin) else "start_pos": _START}
        settings = dict(target_pos=_TARGET, dynamics_model=Model.FOSSEN, ship_model=ShipModel.MYZAKO_37, **start)
    if issubclass(cls, ColavMixin):
        settings["random_segment_start"] = False
    env = cls(render_mode=None, time_step=1.0, max_steps=500, **{**settings, **kwargs})
    env.reset(seed=0)
    return env


def _place(env, points, index, pos, heading):
    """
    Give the env the path `points`, with `index` as current checkpoint and the ship at pos, heading [rad].
    """

    env.checkpoints = [{**env.checkpoints[0], "pos": np.array(p, dtype=np.float32)} for p in points]
    env.checkpoint_index = env._los_guidance_idx = index
    env.ship_pos = np.array(pos, dtype=np.float32)
    env.previous_ship_pos = env.ship_pos.copy()
    env.phys_sim.state.x, env.phys_sim.state.y = pos
    env.phys_sim.state.heading = env.previous_heading = heading


# -----------------------
# Observations
# -----------------------
@pytest.mark.parametrize("cls, max_distance, los_index", [
    (PySimEnv, 2000, 11), (PySimColavPolarEnv, 2000, 11), (PySimColavLegacyPolarEnv, 10000, 11)])
def test_checkpoint_observation_layout(cls, max_distance, los_index):
    """
    Features 3-9 and the LOS error, 20 m to port of a path that turns 90 degrees to port, heading 0.1 rad.
    """

    env = _env(cls)
    _place(env, [(0, 0), (300, 0), (300, 300), (600, 300)], index=1, pos=(100, 20), heading=0.1)
    obs = env.OBSERVATION.observe(env)

    to_current, to_next = math.hypot(200, 20), math.hypot(200, 280)
    look_ahead = math.sqrt((20 + 0.5 * 108.0) ** 2 - 20 ** 2)
    expected = {
        3: 2 * geometry.logarithmic_scaling(to_current, (0, max_distance), 175) - 1,
        4: 2 * geometry.logarithmic_scaling(to_next, (0, 2 * max_distance), 525) - 1,
        5: geometry.logarithmic_scaling(20.0, (0, max_distance), 50),       # to port: positive
        6: (math.atan2(-20, 200) - 0.1) / math.pi,                          # to the current checkpoint
        7: (math.atan2(280, 200) - 0.1) / math.pi,                          # to the next checkpoint
        8: -0.1 / math.pi,                                                  # current segment
        9: (math.pi / 4 - 0.1) / math.pi,                                   # previous to next checkpoint
        los_index: (math.atan2(-20, look_ahead) - 0.1) / math.pi,
    }
    assert {i: float(obs[i]) for i in expected} == pytest.approx(expected, abs=1e-5)


def test_checkpoints_beyond_the_last_are_extrapolated():
    """
    At the last checkpoint the next one lies 2 x direction_last_path further on.
    """

    env = _env(PySimEnv)
    _place(env, [(0, 0), (300, 0)], index=1, pos=(100, 20), heading=0.0)
    env.direction_last_path = np.array([50.0, 0.0])
    obs = env.OBSERVATION.observe(env)
    assert float(obs[4]) == pytest.approx(
        2 * geometry.logarithmic_scaling(math.hypot(300, 20), (0, 4000), 525) - 1, abs=1e-5)
    assert float(obs[7]) == pytest.approx(math.atan2(-20, 300) / math.pi, abs=1e-5)


def test_tank_observation_layout():
    """
    Tank: cross-track error, rudder, LOS error and the error to the first observation circle,
    1 m to starboard of a straight path, heading 0.1 rad.
    """

    env = _env(PySimTowingTankEnv)
    _place(env, [(0, 0), (14, 0), (28, 0), (42, 0)], index=1, pos=(5, -1), heading=0.1)
    env.performed_action = np.array([0.2, 0.5], dtype=np.float32)
    obs = env.OBSERVATION.observe(env)
    look_ahead = math.sqrt((1 + 0.5 * _B01_LENGTH) ** 2 - 1)
    assert float(obs[3]) == pytest.approx(-geometry.logarithmic_scaling(1.0, (0, 20), 2.0), abs=1e-5)
    assert float(obs[4]) == pytest.approx(0.2)
    assert float(obs[5]) == pytest.approx((math.atan2(1, look_ahead) - 0.1) / math.pi, abs=1e-5)
    radius = env.observation_circle_radii[0]
    assert float(obs[6]) == pytest.approx((math.asin(1 / radius) - 0.1) / math.pi, abs=1e-5)


@pytest.mark.parametrize("cls", _COLAV_ENVS)
@pytest.mark.parametrize("tcpa_factor", [1.0, -1.0])
def test_tcpa_feature_is_positive_before_the_closest_approach(monkeypatch, cls, tcpa_factor):
    """
    The last feature is tanh(TCPA / cri_T): positive before CPA, negative after.
    """

    env = _encounter(monkeypatch, cls, "head-on", cri=0.5, tcpa=tcpa_factor * 120.0)
    assert float(env._get_obs()[-1]) == pytest.approx(math.tanh(tcpa_factor), abs=1e-6)


# -----------------------
# LOS guidance
# -----------------------
@pytest.mark.parametrize("cls, length", [(PySimEnv, 108.0), (PySimTowingTankEnv, _B01_LENGTH)])
def test_los_waypoint_switches_at_one_ship_length_before_a_bend(cls, length):
    """
    Within 2 x 0.5 x length of a bend the next checkpoint becomes the LOS waypoint; the step's reward
    stores that, and it stays so if the ship moves back out of the circle.
    """

    s = length * 5
    path = [(0, 0), (s, 0), (s, s), (2 * s, s)]
    env = _env(cls, enable_bank_collision_check=False)
    for distance, switches in ((1.04 * length, False), (0.96 * length, True)):
        _place(env, path, index=1, pos=(s - distance, 0), heading=0.0)
        env._calculate_reward()
        assert env._los_guidance_idx == (2 if switches else 1)
    env.ship_pos = np.array([s - 2 * length, 0], dtype=np.float32)
    kept = env.los_guidance_heading()
    env._los_guidance_idx = 1
    assert kept > 0.5 and env.los_guidance_heading() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("cls", [PySimEnv, PySimTowingTankEnv])
def test_reset_restarts_the_los_waypoint(cls):
    """
    An episode starts with the first checkpoint as LOS waypoint, whatever the previous one reached.
    """

    env = _env(cls)
    env.checkpoint_index = env._los_guidance_idx = 5
    env.reset(seed=1)
    assert env._los_guidance_idx == env.checkpoint_index == 1


# -----------------------
# Rewards
# -----------------------
def _encounter(monkeypatch, cls, label, cri, tcpa, bearing=0.0):
    """
    An env tracking one target ship at relative bearing `bearing` [rad, positive to port], with the given
    scenario label, CRI and TCPA, an empty polar scan, and a path-following reward of 1.
    """

    env = _env(cls)
    angle = env.phys_sim.state.heading + bearing
    target = env.ship_pos + 50.0 * np.array([math.cos(angle), math.sin(angle)])
    env.collision_entities = [types.SimpleNamespace(get_position=lambda: target)]
    env.scenario_classifier = types.SimpleNamespace(
        label=label, tracked_ts=0, encounter_active=True, encounter_id=1, classify_path_projected=lambda *a, **k: None)
    env.polar_scan_cached = np.zeros(env.polar_n_sectors, dtype=np.float32)
    monkeypatch.setattr(env, "_compute_cri", lambda *args: (cri, tcpa, 0.0))
    monkeypatch.setattr(ColavMixin, "_calculate_colav_reward", lambda self: (1.0, False))
    return env


@pytest.mark.parametrize("cls", _COLAV_ENVS)
@pytest.mark.parametrize("label, bearing, term", [
    ("head-on", 0.5, 0.75 * math.tanh(0.5) * 1.6),                      # target to port: reward; x (2 - CRI)
    ("head-on", -0.5, -0.75 * math.tanh(0.5) * 1.6),
    ("crossing-right", 0.0, 0.53125 * math.tanh(math.radians(20))),     # zero at 20 degrees to starboard
    ("crossing-right", math.radians(-20), 0.0),
    ("overtaking", 0.5, 0.53125 * math.tanh(0.5)),
])
def test_colreg_reward_terms(monkeypatch, cls, label, bearing, term):
    """
    Each scenario's bearing term, long before the closest approach (full weight) and long after it, where
    the term has faded out and the path-following reward is raised by weight / 0.9 instead.
    """

    before = _encounter(monkeypatch, cls, label, cri=0.4, tcpa=1000.0, bearing=bearing)
    assert before._calculate_colav_reward()[0] == pytest.approx(1.0 + term, abs=1e-5)
    after = _encounter(monkeypatch, cls, label, cri=0.4, tcpa=-1000.0, bearing=bearing)
    weight = {"head-on": 0.75, "crossing-right": 0.53125, "overtaking": 0.53125}[label]
    assert after._calculate_colav_reward()[0] == pytest.approx(1.0 + weight / 0.9, abs=1e-5)


@pytest.mark.parametrize("cls, peak, start", [(PySimColavPolarEnv, 40, 100), (PySimTowingTankMultiAgentEnv, 5, 50)])
def test_proximity_is_a_penalty(monkeypatch, cls, peak, start):
    """
    An obstacle at the peak distance costs 0.65 x 5, one beyond the start distance nothing.
    """

    env = _encounter(monkeypatch, cls, "head-on", cri=0.0, tcpa=1000.0)
    for distance, penalty in ((peak, 0.65 * 5.0), (start + 1, 0.0)):
        env.polar_scan_cached[:] = env.polar_obs_max * (1.0 - distance / env.polar_max_range)
        assert env._calculate_colav_reward()[0] == pytest.approx(1.0 - penalty, abs=1e-4)


def test_legacy_path_following_reward():
    """
    1 plus the mean of the five fixed-weight terms; a rudder change over the limit costs 1.
    """

    env = _env(PySimColavLegacyPolarEnv)
    env.performed_action = np.array([0.1, 0.5], dtype=np.float32)
    inputs = dict(velocity=3.0, target_velocity=4.0, heading_error=-0.2, cross_track_error=10.0, max_rudder_change=0.1)
    fixed = -1.25 * 0.25 - 0.5 * 0.2 - 0.05 * 10.0 - 0.05 * 0.25
    assert env._path_following_reward(rudder_change=0.05, **inputs) == pytest.approx(1 + (fixed - 0.4 * 0.5) / 5)
    assert env._path_following_reward(rudder_change=0.2, **inputs) == pytest.approx(1 + (fixed - 1.0) / 5)


# -----------------------
# Steps and episode end
# -----------------------
_ACTION = np.array([0.1, 0.5], dtype=np.float32)


@pytest.mark.parametrize("cls", _COLAV_ENVS)
def test_target_ship_collision_ends_the_episode_with_the_failure_penalty(monkeypatch, cls):
    """
    A collision with a target ship terminates with reward -250.
    """

    env = _env(cls)
    env.collision_entities = env.collision_entities or [None]
    monkeypatch.setattr(env, "_step_collision_entities", lambda: None)
    env.collision_entities = [types.SimpleNamespace(distance_to_point=lambda pos: 0.0)]
    monkeypatch.setattr(env, "_get_obs", lambda: np.zeros(1))
    monkeypatch.setattr(env, "_on_entities_stepped", lambda: None)
    monkeypatch.setattr(env, "_update_encounter_metrics", lambda: None)
    monkeypatch.setattr(env, "_calculate_colav_reward", lambda: (0.7, False))
    monkeypatch.setattr(env.scenario_builder, "check_collision_entity_collision", lambda: True)
    _, reward, terminated, truncated, info = env.step(_ACTION)
    assert (reward, terminated, truncated) == (-250.0, True, False)
    assert info["collision_info"]["collision_type"] == "ship"


@pytest.mark.parametrize("cls", _COLAV_ENVS)
def test_scenario_builder_can_truncate_the_episode(cls):
    """
    A cut-off requested by the scenario builder truncates, without a failure penalty.
    """

    env = _env(cls, enable_obstacles=False, scenario_obstacle_level="episode")
    assert env.step(_ACTION)[2:4] == (False, False)
    env.scenario_builder._truncate_requested = True
    _, reward, terminated, truncated, _ = env.step(_ACTION)
    assert (terminated, truncated) == (False, True) and reward > -250.0


@pytest.mark.parametrize("cls", [PySimEnv, PySimTowingTankEnv, *_COLAV_ENVS])
def test_step_keeps_the_previous_heading_and_position(cls):
    """
    previous_heading and previous_ship_pos are those from before the step (used to detect a heading jump and
    a passed checkpoint).
    """

    env = _env(cls)
    for _ in range(3):
        heading, pos = env.phys_sim.state.heading, env.ship_pos.copy()
        env.step(np.array([1.0, 0.5], dtype=np.float32))
        assert env.previous_heading == heading and env.phys_sim.state.heading != heading
        np.testing.assert_array_equal(env.previous_ship_pos, pos)


@pytest.mark.parametrize("cls", _COLAV_ENVS)
def test_minimum_distance_statistics(cls):
    """
    The next reset stores an episode's minimum distance to target ships, unless the episode collided.
    """

    env = _env(cls)
    env._episode_min_distances.clear()
    for min_distance, collided in ((12.5, False), (0.0, True)):
        env._current_episode_min_dist, env._current_episode_collided = min_distance, collided
        env.reset(seed=1)
    assert list(env._episode_min_distances) == [12.5]


# -----------------------
# Settings
# -----------------------
def test_colav_settings():
    """
    The COLAV and polar settings of both worlds (from before the shared mixins).
    """

    def values(config):
        """
        Field values without the classifier class.
        """

        return {k: v for k, v in dataclasses.asdict(config).items() if k != "classifier_class"}

    assert values(WESTERN_SCHELDT_COLAV) == dict(
        static_ship_radius=20, static_ship_radius_min=20.0, static_ship_radius_max=40.0,
        radius_max_needs_variable_size=True, static_ship_lateral_max=100.0, dynamic_spawn_skip_first_segments=2,
        dynamic_spawn_skip_last_segments=5, headon_lateral_jitter=0.0, os_nominal_speed=2.0, overtaking_ts_v_min=1.0,
        overtaking_ts_v_margin=0.3, headon_ts_v_spread=0.0, crossing_ts_v_min=1.0, crossing_ts_v_max=5.0)
    assert values(TOWING_TANK_COLAV) == dict(
        static_ship_radius=2, static_ship_radius_min=2.0, static_ship_radius_max=3.0,
        radius_max_needs_variable_size=False, static_ship_lateral_max=1.0, dynamic_spawn_skip_first_segments=10,
        dynamic_spawn_skip_last_segments=0, headon_lateral_jitter=2.0, os_nominal_speed=0.8, overtaking_ts_v_min=0.3,
        overtaking_ts_v_margin=0.3, headon_ts_v_spread=0.2, crossing_ts_v_min=1.0, crossing_ts_v_max=5.0)
    assert values(WESTERN_SCHELDT_POLAR) == dict(
        polar_max_range=750.0, polar_obs_max=pytest.approx(0.3), distance_penalty_start=100, distance_penalty_peak=40,
        distance_penalty_max=5.0, handover_gating=False, frozen_path_following_slice=False,
        eval_overtaking_ts_v=(1.0, 1.0), eval_headon_ts_v=None, plot_axis_divisor=1000, plot_axis_label_suffix=" [km]")
    assert values(TOWING_TANK_POLAR) == dict(
        polar_max_range=100.0, polar_obs_max=pytest.approx(5.0), distance_penalty_start=50.0,
        distance_penalty_peak=5.0, distance_penalty_max=5.0, handover_gating=True, frozen_path_following_slice=True,
        eval_overtaking_ts_v=(0.4, 0.6), eval_headon_ts_v=(0.6, 1.0), plot_axis_divisor=1, plot_axis_label_suffix="")
