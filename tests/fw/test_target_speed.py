"""
Target speed over ground in PySimEnv: per-episode training draws, observation,
reward, evaluation mode with target-speed stretches, and the VesselProfile settings.
"""

import copy
import json
import logging

import numpy as np
import pytest

from fw.dynamics.dynamics_model import Model
from fw.ships.ship_factory import ShipModel

START = np.array([2245.0, -47.0], dtype=np.float32)
TARGET = np.array([-1559.0, 11990.0], dtype=np.float32)


def _env(**kwargs):
    """
    Small Fossen/Myzako PySimEnv.
    """

    from fw.environments.py_sim_env import PySimEnv

    return PySimEnv(time_step=2.0, max_steps=50, start_pos=START, target_pos=TARGET,
                    dynamics_model=Model.FOSSEN, ship_model=ShipModel.MYZAKO_37, **kwargs)


def _training_env():
    """
    _env with the default_profile's training ranges.
    """

    env = _env()
    env.configure_speed(target_speed_range=(2.0, 4.5), initial_speed_range=(0.0, 4.5))
    return env


def test_unconfigured_env_keeps_the_fixed_default_target_speed():
    """
    Without configure_speed: target 4.0 every episode, start at initial_speed.
    """

    from fw.environments.py_sim_env import DEFAULT_TARGET_SPEED_MS

    env = _env()
    for seed in range(3):
        env.reset(seed=seed)
        assert env.target_speed == DEFAULT_TARGET_SPEED_MS == 4.0
        assert env.phys_sim.state.u == env.initial_speed == 0.0


def test_target_speed_is_feature_13_on_the_surge_scale_before_wind_current():
    """
    Feature 13 is (target - speed over ground) / _surge_cap() (the surge scale);
    wind/current follow it. At reset the speed over ground is |(u, v)|, after a
    step the distance travelled over the time step.
    """

    from fw.configuration.wind_current import WindCurrentSpec

    env = _env(wind_current=WindCurrentSpec(observe_wind="zeros", observe_current="zeros"))
    env.configure_speed(target_speed_range=(2.0, 4.5), initial_speed_range=(1.0, 3.0))
    obs, _ = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape == (18,)
    sog = np.hypot(env.phys_sim.state.u, env.phys_sim.state.v)
    assert sog > 0.0
    assert obs[13] == pytest.approx((env.target_speed - sog) / env._surge_cap(), abs=1e-6)
    np.testing.assert_array_equal(obs[14:], np.zeros(4))
    obs, *_ = env.step(np.zeros(2, dtype=np.float32))
    assert obs[0] * env._surge_cap() == pytest.approx(env.phys_sim.state.u, abs=1e-4)   # same scale as surge
    sog = np.linalg.norm(env.ship_pos - env.previous_ship_pos) / env.time_step
    assert obs[13] == pytest.approx((env.target_speed - sog) / env._surge_cap(), abs=1e-5)


def test_velocity_reward_uses_speed_over_ground_on_both_sides():
    """
    The first step has no previous speed (no improvement term); later steps compare
    with the previous step's speed over ground, weighted 15 (better) / 25 (worse).
    """

    from fw.reward.reward import Reward

    env = _env()
    env.configure_speed(target_speed_range=(3.0, 3.0), initial_speed_range=(1.0, 1.0))
    env.reset(seed=0)
    seen = []
    original = env.reward_calculator.calculate_reward

    def spy(**kwargs):
        """
        Record the speeds passed to the reward and delegate.
        """

        seen.append((kwargs["previous_velocity"], kwargs["velocity"]))
        return original(**kwargs)

    env.reward_calculator.calculate_reward = spy
    sog = []
    for _ in range(2):
        env.step(np.array([0.0, 1.0], dtype=np.float32))
        sog.append(float(np.linalg.norm(env.ship_pos - env.previous_ship_pos)) / env.time_step)

    first, second = sog
    assert seen[0][0] is None
    assert seen[0][1] == pytest.approx(first)
    assert seen[1][0] == pytest.approx(first)
    assert seen[1][1] == pytest.approx(second)
    assert second != pytest.approx(first)

    improvement = abs(3.0 - first) - abs(3.0 - second)
    expected = abs(3.0 - second) / 3.0 - (15 if improvement >= 0 else 25) * improvement
    assert Reward.r_forward(previous_velocity=first, velocity=second, target_velocity=3.0) == pytest.approx(expected)
    assert Reward.r_forward(previous_velocity=None, velocity=second, target_velocity=3.0) == \
        pytest.approx(abs(3.0 - second) / 3.0)
    assert Reward.r_forward(previous_velocity=2.0, velocity=2.5, target_velocity=3.0) == \
        pytest.approx(0.5 / 3.0 - 15 * 0.5)
    assert Reward.r_forward(previous_velocity=2.5, velocity=2.0, target_velocity=3.0) == \
        pytest.approx(1.0 / 3.0 + 25 * 0.5)


def test_unobserved_target_speed_keeps_13_features_and_refuses_settings():
    """
    observe_target_speed=False (MultiSimEnv): 13 features, fixed 4.0, settings refused.
    """

    env = _env(observe_target_speed=False)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (13,) and env.target_speed == 4.0
    with pytest.raises(ValueError, match="does not observe the target speed"):
        env.configure_speed(target_speed_range=(2.0, 4.5))
    env.configure_speed()   # the fixed defaults are accepted


def test_multisimenv_from_the_factory_does_not_observe_the_target_speed():
    """
    The MultiSimEnv wrapper builds its PySimEnvs with observe_target_speed=False;
    PySimEnv itself observes it.
    """

    from fw.configuration import env_factory
    from fw.configuration.config import get_config_parameters

    config = get_config_parameters()
    multi = env_factory.MultiPySimEnvironment("MultiSimEnv", env_factory.build_pysim_config(config))
    assert all(not sub.observe_target_speed for sub in multi.env.sub_environments.values())
    single = env_factory.PySimEnvironment("PySimEnv", env_factory.build_pysim_config(config))
    assert single.env.observe_target_speed


def test_training_draws_target_and_start_speed_once_per_episode():
    """
    Each reset draws both in their ranges; the target stays constant within the
    episode and the ship starts at the drawn speed.
    """

    env = _training_env()
    targets, starts = [], []
    for seed in range(20):
        env.reset(seed=seed)
        targets.append(env.target_speed)
        starts.append(env.phys_sim.state.u)
        for _ in range(3):
            _, _, _, _, info = env.step(np.zeros(2, dtype=np.float32))
            assert info["target_speed"] == env.target_speed == targets[-1]
    assert all(2.0 <= t <= 4.5 for t in targets) and all(0.0 <= s <= 4.5 for s in starts)
    assert len(set(targets)) == 20 and len(set(starts)) == 20


def test_speed_draws_are_reproducible_and_leave_the_main_rng_alone():
    """
    Same seed, same speeds; the main RNG (start positions, wind/current) draws
    the same as without speed settings.
    """

    first, second, plain = _training_env(), _training_env(), _env()
    for env in (first, second, plain):
        env.reset(seed=7)
    assert first.target_speed == second.target_speed
    assert first.phys_sim.state.u == second.phys_sim.state.u
    assert first._rng.bit_generator.state == plain._rng.bit_generator.state


def test_worker_reseed_gives_each_copy_its_own_speeds():
    """
    reseed_env_rng re-seeds the speed generator too, so deep-copied workers differ
    from each other and reproduce from their seed.
    """

    from fw.common.tools.ppo_utils import reseed_env_rng

    template = _training_env()
    children = np.random.SeedSequence(3).spawn(2)
    targets = []
    for child in children:
        worker = copy.deepcopy(template)
        reseed_env_rng(worker, child)
        worker.reset()
        targets.append(worker.target_speed)
    assert targets[0] != targets[1]
    again = copy.deepcopy(template)
    reseed_env_rng(again, np.random.SeedSequence(3).spawn(2)[0])
    again.reset()
    assert again.target_speed == targets[0]


def test_reward_uses_the_episode_target_speed():
    """
    The velocity reward gets this episode's target speed.
    """

    env = _training_env()
    env.reset(seed=4)
    seen = []
    original = env.reward_calculator.calculate_reward

    def spy(**kwargs):
        """
        Record the target and delegate.
        """

        seen.append(kwargs["target_velocity"])
        return original(**kwargs)

    env.reward_calculator.calculate_reward = spy
    env.step(np.zeros(2, dtype=np.float32))
    assert seen == [env.target_speed]


def test_configure_speed_refuses_speeds_the_ship_cannot_sail():
    """
    Target speeds must lie in (0, upper surge limit], start speeds in the surge
    limits; stretches need 0 <= start < end; ramps must be non-negative.
    """

    env = _env()
    high = env.ship.specifications.surge_limits[1]
    with pytest.raises(ValueError, match="outside"):
        env.configure_speed(target_speed_range=(2.0, high + 0.5))
    with pytest.raises(ValueError, match="outside"):
        env.configure_speed(eval_target_speed=0.0)
    with pytest.raises(ValueError, match="surge limits"):
        env.configure_speed(initial_speed_range=(0.0, high + 0.5))
    with pytest.raises(ValueError, match="low <= high"):
        env.configure_speed(target_speed_range=(4.0, 2.0))
    with pytest.raises(ValueError, match="start < end"):
        env.configure_speed(target_speed_stretches=((100.0, 100.0, 2.0),))
    with pytest.raises(ValueError, match="triples"):
        env.configure_speed(target_speed_stretches=((100.0, 3.0),))
    with pytest.raises(ValueError, match="outside"):
        env.configure_speed(target_speed_stretches=((0.0, 100.0, high + 1.0),))
    with pytest.raises(ValueError, match="ramp"):
        env.configure_speed(target_speed_ramp_down_m=-1.0)
    assert env.target_speed_range is None and env.target_speed_stretches is None   # nothing changed


def test_fh_keeps_its_own_start_speed():
    """
    With FH only the target is drawn; the start speed stays initial_speed (FH's state).
    """

    from fw.environments.py_sim_env import PySimEnv
    from test_fh_wind_current import _FakeEnvBridge

    env = PySimEnv(dynamics_model=Model.FH_TABULAR, ship_model=ShipModel.MYZAKO_37,
                   fh_bridge=_FakeEnvBridge(random_wind=False))
    env.configure_speed(target_speed_range=(2.0, 4.5), initial_speed_range=(1.0, 4.5))
    for _ in range(5):
        assert env._draw_episode_speeds() == env.initial_speed
        assert 2.0 <= env.target_speed <= 4.5


def test_evaluation_mode_uses_a_fixed_start_and_the_eval_target():
    """
    evaluation_mode: start at initial_speed, target eval_target_speed; leaving the
    context restores the training draws.
    """

    from fw.environments.evaluation_mode import evaluation_mode

    env = _training_env()
    env.initial_speed = 3.0
    with evaluation_mode([env, None, object()]):
        for seed in range(3):
            env.reset(seed=seed)
            assert env.target_speed == 4.0 and env.phys_sim.state.u == 3.0
    assert env.evaluation_mode is False
    env.reset(seed=0)
    assert env.target_speed != 4.0


def _stretch_env(start_pos, target_pos):
    """
    PySimEnv in evaluation_mode on the default trajectory between two positions,
    with a 2.5 m/s stretch starting 100 m ahead of the ship (sailing direction).
    """

    from fw.environments.py_sim_env import PySimEnv

    env = PySimEnv(time_step=2.0, max_steps=50, start_pos=start_pos, target_pos=target_pos,
                   dynamics_model=Model.FOSSEN, ship_model=ShipModel.MYZAKO_37)
    env.reset(seed=0)
    d0 = env.trajectory_distance(env.ship_pos)
    ahead = (d0 + 100.0, d0 + 2000.0) if env._sailing_sign > 0 else (d0 - 2000.0, d0 - 100.0)
    env.configure_speed(target_speed_stretches=((ahead[0], ahead[1], 2.5),),
                        target_speed_ramp_down_m=400.0, target_speed_ramp_up_m=200.0)
    env.evaluation_mode = True
    env.reset(seed=0)
    return env


@pytest.mark.parametrize("forward", [True, False])
def test_stretches_follow_the_ship_in_its_sailing_direction(forward):
    """
    In evaluation_mode the target follows the stretches at the ship's position,
    updated every step; the ramp before a slower stretch is the slow-down ramp
    in the sailing direction, also when the trajectory CSV is sailed backwards.
    """

    from fw.environments.speed_stretches import stretch_target_speed

    env = _stretch_env(START, TARGET) if forward else _stretch_env(TARGET, START)
    assert env._sailing_sign == (1.0 if forward else -1.0)

    def expected():
        """
        Target at the ship's current position in the sailing direction.
        """

        position = env._sailing_sign * env.trajectory_distance(env.ship_pos)
        return stretch_target_speed(position, env._sailing_stretches, 400.0, 200.0, 4.0)

    assert env.target_speed == pytest.approx(4.0 - 1.5 * 300.0 / 400.0, abs=0.05)   # 100 m into the 400 m ramp
    for _ in range(5):
        _, _, _, _, info = env.step(np.array([0.0, 1.0], dtype=np.float32))
        assert info["target_speed"] == pytest.approx(expected())


def test_backward_sailing_ramps_lie_before_and_after_in_the_sailing_direction():
    """
    Sailing the trajectory CSV backwards, the slow-down ramp lies at larger CSV
    distances (before the stretch) and the speed-up ramp at smaller ones (after it).
    """

    env = _env_between(TARGET, START)
    assert env._sailing_sign == -1.0
    length = env._trajectory_line.length
    a, b = 0.4 * length, 0.5 * length
    env.configure_speed(target_speed_stretches=((a, b, 2.5),), target_speed_ramp_down_m=400.0,
                        target_speed_ramp_up_m=200.0)

    def target_at(distance):
        """
        Evaluation target with the ship on the trajectory at a CSV distance.
        """

        point = env._trajectory_line.interpolate(distance)
        env.ship_pos = np.array([point.x, point.y], dtype=np.float32)
        return env._evaluation_target_speed()

    assert target_at(b + 500.0) == 4.0
    assert target_at(b + 200.0) == pytest.approx(3.25)          # halfway down the 400 m slow-down ramp
    assert target_at(0.5 * (a + b)) == 2.5
    assert target_at(a - 100.0) == pytest.approx(3.25)          # halfway up the 200 m speed-up ramp
    assert target_at(a - 300.0) == 4.0


def _env_between(start_pos, target_pos):
    """
    Small Fossen/Myzako PySimEnv between two positions.
    """

    from fw.environments.py_sim_env import PySimEnv

    return PySimEnv(time_step=2.0, max_steps=50, start_pos=start_pos, target_pos=target_pos,
                    dynamics_model=Model.FOSSEN, ship_model=ShipModel.MYZAKO_37)


def test_far_from_the_stretches_the_target_is_eval_target_speed():
    """
    Outside the stretches and their ramps: eval_target_speed.
    """

    env = _env()
    env.reset(seed=0)
    d0 = env.trajectory_distance(env.ship_pos)
    env.configure_speed(target_speed_stretches=((d0 + 5000.0, d0 + 6000.0, 2.0),), eval_target_speed=3.5)
    env.evaluation_mode = True
    env.reset(seed=0)
    assert env.target_speed == 3.5


def test_stretch_ramps_lie_outside_the_stretch_with_their_own_lengths():
    """
    Full speed inside the stretch; slowing down over ramp_down_m before it,
    speeding up over ramp_up_m after it; base speed beyond; 0 gives steps.
    """

    from fw.environments.speed_stretches import resolve_stretches, stretch_target_speed

    stretches = resolve_stretches([(1000.0, 2000.0, 2.0)])
    speed = lambda d, down=500.0, up=200.0: stretch_target_speed(d, stretches, down, up, 4.0)   # noqa: E731
    assert speed(400.0) == 4.0 and speed(500.0) == 4.0
    assert speed(750.0) == pytest.approx(3.0) and speed(1000.0) == 2.0
    assert speed(1500.0) == 2.0 and speed(2000.0) == 2.0
    assert speed(2100.0) == pytest.approx(3.0) and speed(2200.0) == 4.0
    assert speed(999.0, down=0.0) == 4.0 and speed(1000.0, down=0.0) == 2.0

    faster = resolve_stretches([(1000.0, 2000.0, 4.5)])         # a faster stretch: up before, down after
    assert stretch_target_speed(900.0, faster, 500.0, 200.0, 4.0) == pytest.approx(4.25)
    assert stretch_target_speed(2250.0, faster, 500.0, 200.0, 4.0) == pytest.approx(4.25)


def test_close_stretches_ramp_into_each_other_and_overlaps_take_the_lowest_speed():
    """
    A gap shorter than the two ramps ramps directly between the two speeds; a
    long gap returns to the base speed; overlaps take the lowest speed; touching
    stretches change speed at the boundary.
    """

    from fw.environments.speed_stretches import resolve_stretches, stretch_target_speed

    close = resolve_stretches([(1000.0, 2000.0, 2.0), (2400.0, 3000.0, 3.0)])
    assert stretch_target_speed(2200.0, close, 500.0, 500.0, 4.0) == pytest.approx(2.5)
    far = resolve_stretches([(1000.0, 2000.0, 2.0), (4000.0, 5000.0, 3.0)])
    assert stretch_target_speed(3000.0, far, 500.0, 500.0, 4.0) == 4.0
    assert stretch_target_speed(3750.0, far, 500.0, 500.0, 4.0) == pytest.approx(3.5)

    overlap = resolve_stretches([(1000.0, 3000.0, 3.0), (2000.0, 4000.0, 2.0)])
    assert overlap == [(1000.0, 2000.0, 3.0), (2000.0, 4000.0, 2.0)]
    assert resolve_stretches([(0.0, 100.0, 2.0), (50.0, 300.0, 2.0)]) == [(0.0, 300.0, 2.0)]
    assert resolve_stretches([(500.0, 600.0, 3.0), (0.0, 100.0, 2.0)]) == [(0.0, 100.0, 2.0), (500.0, 600.0, 3.0)]


def test_trajectory_distance_is_measured_from_the_first_csv_point():
    """
    Distance 0 at the trajectory CSV's first point, its length at the last.
    """

    env = _env()
    coords = np.asarray(env._trajectory_line.coords)
    assert env.trajectory_distance(coords[0]) == pytest.approx(0.0)
    assert env.trajectory_distance(coords[-1]) == pytest.approx(env._trajectory_line.length)


def test_evaluation_mode_is_set_during_episode_collection(monkeypatch):
    """
    EpisodeCollector.collect runs its episodes in evaluation_mode and restores it.
    """

    from fw.postprocessing.episode_collector import EpisodeCollector

    env = _training_env()
    collector = EpisodeCollector.__new__(EpisodeCollector)
    collector._env, collector._ship_ids = env, ["ship_0"]
    modes = []
    monkeypatch.setattr(collector, "_run_episode", lambda episode, live: modes.append(env.evaluation_mode) or {})
    collector.collect(num_episodes=2)
    assert modes == [True, True] and env.evaluation_mode is False


def test_profile_applies_ranges_and_a_set_initial_speed_wins(caplog):
    """
    EnvApplier passes the scenario's settings; a fixed initial_speed disables the
    start-speed range; fixed thrust only warns.
    """

    from fw.configuration.config_profile import (ProfileRegistry, ScenarioConfig, ThrustConfig, ThrustMode)
    from fw.configuration.profile_applier import apply_profile

    env = _env()
    apply_profile(ProfileRegistry.get("default_profile"), env=env)
    assert env.target_speed_range == (2.0, 4.5) and env.initial_speed_range == (0.0, 4.5)
    assert env.eval_target_speed == 4.0 and env.target_speed_stretches is None
    assert env.target_speed_ramp_down_m == 600.0 and env.target_speed_ramp_up_m == 350.0

    fixed = ProfileRegistry.get("default_profile").with_overrides(
        scenario=ScenarioConfig(initial_speed=1.5, target_speed_stretches=((0.0, 1000.0, 2.0),),
                                target_speed_ramp_down_m=300.0, target_speed_ramp_up_m=100.0),
        thrust=ThrustConfig(mode=ThrustMode.FIXED, fixed_value=0.5),
    )
    with caplog.at_level(logging.WARNING):
        apply_profile(fixed, env=env)
    assert env.initial_speed == 1.5 and env.initial_speed_range is None
    assert env.target_speed_stretches == [(0.0, 1000.0, 2.0)]
    assert env.target_speed_ramp_down_m == 300.0 and env.target_speed_ramp_up_m == 100.0
    assert any("cannot follow the target speed" in r.getMessage() for r in caplog.records)
    env.reset(seed=0)
    assert env.phys_sim.state.u == 1.5


def test_profile_speed_settings_round_trip_and_older_json_gets_defaults():
    """
    The settings survive JSON; a profile without them gets the defaults; null disables a range.
    """

    from fw.configuration.config_profile import ScenarioConfig, VesselProfile

    profile = VesselProfile(name="p", scenario=ScenarioConfig(
        target_speed_range=(2.5, 4.0), initial_speed_range=None, eval_target_speed=3.0,
        target_speed_stretches=((0.0, 500.0, 2.0), (900.0, 1200.0, 3.0)), target_speed_ramp_down_m=250.0,
        target_speed_ramp_up_m=150.0))
    again = VesselProfile.from_json(profile.to_json())
    assert again == profile
    assert json.loads(profile.to_json())["scenario"]["target_speed_stretches"] == [[0.0, 500.0, 2.0],
                                                                                   [900.0, 1200.0, 3.0]]

    old = VesselProfile.from_dict({"name": "old", "scenario": {"initial_speed": None}})
    assert old.scenario == ScenarioConfig()
    assert old.scenario.target_speed_range == (2.0, 4.5) and old.scenario.initial_speed_range == (0.0, 4.5)
    off = VesselProfile.from_dict({"name": "off", "scenario": {"target_speed_range": None}})
    assert off.scenario.target_speed_range is None


def test_block_overrides_set_the_speed_stretches():
    """
    A pipeline block's profile_overrides reach the scenario speed settings.
    """

    from fw.configuration.config_profile import ProfileRegistry, VesselProfile
    from fw.scheduling.pipeline_env import _deep_merge

    base = ProfileRegistry.get("default_profile")
    merged = _deep_merge(base.to_dict(), {"scenario": {"target_speed_stretches": [[8000, 9200, 2.5]],
                                                       "eval_target_speed": 3.5}})
    profile = VesselProfile.from_dict(merged)
    profile.validate()
    assert profile.scenario.target_speed_stretches == ((8000, 9200, 2.5),)
    assert profile.scenario.eval_target_speed == 3.5
    assert profile.scenario.target_speed_ramp_down_m == 600.0 and profile.scenario.target_speed_ramp_up_m == 350.0
    assert profile.scenario.target_speed_range == (2.0, 4.5)


@pytest.mark.parametrize("scenario, message", [
    ({"target_speed_range": [0.0, 4.0]}, "must be positive"),
    ({"target_speed_range": [4.0, 2.0]}, "low <= high"),
    ({"initial_speed_range": [-1.0, 2.0]}, "non-negative"),
    ({"target_speed_range": 3.0}, "tuple"),
    ({"eval_target_speed": 0.0}, "eval_target_speed"),
    ({"target_speed_stretches": [[0.0, 3.0]]}, r"\(start, end, speed\)"),
    ({"target_speed_stretches": []}, "use None"),
    ({"target_speed_stretches": [[10.0, 5.0, 2.0]]}, "start < end"),
    ({"target_speed_stretches": [[0.0, 5.0, -2.0]]}, "positive"),
    ({"target_speed_ramp_down_m": -1.0}, "ramp"),
    ({"target_speed_ramp_up_m": float("nan")}, "ramp"),
])
def test_profile_validation_refuses_bad_speed_settings(scenario, message):
    """
    VesselProfile.validate lists invalid speed settings.
    """

    from fw.configuration.config_profile import VesselProfile

    profile = VesselProfile.from_dict({"name": "bad", "scenario": scenario})
    with pytest.raises(ValueError, match=message):
        profile.validate()


def test_multisimenv_info_and_an_env_listed_twice_in_evaluation_mode():
    """
    No target_speed in the info of an unobserving env; MultiSimEnv refuses
    observing sub-envs; an env listed twice gets its mode back.
    """

    from fw.environments.evaluation_mode import evaluation_mode
    from fw.environments.multi_sim_env import MultiSimEnv

    plain = _env(observe_target_speed=False)
    plain.reset(seed=0)
    _, _, _, _, info = plain.step(np.zeros(2, dtype=np.float32))
    assert "target_speed" not in info
    with pytest.raises(ValueError, match="must not observe the target speed"):
        MultiSimEnv([_env(), _env()])

    env = _env()
    with evaluation_mode([env, env]):
        assert env.evaluation_mode
    assert env.evaluation_mode is False


def test_builtin_profiles_and_skipped_settings_are_logged(caplog):
    """
    UA starts at 0 m/s, UGent draws its start speed, B01 has no ranges and a
    model-scale target; an env without the feature logs that the settings are not used.
    """

    from fw.configuration.config_profile import ProfileRegistry
    from fw.configuration.profile_applier import apply_profile

    ua = ProfileRegistry.get("uantwerp_surrogate_profile").scenario
    assert ua.initial_speed_range is None and ua.target_speed_range == (2.0, 4.5)
    ugent = ProfileRegistry.get("ugent_surrogate_profile").scenario
    assert ugent.initial_speed is None and ugent.initial_speed_range == (0.0, 4.5)
    b01 = ProfileRegistry.get("ugent_b01_surrogate_profile").scenario
    assert b01.initial_speed_range is None and b01.target_speed_range is None and b01.eval_target_speed == 0.8

    with caplog.at_level(logging.INFO):
        apply_profile(ProfileRegistry.get("default_profile"), env=_env(observe_target_speed=False))
    assert any("does not observe the target speed" in r.getMessage() for r in caplog.records)


def test_a_drawn_start_speed_without_steady_thrust_is_not_a_warning(caplog):
    """
    Fossen has no steady thrust at low speeds: a drawn start speed there logs at
    debug level, not as a warning.
    """

    env = _env()
    env.configure_speed(initial_speed_range=(0.5, 0.5))
    with caplog.at_level(logging.DEBUG):
        env.reset(seed=0)
    messages = [r for r in caplog.records if "holds" in r.getMessage()]
    assert messages and all(r.levelno == logging.DEBUG for r in messages)


def test_start_speed_is_not_drawn_where_no_thrust_can_hold_it(caplog):
    """
    Dynamics that derive no steady thrust (UAntwerp surrogate) start at
    initial_speed despite initial_speed_range, logged once; a set initial_thrust
    allows the draw.
    """

    env = _training_env()
    env.dynamics.supports_steady_thrust = False                 # as the UAntwerp surrogate
    with caplog.at_level(logging.INFO):
        for seed in range(3):
            env.reset(seed=seed)
            assert env.phys_sim.state.u == env.initial_speed == 0.0
            assert 2.0 <= env.target_speed <= 4.5
    assert sum("initial_speed_range is not used" in r.getMessage() for r in caplog.records) == 1

    env.initial_thrust = env.ship.specifications.max_thrust
    env.reset(seed=0)
    assert env.phys_sim.state.u > 0.0


def test_b01_profile_applies_to_a_model_scale_env():
    """
    The B01 profile's speed settings fit a model-scale env (towing-tank stand-in).
    """

    from fw.configuration.config_profile import ProfileRegistry
    from fw.configuration.profile_applier import apply_profile
    from fw.environments.py_sim_env import PySimEnv

    class _ModelScalePySimEnv(PySimEnv):
        """
        PySimEnv that accepts model-scale ships (stand-in for the towing-tank env).
        """

        SUPPORTS_MODEL_SCALE_SHIPS = True

    env = _ModelScalePySimEnv(dynamics_model=Model.UGENT_B01_SURROGATE, ship_model=ShipModel.B01,
                              ugent_b01_surrogate_config={"ukc_percent": 153})
    apply_profile(ProfileRegistry.get("ugent_b01_surrogate_profile"), env=env)
    env.reset(seed=0)
    assert env.target_speed == 0.8 and env.phys_sim.state.u == 0.8


def test_stretches_beyond_the_trajectory_are_warned_about(caplog):
    """
    A stretch starting past the trajectory's end never applies: warned.
    """

    env = _env()
    beyond = env._trajectory_line.length + 100.0
    with caplog.at_level(logging.WARNING):
        env.configure_speed(target_speed_stretches=((beyond, beyond + 500.0, 2.5),))
    assert any("beyond the trajectory length" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("manager", ["agent_manager", "agent_manager_simple"])
def test_a_policy_of_another_size_is_an_error_level_fallback(tmp_path, manager, monkeypatch, caplog):
    """
    Training with a policy of another observation size starts fresh, logged at
    error level (not a silent restart).
    """

    import importlib
    from fw.configuration.config import PolicyStrategy
    from fw.policies.ppo_policy import PPOPolicy

    PPOPolicy(13, 2, "cpu").save(str(tmp_path / "old_PPO_policy"))
    module = importlib.import_module(f"fw.scheduling.{manager}")
    cls = module.AgentManager if manager == "agent_manager" else module.AgentManagerSimple
    monkeypatch.setattr(module, "apply_profile", lambda *a, **k: None)
    mgr = cls.__new__(cls)
    mgr._agent, mgr._agent_type, mgr._profile = None, "PPO", None
    mgr._hyperparameters = {"model_dir": str(tmp_path)}
    with caplog.at_level(logging.WARNING):
        mgr.set_environment(_env(), PolicyStrategy.REUSE_OTHER_POLICY, "old")
    assert mgr._agent.policy.input_dim == 14
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert errors and "FRESH policy" in errors[0].getMessage()
