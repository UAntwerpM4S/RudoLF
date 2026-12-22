"""
The config key 'colav_profile': the Western Scheldt COLAV envs use PySimEnv's
path-following part ("default") or the one existing COLAV policies were trained with
("legacy", fw.environments.colav.legacy_profile).
"""

import json
import copy
import pytest
import numpy as np

from fw.ships.ship_factory import ShipModel
from fw.dynamics.dynamics_model import Model
from fw.scheduling.run_loader import PipelineSpecError, load_pipeline_spec
from fw.environments.py_sim_colav_env import PySimColavLegacyPolarEnv, PySimColavPolarEnv

START = np.array([2245.0, -47.0], dtype=np.float32)
TARGET = np.array([-1559.0, 11990.0], dtype=np.float32)
COLAV_ENV_NAMES = ("PySimColavEnv", "MultiPolicyColavEnv")


def _env(cls, **kwargs):
    """
    A small COLAV env (Fossen Myzako unless given otherwise).
    """

    settings = dict(dynamics_model=Model.FOSSEN, ship_model=ShipModel.MYZAKO_37)
    return cls(time_step=1.0, max_steps=200, ship_pos=START, target_pos=TARGET, **{**settings, **kwargs})


def _framework_config(**overrides):
    """
    config.py's settings on Fossen Myzako and the default COLAV profile, with overrides.
    """

    from fw.configuration.config import load_config_parameters

    config = load_config_parameters()
    config.update(ship_model=ShipModel.MYZAKO_37, dynamics_model=Model.FOSSEN, colav_profile="default")
    config.update(overrides)
    return config


def _build(env_name, config):
    """
    The gym env the factory wrapper builds from a framework config.
    """

    from fw.configuration import env_factory

    return env_factory.ENVIRONMENT_CLASSES[env_name](
        env_name, env_factory.ENVIRONMENT_CONFIG_BUILDERS[env_name](config)).gym_env


@pytest.mark.parametrize("env_name", COLAV_ENV_NAMES)
def test_factory_builds_the_configured_profile(env_name):
    """
    Without the key the default profile is built; the legacy observation is 1 feature shorter.
    """

    config = _framework_config()
    config.pop("colav_profile")
    default = _build(env_name, config)
    legacy = _build(env_name, _framework_config(colav_profile="legacy"))
    assert type(default) is PySimColavPolarEnv and type(legacy) is PySimColavLegacyPolarEnv
    assert default.observation_space.shape[0] == legacy.observation_space.shape[0] + 1


def test_unknown_profile_is_refused():
    """
    A typo in colav_profile fails when the config is read.
    """

    from fw.configuration.env_factory import build_colav_config

    for bad in ("Legacy", None, {}):
        with pytest.raises(ValueError, match="colav_profile"):
            build_colav_config(_framework_config(colav_profile=bad))


def test_checks_and_reward_weights_reach_the_default_profile_only():
    """
    PySimEnv's termination switches and reward weights apply to the default profile; the
    legacy profile keeps its checks and its reward.
    """

    settings = dict(enable_bank_collision_check=False, reward_weights={"cross_track": -1.0})
    default = _build("PySimColavEnv", _framework_config(**settings))
    legacy = _build("PySimColavEnv", _framework_config(colav_profile="legacy", **settings))
    assert not default.enable_bank_collision_check and legacy.enable_bank_collision_check
    assert default.reward_calculator.reward_weights["cross_track"] == -1.0

    inputs = dict(velocity=3.0, target_velocity=4.0, heading_error=0.1, cross_track_error=20.0, rudder_change=0.0,
                  max_rudder_change=0.1, rudder_angle=0.0, thrust_change=0.0, max_thrust_change=0.1)
    for env in (default, legacy):
        env.reset(seed=0)
    plain = _env(PySimColavPolarEnv)
    assert legacy._path_following_reward(**inputs) == pytest.approx(plain._path_following_reward(**inputs), abs=1e-9)
    assert default._path_following_reward(**inputs) < plain._path_following_reward(**inputs) - 1.0


def _steps_until_the_end(env, limit=600):
    """
    (steps, inside the river at the end) of an episode that turns away from the path at full thrust.
    """

    env.reset(seed=0)
    for step in range(1, limit + 1):
        _, _, terminated, truncated, _ = env.step(np.array([-0.3, 1.0], dtype=np.float32))
        if terminated or truncated:
            break
    return step, env.ship_in_open_water(env.ship_pos)


def test_disabled_bank_check_lets_the_ship_cross_the_bank():
    """
    With enable_bank_collision_check off, a default COLAV episode goes on past the bank, as
    long as PySimEnv's; with it on, both end at the bank.
    """

    from fw.environments.py_sim_env import PySimEnv

    lengths = {}
    for enabled in (True, False):
        colav = _env(PySimColavPolarEnv, enable_obstacles=False, random_segment_start=False,
                     enable_bank_collision_check=enabled)
        path = PySimEnv(time_step=1.0, max_steps=200, start_pos=START, target_pos=TARGET,
                        ship_model=ShipModel.MYZAKO_37, enable_bank_collision_check=enabled)
        for env in (colav, path):
            env.enable_smoothing = False
        colav_end = _steps_until_the_end(colav)
        assert colav_end == _steps_until_the_end(path)
        lengths[enabled] = colav_end[0]
    assert lengths[False] > lengths[True]


@pytest.mark.parametrize("cls, has_banks", [(PySimColavPolarEnv, True), (PySimColavLegacyPolarEnv, False)])
def test_ugent_bank_forces_only_with_the_default_profile(cls, has_banks):
    """
    The default profile passes its own bank distances to the UGent surrogate, also after a deep copy.
    """

    env = _env(cls, dynamics_model=Model.UGENT_SURROGATE, ship_model=ShipModel.TRIPOLI_38,
               ugent_surrogate_config={"ukc_percent": 363})
    for e in (env, copy.deepcopy(env)):
        provider = e.dynamics._bank_distance_provider
        assert (provider is not None) == has_banks
        assert provider is None or provider.__self__ is e


@pytest.mark.parametrize("cls", [PySimColavPolarEnv, PySimColavLegacyPolarEnv])
def test_random_segment_start_and_episode_step(cls):
    """
    Both profiles start on random path segments, heading along them, with the episode step counter at 0.
    """

    env = _env(cls, random_segment_start=True)
    starts = set()
    for seed in range(8):
        env.reset(seed=seed)
        assert env._episode_step == 0
        assert (env.phys_sim.state.x, env.phys_sim.state.y) == pytest.approx(
            tuple(env.checkpoints[env.checkpoint_index - 1]["pos"]))
        assert env._los_guidance_idx >= env.checkpoint_index
        starts.add(env.checkpoint_index)
        env.step(np.zeros(2, dtype=np.float32))
        assert env._episode_step == 1
    assert len(starts) > 1


def _start_segments(env, seeds):
    """
    Index of the path segment each seed's episode starts on, checking that position,
    previous position, checkpoint index and heading belong to that segment.
    """

    segments = []
    for seed in seeds:
        env.reset(seed=seed)
        k = env.checkpoint_index - 1
        start, end = env.checkpoints[k]["pos"], env.checkpoints[k + 1]["pos"]
        np.testing.assert_array_equal(env.ship_pos, start)
        np.testing.assert_array_equal(env.previous_ship_pos, start)
        assert env.phys_sim.state.heading == pytest.approx(float(np.arctan2(*(end - start)[::-1])), abs=1e-5)
        segments.append(k)
    return segments


@pytest.mark.parametrize("cls", [PySimColavPolarEnv, PySimColavLegacyPolarEnv])
def test_random_start_covers_exactly_the_eligible_segments(cls):
    """
    With 3 eligible segments, the first and the last eligible one both occur and no later one does.
    """

    env = _env(cls, random_segment_start=True)
    env.skip_tail_segments = len(env.checkpoints) - 1 - 3
    assert set(_start_segments(env, range(40))) == {0, 1, 2}


@pytest.mark.parametrize("cls", [PySimColavPolarEnv, PySimColavLegacyPolarEnv])
@pytest.mark.parametrize("eligible", [1, 0, -4])
def test_random_start_on_a_short_path_uses_the_path_start(cls, eligible):
    """
    One eligible segment, none, or more segments to skip than the path has: the episode
    starts at the path start.
    """

    env = _env(cls, random_segment_start=True)
    env.skip_tail_segments = len(env.checkpoints) - 1 - eligible
    assert set(_start_segments(env, range(5))) == {0}
    np.testing.assert_array_equal(env.ship_pos, START)


@pytest.mark.parametrize("cls", [PySimColavPolarEnv, PySimColavLegacyPolarEnv])
def test_random_start_is_reproducible(cls):
    """
    The same seeds give the same start segments, also in a new env.
    """

    seeds = range(10)
    first = _env(cls, random_segment_start=True)
    segments = _start_segments(first, seeds)
    assert len(set(segments)) > 1
    assert _start_segments(first, seeds) == segments
    assert _start_segments(_env(cls, random_segment_start=True), seeds) == segments


@pytest.mark.parametrize("cls", [PySimColavPolarEnv, PySimColavLegacyPolarEnv])
@pytest.mark.parametrize("model", [Model.UANTWERP, Model.FH_TABULAR])
def test_unsupported_dynamics_are_refused(cls, model):
    """
    PySimEnv supports these models, the COLAV envs do not yet.
    """

    with pytest.raises(RuntimeError, match="does not support"):
        _env(cls, dynamics_model=model)


def test_wind_and_current_slots_are_zero():
    """
    wind/current add 2 zero slots each to both profiles' path-following part.
    """

    for cls in (PySimColavPolarEnv, PySimColavLegacyPolarEnv):
        plain, slots = _env(cls), _env(cls, wind=True, current=True)
        slots.reset(seed=0)
        n = len(cls.OBSERVATION.FEATURES)
        assert slots.observation_space.shape[0] == plain.observation_space.shape[0] + 4
        assert not slots._get_obs()[n:n + 4].any()


def _spec(tmp_path, **block):
    """
    Path of a one-block pipeline spec.
    """

    path = tmp_path / "spec.json"
    path.write_text(json.dumps({"blocks": [{"name": "b", "profile": "default_profile", "action": "train",
                                            "ship_model": "MYZAKO_37", "dynamics_model": "FOSSEN", **block}]}))
    return str(path)


def test_pipeline_block_selects_the_profile(tmp_path):
    """
    A block's colav_profile replaces config.py's, is recorded with the run and builds that env.
    """

    from fw.scheduling import pipeline_env

    block = load_pipeline_spec(_spec(tmp_path, env_type="PySimColavEnv", colav_profile="legacy")).blocks[0]
    config = pipeline_env.block_framework_config(block, pipeline_env.resolve_block_profile(block))
    assert pipeline_env.describe_block_config(block, config)["colav_profile"] == "legacy"
    env, _ = pipeline_env.build_block_environment(block, config)
    assert type(env.gym_env) is PySimColavLegacyPolarEnv


@pytest.mark.parametrize("block", [{"env_type": "PySimColavEnv", "colav_profile": "old"},
                                   {"env_type": "PySimEnv", "colav_profile": "legacy"}])
def test_pipeline_refuses_a_wrong_profile(tmp_path, block):
    """
    An unknown profile, or the key on an env that does not read it, fails when the spec is loaded.
    """

    with pytest.raises(PipelineSpecError, match="colav_profile"):
        load_pipeline_spec(_spec(tmp_path, **block))


def test_legacy_profile_raises_where_the_default_one_adapts():
    """
    Legacy: a value outside the log scale's range raises, and so does a start at the path's last
    point without a target; the default profile clamps, and walks the path back.
    """

    path = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    with pytest.raises(ValueError):
        PySimColavLegacyPolarEnv._logarithmic_scaling(11.0, (0.0, 10.0), 5.0)
    with pytest.raises(ValueError):
        PySimColavLegacyPolarEnv._reduce_path(path, path[-1])
    assert PySimColavPolarEnv._logarithmic_scaling(11.0, (0.0, 10.0), 5.0) == pytest.approx(1.0)
    np.testing.assert_array_equal(PySimColavPolarEnv._reduce_path(path, path[-1]), path[:2][::-1])


@pytest.mark.parametrize("cls", [PySimColavPolarEnv, PySimColavLegacyPolarEnv])
@pytest.mark.parametrize("offset, turn, ends", [(690.0, 0.0, False), (710.0, 0.0, True),
                                                (0.0, 1.5, False), (0.0, 1.65, True)])
def test_western_scheldt_termination_limits(cls, offset, turn, ends):
    """
    An episode ends beyond 700 m cross-track error, or at a heading change over 90 degrees in one step.
    """

    env = _env(cls, enable_obstacles=False, random_segment_start=False)
    env.reset(seed=0)
    env.enable_bank_collision_check = False
    start, end = env.checkpoints[0]["pos"], env.checkpoints[1]["pos"]
    along = (end - start) / np.linalg.norm(end - start)
    env.ship_pos = (start + 50.0 * along + offset * np.array([-along[1], along[0]])).astype(np.float32)
    env.previous_ship_pos = env.ship_pos.copy()
    env.previous_heading = env.phys_sim.state.heading - turn
    assert env._calculate_reward()[1] is ends


@pytest.mark.parametrize("cls", [PySimColavPolarEnv, PySimColavLegacyPolarEnv])
def test_deep_copy_continues_like_the_original(cls):
    """
    Training workers are deep copies: a copy steps exactly like the env it was copied from.
    """

    env = _env(cls)
    env.reset(seed=3)
    clone = copy.deepcopy(env)
    for _ in range(20):
        action = np.array([0.2, 0.5], dtype=np.float32)
        np.testing.assert_array_equal(env.step(action)[0], clone.step(action)[0])


def test_legacy_profile_keeps_the_original_names():
    """
    Plot files and summaries are named after env_name / type_name: the same as before the profiles.
    """

    env = _env(PySimColavLegacyPolarEnv)
    assert env.env_name == env.type_name == env.training_name == "PySimColavPolarEnv"


def test_legacy_profile_ignores_any_initial_speed():
    """
    A speed above the surge limits is ignored by the legacy profile and refused by the default one.
    """

    env = _env(PySimColavLegacyPolarEnv)
    env.initial_speed = 50.0
    env.reset(seed=0)
    assert env.phys_sim.state.u == 0.0
    with pytest.raises(ValueError, match="surge limits"):
        _env(PySimColavPolarEnv).initial_speed = 50.0
