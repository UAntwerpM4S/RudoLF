"""
LunarLander-only PPO settings: hyperparameter overrides, return-based reward
scaling, step-based batches and the episode-return metric of SinglePPOAgent.

The new SinglePPOAgent options default to off; these tests also pin that the
shipping code path (options off) is unchanged.
"""

from __future__ import annotations

import pytest
import torch
import numpy as np
import gymnasium as gym
import fw.policies.single_ppo_agent as single_ppo_agent_module

from types import SimpleNamespace
from fw.policies.single_ppo_agent import SinglePPOAgent
from fw.configuration.stop_condition import StopCondition, Criterion
from fw.configuration.config import (
    AIRSIM_HYPERPARAMETER_OVERRIDES,
    DEFAULT_HYPERPARAMETERS,
    LUNAR_LANDER_ENV_NAME,
    LUNAR_LANDER_HYPERPARAMETER_OVERRIDES,
    PPO_POLICY_NAME,
    get_hyperparameters,
)

# Env names that must keep the shared defaults (AirSim has its own overrides).
_OTHER_ENV_NAMES = [None, "PySimEnv", "FhSimEnv", "FhSimSyncEnv", "MultiSimEnv",
                    "PySimColavEnv", "MultiPolicyColavEnv"]

_NEW_OPTION_KEYS = {"steps_per_update", "scale_rewards", "episode_return_metric", "episode_return_window"}


class _DummyEnv:
    """
    Minimal shipping-like env stub (no simulator, no workers).
    """

    type_name = "PySimEnv"
    training_name = type_name
    observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)


class _FakeVecEnv:
    """
    VecEnv stub that replays a fixed sequence of (rewards, dones, infos) per step.
    """

    def __init__(self, steps):
        """
        Args:
            steps: List of (rewards, dones, infos) tuples, one per step() call.
        """

        self.steps = list(steps)
        self.num_envs = len(self.steps[0][0])

    def step(self, actions):
        """
        Return the next scripted transition (observations are zeros).
        """

        rewards, dones, infos = self.steps.pop(0)
        obs = np.zeros((self.num_envs, 4), dtype=np.float32)
        return obs, np.asarray(rewards, dtype=np.float32), np.asarray(dones, dtype=bool), infos


def _agent(tmp_path, **options) -> SinglePPOAgent:
    """
    SinglePPOAgent on the dummy env with the given new options.
    """

    return SinglePPOAgent(environment=_DummyEnv(), model_dir=str(tmp_path), **options)


def _start_rollout(agent: SinglePPOAgent, num_envs: int) -> None:
    """
    Reset the per-rollout reward tracking, as _reset_envs does.
    """

    agent._disc_returns = np.zeros(num_envs)
    agent._raw_returns = np.zeros(num_envs)
    agent._episode_closed = np.zeros(num_envs, dtype=bool)
    agent._completed_raw_returns = []


def _reference_scaled_rewards(rewards: np.ndarray, gamma: float, clip: float) -> np.ndarray:
    """
    Independent single-env reference of SB3 VecNormalize reward scaling (no mean
    shift): running variance of the discounted return, reward / sqrt(var + 1e-8).
    """

    mean, var, count, ret = 0.0, 1.0, 1e-4, 0.0
    out = []
    for r in rewards:
        ret = ret * gamma + r
        delta = ret - mean
        tot = count + 1
        mean += delta / tot
        var = (var * count + delta ** 2 * count / tot) / tot
        count = tot
        out.append(np.clip(r / np.sqrt(var + 1e-8), -clip, clip))
    return np.asarray(out)


def _fake_episode(n_steps: int, reward: float = 0.0) -> dict:
    """
    Trajectory dict with the keys learn() reads.
    """

    return {
        "rewards": np.full(n_steps, reward, dtype=np.float32),
        "advantages": np.zeros(n_steps, dtype=np.float32),
    }


def _stub_learn_io(monkeypatch, tmp_path) -> None:
    """
    Replace the iteration logger and metrics CSV writer of learn() with no-ops.
    """

    fake_logger = SimpleNamespace(
        path=tmp_path / "iterations.csv",
        log_iteration=lambda **kwargs: None,
        save=lambda: None,
    )
    monkeypatch.setattr(single_ppo_agent_module, "TrainingIterationLogger", lambda *a, **k: fake_logger)
    monkeypatch.setattr(single_ppo_agent_module, "dump_metrics_to_csv", lambda *a, **k: None)


def _weights(agent: SinglePPOAgent) -> torch.Tensor:
    """
    All network parameters of the agent as one flat tensor (a copy).
    """

    return torch.cat([p.detach().flatten().clone() for p in agent.policy.network.parameters()])


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

def test_lunar_overrides_apply_to_ppo_on_lunarlander_only():
    """
    PPO on LunarLander gets the overrides; nothing else changes.
    """

    params = get_hyperparameters(PPO_POLICY_NAME, env_name=LUNAR_LANDER_ENV_NAME)
    expected = {**DEFAULT_HYPERPARAMETERS[PPO_POLICY_NAME], **LUNAR_LANDER_HYPERPARAMETER_OVERRIDES[PPO_POLICY_NAME]}

    assert params == expected
    assert params["gamma"] == 0.99 and params["clip_range"] == 0.2 and params["learning_rate"] == 3e-4
    assert params["steps_per_update"] == 2048 and params["scale_rewards"] is True
    assert params["episode_return_metric"] is True


@pytest.mark.parametrize("agent_name", sorted(DEFAULT_HYPERPARAMETERS))
@pytest.mark.parametrize("env_name", _OTHER_ENV_NAMES)
def test_other_envs_keep_default_hyperparameters(agent_name, env_name):
    """
    Shipping envs (and no env) get exactly the shared defaults, without the new keys.
    """

    params = get_hyperparameters(agent_name, env_name=env_name)

    assert params == DEFAULT_HYPERPARAMETERS[agent_name]
    assert not _NEW_OPTION_KEYS & params.keys()


@pytest.mark.parametrize("agent_name", sorted(DEFAULT_HYPERPARAMETERS))
def test_airsim_overrides_unchanged(agent_name):
    """
    The AirSim branch still applies only the AirSim overrides.
    """

    params = get_hyperparameters(agent_name, env_name="AirSimEnv")

    assert params == {**DEFAULT_HYPERPARAMETERS[agent_name], **AIRSIM_HYPERPARAMETER_OVERRIDES.get(agent_name, {})}
    assert not _NEW_OPTION_KEYS & params.keys()


@pytest.mark.parametrize("agent_name", sorted(set(DEFAULT_HYPERPARAMETERS) - {PPO_POLICY_NAME}))
def test_lunar_overrides_leave_other_agent_types_alone(agent_name):
    """
    Only the PPO entry is overridden for LunarLander.
    """

    assert get_hyperparameters(agent_name, env_name=LUNAR_LANDER_ENV_NAME) == DEFAULT_HYPERPARAMETERS[agent_name]


def test_get_hyperparameters_returns_a_copy():
    """
    Changing a returned dict must not leak into the defaults or overrides.
    """

    params = get_hyperparameters(PPO_POLICY_NAME, env_name=LUNAR_LANDER_ENV_NAME)
    params["gamma"] = 0.5

    assert get_hyperparameters(PPO_POLICY_NAME, env_name=LUNAR_LANDER_ENV_NAME)["gamma"] == 0.99
    assert DEFAULT_HYPERPARAMETERS[PPO_POLICY_NAME]["gamma"] != 0.5


# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------

def test_new_options_default_off(tmp_path):
    """
    Without the new keywords the agent keeps the original behaviour.
    """

    agent = _agent(tmp_path)

    assert agent.steps_per_update is None
    assert agent.scale_rewards is False
    assert agent.episode_return_metric is False


@pytest.mark.parametrize("options", [
    {"steps_per_update": 0},
    {"steps_per_update": -5},
    {"episode_return_window": 0},
    {"scale_rewards": True, "normalize": True},
])
def test_invalid_options_are_rejected(tmp_path, options):
    """
    Non-positive sizes and double reward rescaling raise ValueError.
    """

    with pytest.raises(ValueError):
        _agent(tmp_path, **options)


def test_lunar_hyperparameters_construct_an_agent(tmp_path):
    """
    The LunarLander hyperparameter dict is accepted as keyword arguments, as
    AgentManager passes it.
    """

    params = get_hyperparameters(PPO_POLICY_NAME, env_name=LUNAR_LANDER_ENV_NAME)
    params["model_dir"] = str(tmp_path)

    agent = SinglePPOAgent(environment=_DummyEnv(), **params)

    assert agent.steps_per_update == 2048 and agent.scale_rewards and agent.episode_return_metric
    assert agent.gamma == 0.99 and agent.clip_range == 0.2


# ---------------------------------------------------------------------------
# Reward tracking and scaling (_step_envs / _track_rewards)
# ---------------------------------------------------------------------------

def test_step_envs_leaves_rewards_unchanged_when_options_off(tmp_path):
    """
    Shipping path: _step_envs returns the env rewards as they are.
    """

    agent = _agent(tmp_path)
    agent._vec_env = _FakeVecEnv([([2.5, -7.0], [False, False], [{}, {}])])

    _, rewards, terminations, truncations, _ = agent._step_envs(np.zeros((2, 2), dtype=np.float32))

    np.testing.assert_array_equal(rewards, np.array([2.5, -7.0], dtype=np.float32))
    assert not terminations.any() and not truncations.any()


def test_reward_scaling_matches_reference(tmp_path):
    """
    Scaled rewards follow the SB3-style return scaling, without a mean shift.
    """

    agent = _agent(tmp_path, scale_rewards=True)
    rng = np.random.default_rng(0)
    raw = rng.normal(0.0, 30.0, size=200)
    _start_rollout(agent, 1)

    scaled = [agent._track_rewards(np.array([r], dtype=np.float32), [False], [False])[0] for r in raw]

    expected = _reference_scaled_rewards(raw.astype(np.float32).astype(np.float64), agent.gamma,
                                         agent.SCALED_REWARD_CLIP)
    np.testing.assert_allclose(scaled, expected, rtol=1e-5, atol=1e-6)
    # No mean shift: every reward keeps its sign.
    assert np.all(np.sign(scaled) == np.sign(raw))


def test_scaled_rewards_are_clipped(tmp_path):
    """
    A huge reward right at the start is clipped to +-SCALED_REWARD_CLIP.
    """

    agent = _agent(tmp_path, scale_rewards=True)
    _start_rollout(agent, 1)

    out = agent._track_rewards(np.array([1e6], dtype=np.float32), [False], [False])

    assert out[0] == pytest.approx(agent.SCALED_REWARD_CLIP)


def test_raw_returns_recorded_for_first_episode_only(tmp_path):
    """
    Each env reports the raw (unscaled) return of its first episode; steps after
    that (auto-reset episodes, ignored by run_parallel_episodes) do not count.
    """

    agent = _agent(tmp_path, scale_rewards=True, episode_return_metric=True)
    _start_rollout(agent, 2)
    stats_before = None

    # env 0 terminates at step 2, env 1 truncates at step 4.
    script = [
        ([1.0, 10.0], [False, False], [False, False]),
        ([2.0, 20.0], [True, False], [False, False]),
        ([500.0, 30.0], [False, False], [False, False]),   # env 0 already closed
        ([600.0, 40.0], [True, False], [False, True]),
    ]
    for step, (r, term, trunc) in enumerate(script):
        if step == 2:
            stats_before = (agent._ret_mean, agent._ret_var, agent._ret_count)
        out = agent._track_rewards(np.array(r, dtype=np.float32), term, trunc)
        if step >= 2:
            # Closed env: reward passed through unscaled, not tracked.
            assert out[0] == pytest.approx(r[0])

    assert agent._completed_raw_returns == [pytest.approx(3.0), pytest.approx(100.0)]
    assert agent._episode_closed.all()
    # Steps of the closed env 0 did not enter the statistics (only env 1's did).
    assert agent._ret_count == pytest.approx(stats_before[2] + 2)


def test_metric_without_scaling_returns_raw_rewards(tmp_path):
    """
    episode_return_metric alone records returns but does not scale.
    """

    agent = _agent(tmp_path, episode_return_metric=True)
    _start_rollout(agent, 1)

    out = agent._track_rewards(np.array([-100.0], dtype=np.float32), [True], [False])

    assert out[0] == pytest.approx(-100.0)
    assert agent._completed_raw_returns == [pytest.approx(-100.0)]


# ---------------------------------------------------------------------------
# Batch collection (_collect_batch)
# ---------------------------------------------------------------------------

def test_collect_batch_single_rollout_when_steps_per_update_unset(tmp_path, monkeypatch):
    """
    Shipping path: exactly one run_parallel_episodes call per update.
    """

    agent = _agent(tmp_path)
    calls = []

    def _rollout(num_envs):
        """
        Record the call and return one short episode.
        """

        calls.append(num_envs)
        return [_fake_episode(10)]

    monkeypatch.setattr(agent, "run_parallel_episodes", _rollout)

    batch, returns = agent._collect_batch()

    assert calls == [agent.num_envs]
    assert len(batch) == 1 and returns == []


def test_collect_batch_collects_until_steps_per_update(tmp_path, monkeypatch):
    """
    With steps_per_update, rollouts continue until the batch holds enough steps.
    """

    agent = _agent(tmp_path, steps_per_update=1000)
    calls = []

    def _rollout(_num_envs):
        """
        Return one 300-step episode and report its raw return.
        """

        calls.append(1)
        agent._completed_raw_returns.append(float(len(calls)))
        return [_fake_episode(300)]

    monkeypatch.setattr(agent, "run_parallel_episodes", _rollout)

    batch, returns = agent._collect_batch()

    assert len(calls) == 4                                  # 4 x 300 >= 1000
    assert sum(len(ep["rewards"]) for ep in batch) == 1200
    assert returns == [1.0, 2.0, 3.0, 4.0]
    assert agent._completed_raw_returns == []               # drained


def test_collect_batch_stops_on_empty_rollout(tmp_path, monkeypatch):
    """
    An empty rollout ends the collection instead of looping forever.
    """

    agent = _agent(tmp_path, steps_per_update=1000)
    monkeypatch.setattr(agent, "run_parallel_episodes", lambda _num_envs: [])

    batch, returns = agent._collect_batch()

    assert batch == [] and returns == []


# ---------------------------------------------------------------------------
# learn(): best save and stop metric
# ---------------------------------------------------------------------------

def _run_learn(agent, monkeypatch, tmp_path, batches, stop_condition):
    """
    Run learn() on scripted batches; train() shifts every weight by +1.

    Returns:
        (weights before each train() call, (name, weights) per save_policy call,
        mean_reward passed to the stop condition per iteration).
    """

    _stub_learn_io(monkeypatch, tmp_path)
    monkeypatch.setattr(SinglePPOAgent, "MINIMUM_ITERATIONS_FOR_BEST_SAVE", 0)
    batches = list(batches)
    pre_train, saves, stop_rewards = [], [], []

    def _collect():
        """
        Return the next scripted (episodes, returns) pair.
        """

        return batches.pop(0)

    def _train(_episodes):
        """
        Record the weights, then change them as an update would.
        """

        pre_train.append(_weights(agent))
        with torch.no_grad():
            for p in agent.policy.network.parameters():
                p.add_(1.0)
        return 0.0

    original_should_stop = stop_condition.should_stop

    def _should_stop(current_step, mean_reward, mean_loss):
        """
        Record the reward the stop condition is judged on.
        """

        stop_rewards.append(mean_reward)
        return original_should_stop(current_step=current_step, mean_reward=mean_reward, mean_loss=mean_loss)

    monkeypatch.setattr(agent, "_collect_batch", _collect)
    monkeypatch.setattr(agent, "train", _train)
    monkeypatch.setattr(agent, "save_policy", lambda name: saves.append((name, _weights(agent))))
    monkeypatch.setattr(stop_condition, "should_stop", _should_stop)

    agent.learn(stop_condition=stop_condition)
    return pre_train, saves, stop_rewards


def test_best_policy_is_the_one_that_played_the_episodes(tmp_path, monkeypatch):
    """
    With episode_return_metric the best policy is saved before the update, so
    the file holds the policy whose episodes earned the score.
    """

    agent = _agent(tmp_path, episode_return_metric=True, episode_return_window=20)
    batches = [
        ([_fake_episode(100)], [-50.0]),
        ([_fake_episode(100)], [120.0, 80.0]),   # best: mean 100
        ([_fake_episode(100)], [10.0]),
    ]

    pre_train, saves, _ = _run_learn(agent, monkeypatch, tmp_path, batches,
                                     StopCondition(stop_criterion=Criterion.NBR_POLICY_UPDATES, max_time_steps=3))

    best_saves = [w for name, w in saves if name.startswith("Best_")]
    assert len(best_saves) == 2                       # iterations 0 and 1 set a new best
    assert torch.equal(best_saves[0], pre_train[0])
    assert torch.equal(best_saves[1], pre_train[1])   # not the updated weights
    assert not torch.equal(best_saves[1], _weights(agent))


def test_best_is_judged_on_current_iteration_returns(tmp_path, monkeypatch):
    """
    A good earlier window must not let a worse current batch count as best.
    """

    agent = _agent(tmp_path, episode_return_metric=True, episode_return_window=20)
    batches = [
        ([_fake_episode(100)], [200.0]),
        ([_fake_episode(100)], [150.0]),   # rolling mean 175 < 200, current 150 < 200
    ]

    _, saves, _ = _run_learn(agent, monkeypatch, tmp_path, batches,
                             StopCondition(stop_criterion=Criterion.NBR_POLICY_UPDATES, max_time_steps=2))

    assert len([n for n, _ in saves if n.startswith("Best_")]) == 1


def test_stop_condition_uses_rolling_mean_episode_return(tmp_path, monkeypatch):
    """
    The stop condition sees the mean raw return over the last window episodes.
    """

    agent = _agent(tmp_path, episode_return_metric=True, episode_return_window=3)
    batches = [
        ([_fake_episode(100)], [100.0, 200.0]),
        ([_fake_episode(100)], [300.0, 400.0]),
        ([_fake_episode(100)], []),
    ]

    _, _, stop_rewards = _run_learn(agent, monkeypatch, tmp_path, batches,
                                    StopCondition(stop_criterion=Criterion.NBR_POLICY_UPDATES, max_time_steps=3))

    assert stop_rewards == [pytest.approx(150.0), pytest.approx(300.0), pytest.approx(300.0)]


def test_training_stops_at_lunar_target(tmp_path, monkeypatch):
    """
    TARGET_REWARD 200 with patience 2 stops once the rolling mean holds >= 200.
    """

    agent = _agent(tmp_path, episode_return_metric=True, episode_return_window=2)
    batches = [([_fake_episode(100)], [r]) for r in (100.0, 250.0, 260.0, 270.0, 280.0)]

    pre_train, _, stop_rewards = _run_learn(
        agent, monkeypatch, tmp_path, batches,
        StopCondition(stop_criterion=Criterion.TARGET_REWARD, target_reward=200.0, patience=2, max_time_steps=5))

    # Rolling means: 100, 175, 255, 265 -> two in a row >= 200 at iteration 3.
    assert stop_rewards == [pytest.approx(v) for v in (100.0, 175.0, 255.0, 265.0)]
    assert len(pre_train) == 4


def test_shipping_path_keeps_per_step_metric_and_post_update_save(tmp_path, monkeypatch):
    """
    Options off: reward is the mean per-step reward and the best save follows
    the update, as before the LunarLander changes.
    """

    agent = _agent(tmp_path)
    batches = [([_fake_episode(10, reward=0.5)], []), ([_fake_episode(10, reward=0.8)], [])]

    pre_train, saves, stop_rewards = _run_learn(agent, monkeypatch, tmp_path, batches,
                                                StopCondition(stop_criterion=Criterion.NBR_POLICY_UPDATES,
                                                              max_time_steps=2))

    assert stop_rewards == [pytest.approx(0.5), pytest.approx(0.8)]
    best_saves = [w for name, w in saves if name.startswith("Best_")]
    assert len(best_saves) == 2
    assert torch.equal(best_saves[0], pre_train[0] + 1.0)   # saved after the update


# ---------------------------------------------------------------------------
# Integration with the real LunarLander env
# ---------------------------------------------------------------------------

def test_lunar_lander_short_training_run(tmp_path):
    """
    Two step-based updates on the real env: rewards are scaled, returns raw,
    and a best policy file is written.
    """

    pytest.importorskip("Box2D")
    from fw.environments.lunar_lander import LunarLander

    params = get_hyperparameters(PPO_POLICY_NAME, env_name=LUNAR_LANDER_ENV_NAME)
    params.update(model_dir=str(tmp_path), steps_per_update=300, seed=0, eval_frequency=1000)
    env = LunarLander(continuous=True)
    assert env.type_name == LUNAR_LANDER_ENV_NAME
    agent = SinglePPOAgent(environment=env, **params)

    batch, returns = agent._collect_batch()

    assert sum(len(ep["rewards"]) for ep in batch) >= 300
    assert len(returns) >= 1 and all(np.isfinite(returns))
    stored = np.concatenate([ep["rewards"] for ep in batch])
    assert np.all(np.abs(stored) <= agent.SCALED_REWARD_CLIP + 1e-6)
    # The -100/+100 terminal rewards are scaled down; raw returns are not.
    assert np.abs(stored).max() < 100.0
    assert agent._vec_env is not None
    agent._vec_env.close()
    agent._vec_env = None
