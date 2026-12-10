"""
SACAgent (SB3 SAC wrapper): config wiring, short training, save/load round trip
and refusal of non-Box action spaces.
"""

from __future__ import annotations

import pytest
import numpy as np
import gymnasium as gym

pytest.importorskip("stable_baselines3")

from fw.policies.sac_agent import SACAgent
from fw.configuration.config import SAC_POLICY_NAME, get_hyperparameters


class _ToyEnv(gym.Env):
    """
    One-step-per-action toy env with a Box action space: reward is -|a - obs|.
    """

    def __init__(self, discrete: bool = False):
        """
        Create the spaces; `discrete` swaps in a Discrete action space.
        """

        self.observation_space = gym.spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2) if discrete else gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self._rng = np.random.default_rng(0)
        self._obs = np.zeros(3, dtype=np.float32)
        self._t = 0

    def reset(self, *, seed=None, options=None):
        """
        Draw a new observation.
        """

        super().reset(seed=seed)
        self._t = 0
        self._obs = self._rng.uniform(-1, 1, 3).astype(np.float32)
        return self._obs, {}

    def step(self, action):
        """
        Reward the action for matching the first two observation entries.
        """

        self._t += 1
        reward = -float(np.abs(np.asarray(action) - self._obs[:2]).sum())
        self._obs = self._rng.uniform(-1, 1, 3).astype(np.float32)
        return self._obs, reward, False, self._t >= 20, {}


def _agent(tmp_path, env=None) -> SACAgent:
    """
    SACAgent with the config hyperparameters, shrunk for a fast test.
    """

    params = get_hyperparameters(SAC_POLICY_NAME)
    params.update(model_dir=str(tmp_path), total_time_steps=60, learning_starts=10, eval_frequency=50,
                  buffer_size=1000, batch_size=16, tensorboard_log=None, verbose=False, seed=0,
                  log_dir=str(tmp_path / "logs"))
    return SACAgent(environment=env or _ToyEnv(), **params)


def test_sac_is_configured():
    """
    The SAC hyperparameters exist and carry no PPO-only rollout_device.
    """

    params = get_hyperparameters(SAC_POLICY_NAME)
    assert params["entropy_coef"] == "auto"
    assert "rollout_device" not in params


def test_learn_save_load_predict(tmp_path, monkeypatch):
    """
    A short training run saves the final policy, which loads back and predicts in bounds.
    """

    monkeypatch.chdir(tmp_path)
    agent = _agent(tmp_path)
    try:
        agent.learn()
        assert (tmp_path / "final_sac_60.zip").exists()

        agent.load_policy("final_sac_60")
        agent.set_policy_eval()
        action, log_prob, value = agent.predict(np.zeros(3, dtype=np.float32), deterministic=True)
        assert action.shape == (2,) and np.all(np.abs(action) <= 1.0)
        assert log_prob is None and value is None
    finally:
        agent.close()


def test_load_refuses_other_observation_size(tmp_path):
    """
    A policy saved for another observation size raises ValueError on load.
    """

    agent = _agent(tmp_path)
    agent.save_policy("toy_SAC_policy")
    agent.close()

    class _WiderEnv(_ToyEnv):
        """
        Toy env with a 4-dim observation.
        """

        def __init__(self):
            """
            Widen the observation space.
            """

            super().__init__()
            self.observation_space = gym.spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)

    other = _agent(tmp_path, env=_WiderEnv())
    try:
        with pytest.raises(ValueError, match="Observation space"):
            other.load_policy("toy_SAC_policy")
    finally:
        other.close()


def test_non_box_action_space_raises(tmp_path):
    """
    SAC needs a continuous action space.
    """

    with pytest.raises(ValueError, match="Box"):
        _agent(tmp_path, env=_ToyEnv(discrete=True))
