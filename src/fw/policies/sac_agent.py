import os
import copy
import torch
import logging
import numpy as np
import gymnasium as gym

from pathlib import Path
from typing import Optional, Tuple, Union
from fw.policies.base_agent import BaseAgent
from fw.common.tools.ppo_utils import reseed_env_rng
from fw.configuration.stop_condition import StopCondition
from stable_baselines3.common.callbacks import StopTrainingOnRewardThreshold, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3 import SAC

logger = logging.getLogger(__name__)

_SRC_DIR = Path(__file__).resolve().parents[2]


class SACAgent(BaseAgent):
    """
    BaseAgent wrapper around the Stable-Baselines3 SAC implementation.

    The PPO-only BaseAgent hyperparameters (clip_range, gae_lambda,
    value_loss_coef, max_grad_norm, num_epochs) are not used.

    Attributes:
        env (gym.Env): The input environment.
        sac (stable_baselines3.SAC): The underlying SB3 SAC agent.
    """

    def __init__(
        self,
        *args,
        total_time_steps: int = 200000,
        log_interval: int = 4,
        buffer_size: int = 1_000_000,
        learning_starts: int = 100,
        batch_size: int = 256,
        tau: float = 0.005,
        train_freq: Union[int, Tuple[int, str]] = 1,
        gradient_steps: int = 1,
        entropy_coef: Union[str, float] = "auto",
        target_update_interval: int = 1,
        target_entropy: Union[str, float] = "auto",
        use_sde: bool = False,
        reward_threshold: float = 100000.8,
        log_dir: str = "logs",
        tensorboard_log: Optional[str] = "logs/tensorboard",
        verbose: bool = True,
        **kwargs,
    ):
        """
        Create the vectorized training env and the SB3 SAC model.

        Args:
            *args: Forwarded to BaseAgent.
            total_time_steps (int, optional): Total training environment steps.
            log_interval (int, optional): Episodes between stdout logs.
            buffer_size (int, optional): Replay buffer size.
            learning_starts (int, optional): Steps of random actions before learning starts.
            batch_size (int, optional): Mini-batch size per gradient step.
            tau (float, optional): Soft update coefficient of the target networks.
            train_freq (int | tuple, optional): Update the model every `train_freq`
                steps, or e.g. (1, "episode").
            gradient_steps (int, optional): Gradient steps per update (-1: as many
                as environment steps collected).
            entropy_coef (str | float, optional): SB3 `ent_coef`; "auto" learns it,
                "auto_0.1" learns it starting at 0.1, a float fixes it.
            target_update_interval (int, optional): Gradient steps between target
                network updates.
            target_entropy (str | float, optional): Target entropy when the entropy
                coefficient is learned; "auto" is -dim(action_space).
            use_sde (bool, optional): Use generalized State Dependent Exploration.
            reward_threshold (float, optional): Eval reward that stops training early.
            log_dir (str, optional): Evaluation log directory (relative to src).
            tensorboard_log (Optional[str], optional): TensorBoard directory
                (relative to src), or None to disable.
            verbose (bool, optional): Enable SB3 console output.
            **kwargs: Forwarded to BaseAgent.

        Raises:
            ValueError: If the environment's action space is not a gymnasium Box.
        """

        super().__init__(*args, entropy_coef=entropy_coef, batch_size=batch_size, **kwargs)

        if not isinstance(self.env.action_space, gym.spaces.Box):
            raise ValueError(
                f"SAC requires a continuous (Box) action space, got {type(self.env.action_space).__name__} "
                f"from {type(self.env).__name__}."
            )

        self.total_time_steps = total_time_steps
        self.log_interval = log_interval
        self.buffer_size = buffer_size
        self.learning_starts = learning_starts
        self.tau = tau
        self.train_freq = tuple(train_freq) if isinstance(train_freq, list) else train_freq
        self.gradient_steps = gradient_steps
        self.target_update_interval = target_update_interval
        self.target_entropy = target_entropy
        self.use_sde = use_sde
        self.reward_threshold = reward_threshold
        self.log_dir = str(_SRC_DIR / log_dir)
        self.tensorboard_log = str(_SRC_DIR / tensorboard_log) if tensorboard_log else None
        self.verbose = verbose

        # One child seed per training worker (see BaseAgent 'seed').
        worker_seeds = self._spawn_worker_seeds(self.num_envs)
        if self.num_envs > 1:
            train_env = SubprocVecEnv([self.make_env(i, worker_seeds[i]) for i in range(self.num_envs)])
        else:
            logging_dir = str(_SRC_DIR / "logs/env_0")
            train_env = DummyVecEnv([lambda: Monitor(self.create_env(worker_seeds[0]), logging_dir)])

        # Same network size as PPO2Agent, used for the actor and both critics.
        policy_kwargs = dict(
            net_arch=[256, 256, 128],
            activation_fn=torch.nn.ReLU
        )

        self.sac = SAC(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=self.learning_rate,
            buffer_size=self.buffer_size,
            learning_starts=self.learning_starts,
            batch_size=self.batch_size,
            tau=self.tau,
            gamma=self.gamma,
            train_freq=self.train_freq,
            gradient_steps=self.gradient_steps,
            ent_coef=self.entropy_coef,
            target_update_interval=self.target_update_interval,
            target_entropy=self.target_entropy,
            use_sde=self.use_sde,
            policy_kwargs=policy_kwargs,
            verbose=int(self.verbose),
            device=self.device,
            tensorboard_log=self.tensorboard_log
        )


    def make_env(self, rank, worker_seed=None):
        """
        Return a factory creating one monitored env for a SubprocVecEnv worker.

        Args:
            rank: Worker index (used for the Monitor log directory).
            worker_seed: Seed for this worker's env RNG; None spawns a new
                child of the agent's worker SeedSequence.
        """

        if worker_seed is None:
            worker_seed = self._spawn_worker_seeds(1)[0]

        def _init():
            """
            Create the monitored environment for this worker.
            """

            logging_dir = str(_SRC_DIR / f"logs/env_{rank}")
            return Monitor(self.create_env(worker_seed), logging_dir)

        return _init


    def create_env(self, worker_seed=None) -> gym.Env:
        """
        Create a deep copy of the base environment with its own seeded RNG.

        Args:
            worker_seed: Seed for the copy's env RNG; None spawns a new
                child of the agent's worker SeedSequence (see BaseAgent 'seed').

        Returns:
            gym.Env: The copy, randomized if it supports `randomize()`.
        """

        if worker_seed is None:
            worker_seed = self._spawn_worker_seeds(1)[0]
        env = copy.deepcopy(self.env)
        reseed_env_rng(env, worker_seed)
        if hasattr(env, "randomize"):
            env.randomize()
        return env


    def predict(self, state: np.ndarray, deterministic: bool = False) -> Tuple:
        """
        Predict an action with the current policy.

        Args:
            state (np.ndarray): Current observation.
            deterministic (bool): Use the deterministic (mean) action.

        Returns:
            Tuple[np.ndarray, None, None]: (action, None, None); SB3 does not
            expose log-probabilities or values at inference time.
        """

        action, _ = self.sac.predict(state, deterministic=deterministic)
        return action, None, None


    def learn(
        self,
        stop_condition: Optional[StopCondition] = None,
    ):
        """
        Train with SB3, evaluating every `eval_frequency` steps.

        The best model is saved by the eval callback and the final model as
        "final_sac_<total_time_steps>".

        Args:
            stop_condition (StopCondition, optional): Not used.
        """

        logger.info("Starting SAC training for %d time steps...", self.total_time_steps)

        stop_callback = StopTrainingOnRewardThreshold(
            reward_threshold=self.reward_threshold,
            verbose=int(self.verbose),
        )

        logging_dir = str(_SRC_DIR / "logs/eval_env")
        eval_env = Monitor(self.create_env(), logging_dir)

        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=self.model_dir,
            log_path=self.log_dir,
            eval_freq=self.eval_frequency,
            deterministic=True,
            callback_on_new_best=stop_callback,
            verbose=int(self.verbose),
        )

        try:
            self.sac.learn(
                total_timesteps=self.total_time_steps,
                callback=eval_callback,
                log_interval=self.log_interval,
                progress_bar=False,
            )
        finally:
            eval_env.close()

        final_model_path = f"final_sac_{self.total_time_steps}"
        self.save_policy(final_model_path)

        logger.info("Training completed! Final agent saved to %s", final_model_path)


    def load_policy(self, policy_file_name: str) -> None:
        """
        Load a saved SB3 SAC policy (relative to model_dir). The replay buffer
        is not saved with the policy, so continued training starts with an
        empty buffer.

        Args:
            policy_file_name (str): Name of the policy file to load.

        Raises:
            ValueError: If the observation or action space shapes do not match.
        """

        if self.model_dir:
            policy_file_name = os.path.join(self.model_dir, policy_file_name)

        loaded_sac = SAC.load(policy_file_name, device=self.device)

        if loaded_sac.observation_space.shape != self.env.observation_space.shape:
            raise ValueError(f"Observation space dimension mismatch: loaded policy expects {loaded_sac.observation_space.shape}, but environment provides {self.env.observation_space.shape}.")

        if loaded_sac.action_space.shape != self.env.action_space.shape:
            raise ValueError(f"Action space dimension mismatch: loaded policy expects {loaded_sac.action_space.shape}, but environment requires {self.env.action_space.shape}.")

        # Re-load with the current training env so learn() can continue (SB3
        # then sizes the model for this num_envs; set_env would assert instead).
        current_env = self.sac.get_env() if self.sac is not None else None
        if current_env is not None:
            try:
                loaded_sac = SAC.load(policy_file_name, env=current_env, device=self.device)
            except ValueError as exc:
                # Other space details differ (e.g. Box bounds): keep the env-less
                # model, which still predicts.
                logger.warning(
                    "Loaded '%s' without attaching the training env (%s); "
                    "predict works, continued training needs matching spaces.",
                    policy_file_name, exc,
                )

        self.sac = loaded_sac


    def save_policy(self, policy_file_name: str) -> None:
        """
        Save the SB3 SAC policy (relative to model_dir), without the replay buffer.

        Args:
            policy_file_name (str): Name of the policy file to save.
        """

        if self.model_dir:
            policy_file_name = os.path.join(self.model_dir, policy_file_name)

        self.sac.save(policy_file_name)


    def set_policy_eval(self):
        """
        Set policy in evaluation mode.
        """

        self.sac.policy.set_training_mode(False)


    def close(self) -> None:
        """
        Close the vectorized training env (worker processes and simulator connections).
        """

        if self.sac is not None:
            vec_env = self.sac.get_env()
            if vec_env is not None:
                vec_env.close()
