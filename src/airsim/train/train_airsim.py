"""
Train or visualize the UE5 AirSim environment using runtime settings.

Usage:
    python -m airsim.train.train_airsim

Configuration comes from airsim/config/runtime_settings.json (shared with
fw.main_with_airsim). Environment variables: FW_AIRSIM_ACTION ("train" or
"visualize", default "train") and FW_AIRSIM_VERBOSE.
"""

from __future__ import annotations

import os
import time
import logging
import multiprocessing

from typing import Any
from pathlib import Path
from fw.common.tools.config_utils import get_validated_bool
from fw.common.tools.logging_utils import create_logfile_handler
from fw.common.airsim.classes.asyncio_win995_filter import AsyncioWin995Filter
from airsim.config.airsim_config import get_default_runtime_settings, get_runtime_settings, merge_runtime_settings

logger = logging.getLogger(__name__)


# Timed steps need UE5's clock, which is stuck above about 10x: see max_ue5_clock_speed().
TRAINING_SPEED_PROFILES = {
    "normal": {
        "simulation_speed": 1.0,
        "use_pause_stepping": False,
        "frames_per_step": 1,
        "time_step": 0.1,
        "physics_update_timeout": 1.0,
        "state_poll_interval": 0.01,
    },
    "safe": {
        "simulation_speed": 10.0,
        "use_pause_stepping": True,
        "use_sim_time_stepping": True,
        "sim_time_per_action": 2.0,  # as PySimEnv
        "frames_per_step": 8,
        "time_step": 2.0,
        "physics_update_timeout": 1.2,
        "state_poll_interval": 0.003,
    },
}


def _resolve_repo_relative_path(value: str, repo_root: Path) -> str:
    """
    Resolve a runtime-settings path relative to repo_root (the callers pass src/).
    """

    if not value:
        return ""
    candidate = Path(value)
    if candidate.is_absolute():
        return str(candidate)
    return str((repo_root / candidate).resolve())


def _emit_training_log_summary(
    episode_log_path: Path,
    route_csv: Path,
) -> None:
    """
    Print a short summary of the existing AirSim training episode log.
    """

    from airsim.train.training_log_analysis import analyze_training_log

    route_total_checkpoints = max(
        1,
        sum(1 for _ in route_csv.open("r", encoding="utf-8")) - 1,
    )
    training_log = analyze_training_log(
        episode_log_path,
        route_total_checkpoints=route_total_checkpoints,
    )

    if training_log.episode_count <= 0:
        return

    print("\n" + "=" * 60)
    print("  AIRSIM TRAINING LOG ANALYSIS")
    print("=" * 60)
    print(f"  Rows analysed:             {training_log.total_rows}")
    print(f"  Episodes analysed:         {training_log.episode_count}")
    print(f"  Median max checkpoint:     {training_log.median_max_checkpoint}")
    print(f"  Modal max checkpoint:      {training_log.modal_max_checkpoint}")
    print(f"  Best max checkpoint:       {training_log.best_max_checkpoint}")
    print(
        "  High-speed off-track rate: "
        f"{training_log.high_speed_offtrack_ratio:.1%}"
    )
    print("=" * 60 + "\n")


def _resolve_effective_training_settings(
    runtime_settings: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """
    Return (runtime, airsim_cfg, training_cfg). A named speed_profile overrides
    the training settings; with sim-time pause stepping, time_step is set to
    sim_time_per_action.
    """

    runtime = merge_runtime_settings(
        runtime_settings if runtime_settings is not None else get_runtime_settings()
    )
    training_cfg = dict(runtime.get("training", {}))
    airsim_cfg = dict(runtime.get("airsim", {}))

    profile_name = str(training_cfg.get("speed_profile", "custom")).strip().lower()
    effective_training_cfg = dict(training_cfg)
    if profile_name in TRAINING_SPEED_PROFILES:
        effective_training_cfg.update(TRAINING_SPEED_PROFILES[profile_name])
    elif profile_name != "custom":
        raise ValueError(f"Unknown training.speed_profile '{profile_name}' in runtime_settings.json; "
                         f"use one of {[*TRAINING_SPEED_PROFILES, 'custom']}.")

    if get_validated_bool(effective_training_cfg, "use_pause_stepping", False) and get_validated_bool(
        effective_training_cfg, "use_sim_time_stepping", False
    ):
        effective_training_cfg["time_step"] = float(
            effective_training_cfg.get(
                "sim_time_per_action",
                effective_training_cfg.get("time_step", 0.1),
            )
        )

    return runtime, airsim_cfg, effective_training_cfg


def _warn_ignored_timing_settings(training_cfg: dict[str, Any]) -> None:
    """
    Warn about timing settings that differ from the active speed_profile, which overrides them.
    """

    profile_name = str(training_cfg.get("speed_profile", "custom")).strip().lower()
    defaults = get_default_runtime_settings()["training"]
    for key, value in TRAINING_SPEED_PROFILES.get(profile_name, {}).items():
        configured = training_cfg.get(key, value)
        if configured != value and configured != defaults.get(key):
            logger.warning("training.%s = %s is ignored: speed_profile '%s' sets it to %s. "
                           "Use speed_profile 'custom' to set it yourself.", key, configured, profile_name, value)


def policy_env_settings(runtime_settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    The training settings a trained AirSimEnv policy depends on (step duration,
    steering dynamics, target speed, throttle range, guidance and observation), for running it outside training.
    """

    _, _, training_cfg = _resolve_effective_training_settings(runtime_settings)
    return {
        "time_step": float(training_cfg.get("time_step", 0.1)),
        "steering_dynamics_enabled": get_validated_bool(training_cfg, "steering_dynamics_enabled", True),
        "steering_smoothing_alpha": float(training_cfg.get("steering_smoothing_alpha", 0.65)),
        "max_steering_rate_per_second": float(training_cfg.get("max_steering_rate_per_second", 3.2)),
        "target_speed_ms": float(training_cfg.get("target_speed_ms", 4.0)),
        "max_throttle": float(training_cfg.get("max_throttle", 0.1)),
        "guidance_assist_enabled": get_validated_bool(training_cfg, "guidance_assist_enabled", False),
        "guidance_residual_steering_scale": float(training_cfg.get("guidance_residual_steering_scale", 0.45)),
        "guidance_residual_throttle_scale": float(training_cfg.get("guidance_residual_throttle_scale", 0.55)),
        "control_interface": str(training_cfg.get("control_interface", "car_physics")),
        "observation_profile": str(training_cfg.get("observation_profile", "ppo_route_relative_car")),
    }


def _build_training_env_config(runtime_settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Build the AirSim training env config from runtime settings (also prints a
    summary of the existing training log, if any).
    """

    repo_root = Path(__file__).resolve().parents[2]
    runtime, airsim_cfg, training_cfg = _resolve_effective_training_settings(runtime_settings)
    _warn_ignored_timing_settings(runtime.get("training", {}))

    episode_log_path = _resolve_repo_relative_path(
        str(training_cfg.get("episode_log_path", "logs/airsim_training_episode_log.csv")),
        repo_root,
    )
    route_csv = repo_root / "fw" / "environments" / "trajectory_points_no_scale.csv"
    if episode_log_path:
        try:
            _emit_training_log_summary(Path(episode_log_path), route_csv)
        except Exception as exc:
            logger.warning("Skipping training log analysis: %s", exc)

    env_config = dict(airsim_cfg)
    env_config.update(
        {
            "training_mode": True,
            "no_rendering_mode": get_validated_bool(training_cfg, "no_rendering_mode", True),
            "use_pause_stepping": get_validated_bool(training_cfg, "use_pause_stepping", True),
            "use_sim_time_stepping": get_validated_bool(training_cfg, "use_sim_time_stepping", False),
            "sim_time_per_action": float(
                training_cfg.get(
                    "sim_time_per_action",
                    training_cfg.get("time_step", 0.1),
                )
            ),
            "frames_per_step": int(training_cfg.get("frames_per_step", 8)),
            "time_step": float(training_cfg.get("time_step", 0.1)),
            "physics_update_timeout": float(training_cfg.get("physics_update_timeout", 1.0)),
            "state_poll_interval": float(training_cfg.get("state_poll_interval", 0.005)),
            "draw_calibration_reference": get_validated_bool(
                training_cfg, "draw_calibration_reference", False
            ),
            "simulation_speed": float(
                training_cfg.get(
                    "simulation_speed",
                    airsim_cfg.get("simulation_speed", 1.0),
                )
            ),
            "save_slot": str(airsim_cfg.get("save_slot", "simulator_1")),
            "load_world_on_start": get_validated_bool(
                training_cfg, "load_world_on_start", True
            ),
            "capture_live_start_pose": get_validated_bool(
                training_cfg, "capture_live_start_pose", True
            ),
            "episode_log_path": episode_log_path,
            "normalize_reward": get_validated_bool(training_cfg, "normalize_reward", True),
            "reward_normalization_scale": float(
                training_cfg.get("reward_normalization_scale", 5.0)
            ),
            "reset_mode": str(training_cfg.get("reset_mode", "rewind_pose")),
            "progress_log_interval_steps": int(
                training_cfg.get("progress_log_interval_steps", 0)
            ),
            "log_pause_watchdog_warnings": get_validated_bool(
                training_cfg, "log_pause_watchdog_warnings", False
            ),
            "max_steps": int(training_cfg.get("max_steps", 60000)),
            "curriculum_enabled": get_validated_bool(training_cfg, "curriculum_enabled", False),
            "curriculum_window_size": int(training_cfg.get("curriculum_window_size", 8)),
            "curriculum_target_checkpoint": training_cfg.get(
                "curriculum_target_checkpoint"
            ),
            "curriculum_frontier_increment": int(
                training_cfg.get("curriculum_frontier_increment", 4)
            ),
            "curriculum_window_increment": int(
                training_cfg.get("curriculum_window_increment", 6)
            ),
            "curriculum_success_patience": int(
                training_cfg.get("curriculum_success_patience", 2)
            ),
            "curriculum_randomization_scale": float(
                training_cfg.get("curriculum_randomization_scale", 0.0)
            ),
            "guidance_assist_enabled": get_validated_bool(
                training_cfg, "guidance_assist_enabled", False
            ),
            "guidance_residual_steering_scale": float(
                training_cfg.get("guidance_residual_steering_scale", 0.45)
            ),
            "guidance_residual_throttle_scale": float(
                training_cfg.get("guidance_residual_throttle_scale", 0.55)
            ),
            "steering_dynamics_enabled": get_validated_bool(
                training_cfg, "steering_dynamics_enabled", True
            ),
            "steering_smoothing_alpha": float(
                training_cfg.get("steering_smoothing_alpha", 0.65)
            ),
            "max_steering_rate_per_second": float(
                training_cfg.get("max_steering_rate_per_second", 3.2)
            ),
            "target_speed_ms": float(training_cfg.get("target_speed_ms", 4.0)),
            "max_throttle": float(training_cfg.get("max_throttle", 0.1)),
            "max_start_speed_ms": float(training_cfg.get("max_start_speed_ms", 4.5)),
            "control_interface": str(
                training_cfg.get("control_interface", "car_physics")
            ),
            "observation_profile": str(
                training_cfg.get("observation_profile", "ppo_route_relative_car")
            ),
        }
    )

    if "latency_warning_threshold" in training_cfg:
        env_config["latency_warning_threshold"] = float(
            training_cfg["latency_warning_threshold"]
    )

    return env_config


def _build_training_stop_condition(
    runtime_settings: dict[str, Any] | None = None,
):
    """
    Stop condition: max_policy_updates policy updates (default 1500), or sooner after
    max_training_hours (0 or absent: no time limit).
    """

    _, _, training_cfg = _resolve_effective_training_settings(runtime_settings)
    max_policy_updates = int(training_cfg.get("max_policy_updates", 1500))

    from fw.configuration.stop_condition import Criterion, StopCondition

    return StopCondition(
        stop_criterion=Criterion.NBR_POLICY_UPDATES,
        max_time_steps=max_policy_updates,
        max_hours=float(training_cfg.get("max_training_hours", 0.0)) or None,
    )


def _run_training_with_transfer(
    env,
    tl_cfg: dict[str, Any],
    stop_condition: Any,
    repo_root: Path,
    profile=None,
) -> dict[str, Any]:
    """
    Train a SinglePPOAgent whose policy is initialized from a 2D policy.

    Bypasses Trainer, which creates its agent inside train(), too late to
    inject weights. On a transfer failure, training continues from random
    weights. AirSim only.
    """

    import torch.optim as optim

    from fw.configuration.config import PPO_POLICY_NAME, get_hyperparameters
    from fw.policies.single_ppo_agent import SinglePPOAgent
    from airsim.train.transfer_learning import (
        TransferIncompatibilityError,
        build_transfer_policy,
    )

    hyperparams = get_hyperparameters(PPO_POLICY_NAME, env_name="AirSimEnv")
    agent = SinglePPOAgent(profile=profile, environment=env.gym_env, **hyperparams)

    source_path_raw = str(tl_cfg.get("source_policy_path", "")).strip()
    source_path = Path(source_path_raw)
    if not source_path.is_absolute():
        source_path = (repo_root / source_path).resolve()

    obs_dim = int(env.gym_env.observation_space.shape[0])
    act_dim = int(env.gym_env.action_space.shape[0])
    freeze = get_validated_bool(tl_cfg, "freeze_shared_layers", True)
    print("\n" + "=" * 60)
    print("  TRANSFER LEARNING - loading 2D policy weights")
    print("=" * 60)
    print(f"  Source : {source_path}")
    print(f"  Target : AirSimEnv  obs={obs_dim}  act={act_dim}  device={agent.device}")
    print(f"  Freeze : {freeze}")
    print("=" * 60 + "\n")

    try:
        transfer_policy = build_transfer_policy(
            source_zip_path=source_path,
            target_input_dim=obs_dim,
            target_output_dim=act_dim,
            target_device=agent.device,
            freeze_shared=freeze,
            target_rollout_device=getattr(agent, "rollout_device", None),
        )
        agent.policy = transfer_policy
        agent.optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, transfer_policy.network.parameters()),
            lr=agent.learning_rate,
        )
    except (TransferIncompatibilityError, RuntimeError) as exc:
        print(
            f"\n{'!'*60}\n"
            f"[TransferLearning] FAILED - falling back to random-weight training.\n"
            f"  Reason: {exc}\n"
            f"  Check that source_policy_path exists and action dims match.\n"
            f"{'!'*60}\n"
        )
        logger.error("Transfer learning FAILED, falling back to random-weight training: %s", exc)

    started = time.perf_counter()
    agent.learn(stop_condition=stop_condition)

    # SimpleScheduler normally saves "<env>_PPO_policy" (the default model for
    # AirSim inference) and the profile JSON; do it here, or inference would
    # run a stale model.
    training_name = getattr(env.gym_env, "training_name", "AirSimEnv")
    agent.save_policy(f"{training_name}_{PPO_POLICY_NAME}_policy")
    if profile is not None:
        model_dir = getattr(agent, "model_dir", None) or "models"
        profile_path = Path(model_dir) / f"{training_name}_profile.json"
        try:
            profile_path.write_text(profile.to_json(), encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not save profile JSON '%s' (%s).", profile_path, exc)
    return {training_name: {"status": "success", "duration": time.perf_counter() - started}}


def run_training(runtime_settings: dict[str, Any] | None = None):
    """
    Run AirSim PPO training from runtime settings and return the trainer
    metrics ({} if AirSim is unavailable).
    """

    from fw.scheduling.trainer import Trainer
    from fw.configuration.profile_applier import apply_profile
    from fw.configuration.config_profile import ProfileRegistry
    from fw.configuration.config import AIRSIM_HYPERPARAMETER_OVERRIDES, PPO_POLICY_NAME, get_config_parameters
    from fw.configuration.env_factory import airsim_env_name, get as get_environment

    repo_root = Path(__file__).resolve().parents[2]
    env_config = _build_training_env_config(runtime_settings)
    stop_condition = _build_training_stop_condition(runtime_settings)

    fw_config = get_config_parameters()
    profile_name = fw_config.get("profile", "default_airsim_profile")
    profile = ProfileRegistry.get(profile_name)
    profile.validate()

    env = get_environment(airsim_env_name, configuration=env_config)

    # If UE5 was unavailable, env_factory returns a fallback env (e.g. PySimEnv)
    # that fw.main trains anyway; don't train it again here.
    if env.gym_env.type_name != airsim_env_name:
        logger.warning(
            "AirSimEnv requested but env_factory returned '%s' (UE5 unavailable). "
            "Skipping AirSim training.", env.gym_env.type_name
        )
        return {}

    # Same env-level profile flags as main_with_airsim.py (currently no-ops
    # for AirSimEnv).
    apply_profile(profile, env=env.gym_env)

    runtime = merge_runtime_settings(
        runtime_settings if runtime_settings is not None else get_runtime_settings()
    )
    training_cfg = runtime.get("training", {})
    checkpoint_every_updates = int(training_cfg.get("checkpoint_every_updates", 5))
    if checkpoint_every_updates < 1:
        raise ValueError(f"training.checkpoint_every_updates must be at least 1, got {checkpoint_every_updates}.")
    # Apply to AirSimEnv only; a value in config.py takes precedence.
    overrides = AIRSIM_HYPERPARAMETER_OVERRIDES[PPO_POLICY_NAME]
    overrides.setdefault("steps_per_update", int(training_cfg.get("steps_per_update", 0)) or None)
    overrides.setdefault("eval_frequency", checkpoint_every_updates)
    # Best_ = highest total reward per episode. The mean per step favours no distance sailed.
    overrides.setdefault("episode_return_metric", True)
    tl_cfg = dict(runtime.get("transfer_learning", {}))
    if get_validated_bool(tl_cfg, "enabled", False):
        try:
            return _run_training_with_transfer(env, tl_cfg, stop_condition, repo_root, profile)
        finally:
            try:
                env.gym_env.close()
            except Exception:
                pass

    envs = [env]
    trainer = Trainer(PPO_POLICY_NAME, envs, profile, "SimpleScheduler")

    print("\n" + "=" * 60)
    print("  STARTING AIRSIM RL TRAINING")
    print("=" * 60)
    print(f"  Environment: {airsim_env_name}")
    print(f"  Policy:      {PPO_POLICY_NAME}")
    print(f"  Stop rule:   {stop_condition}")
    print("  Source:      airsim/config/runtime_settings.json")
    print("=" * 60 + "\n")

    try:
        return trainer.train({airsim_env_name: stop_condition})
    finally:
        try:
            env.gym_env.close()
        except Exception:
            pass


def exit_code(metrics: dict[str, Any]) -> int:
    """
    0 if the metrics of run_training() show a successful training, 1 if it failed or
    did not run (UE5 not reachable).
    """

    return int(not metrics or any(result.get("status") != "success" for result in metrics.values()))


def run_visualization(runtime_settings: dict[str, Any] | None = None, verbose: bool = False) -> None:
    """
    Run the trained AirSimEnv policy (visualization.inference_model_path) live in UE5.
    """

    from airsim.inference.run_inference import run_inference
    from fw.common.tools.path_utils import resolve_path_relative_to_src

    runtime = merge_runtime_settings(
        runtime_settings if runtime_settings is not None else get_runtime_settings()
    )
    visualization_cfg = dict(runtime.get("visualization", {}))
    airsim_cfg = dict(runtime.get("airsim", {}))
    model_path = str(visualization_cfg.get("inference_model_path", "models/AirSimEnv_PPO_policy.zip"))
    run_inference(
        model_path=str(resolve_path_relative_to_src(model_path, Path(__file__).resolve().parents[2])),
        ip=str(airsim_cfg.get("ip", "")),
        port=int(airsim_cfg.get("port", 41451)),
        # An episode is not longer than in training.
        max_steps=min(int(visualization_cfg.get("max_steps", 14000)),
                      int(runtime.get("training", {}).get("max_steps", 14000))),
        num_episodes=int(visualization_cfg.get("episodes", 1)),
        device=str(visualization_cfg.get("device", "cpu")),
        runtime_settings=runtime,
        draw_calibration_reference=get_validated_bool(visualization_cfg, "draw_calibration_reference", True),
        verbose=get_validated_bool(visualization_cfg, "verbose", verbose),
    )


if __name__ == "__main__":
    verbose = str(os.environ.get("FW_AIRSIM_VERBOSE", "0")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    action = str(os.environ.get("FW_AIRSIM_ACTION", "train")).strip().lower()
    if action not in {"train", "visualize"}:
        action = "train"

    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    logging.getLogger("sim").setLevel(logging.INFO if verbose else logging.ERROR)
    logging.getLogger("asyncio").setLevel(logging.CRITICAL)
    logging.getLogger("asyncio").addFilter(AsyncioWin995Filter())

    # Per-run log file (at least INFO); console verbosity follows FW_AIRSIM_VERBOSE.
    from fw.common.tools.path_utils import resolve_path_relative_to_src as _resolve_log_dir
    from fw.configuration.config import PPO_POLICY_NAME as _PPO_POLICY_NAME
    from datetime import datetime, timezone as _timezone

    _log_ts = datetime.now(_timezone.utc).strftime("%Y%m%d_%H%M%S")
    _log_dir = _resolve_log_dir("logs", Path(__file__).resolve().parents[2])
    _log_file_path = _log_dir / f"AirSimEnv_{_PPO_POLICY_NAME}_{action}_{_log_ts}.log"

    root_logger = logging.getLogger()
    root_logger.addHandler(create_logfile_handler(_log_file_path, logging.INFO))
    root_logger.setLevel(min(root_logger.level, logging.INFO))

    logger = logging.getLogger("airsim.train.train_airsim")
    logger.info("Logging to file: %s", _log_file_path)
    multiprocessing.set_start_method("spawn", force=True)

    if action == "train":
        metrics = run_training()
        logger.info("Training metrics: %s", metrics)
        raise SystemExit(exit_code(metrics))
    else:
        run_visualization(verbose=verbose)
