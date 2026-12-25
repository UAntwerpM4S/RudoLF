"""
AirSim entry point for training and visualization, driven by the AirSim runtime settings.

- Training: AirSimEnv via train_airsim.run_training.
- Visualization: framework-model replay (model_visualise), else AirSimEnv inference.

Run directly (`python -m fw.main_with_airsim`) or via delegation from `fw.main` when
env_type is "AirSimEnv".
"""

if __name__ == "__main__" or __name__ == "fw.main_with_airsim":
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    import logging
    import multiprocessing

    from pathlib import Path
    from fw.common.tools.logging_utils import create_logfile_handler
    from fw.common.airsim.classes.asyncio_win995_filter import AsyncioWin995Filter

    # Resolved before logging setup so the log filename can include the action.
    _action_was_explicit = "FW_MAIN_ACTION_OVERRIDE" in os.environ
    _SRC_DIR = Path(__file__).resolve().parents[1]
    action = str(os.environ.get("FW_MAIN_ACTION_OVERRIDE", "train")).strip().lower()
    if action not in {"train", "visualize"}:
        action = "train"

    _verbose_airsim = str(os.environ.get("FW_AIRSIM_VERBOSE", "0")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    _airsim_log_level = logging.INFO if _verbose_airsim else logging.WARNING
    _sim_log_level = logging.INFO if _verbose_airsim else logging.ERROR

    logging.basicConfig(
        level=_airsim_log_level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    # Keep AirSim and simulator logs concise by default.
    logging.getLogger("airsim").setLevel(_airsim_log_level)
    logging.getLogger("sim").setLevel(_sim_log_level)
    logging.getLogger("asyncio").setLevel(logging.CRITICAL)
    logging.getLogger("asyncio").addFilter(AsyncioWin995Filter())

    # Per-run log file. Console verbosity follows FW_AIRSIM_VERBOSE (AirSim/UE5 logs
    # are noisy); the file always captures at least INFO.
    from fw.common.tools.path_utils import resolve_path_relative_to_src as _resolve_log_dir
    from fw.configuration.config import PPO_POLICY_NAME as _PPO_POLICY_NAME
    from datetime import datetime, timezone as _timezone

    _file_level = min(_airsim_log_level, logging.INFO)
    _log_ts = datetime.now(_timezone.utc).strftime("%Y%m%d_%H%M%S")
    _log_dir = _resolve_log_dir("logs", Path(__file__).resolve().parents[1])
    _log_file_path = _log_dir / f"AirSimEnv_{_PPO_POLICY_NAME}_{action}_{_log_ts}.log"

    root_logger = logging.getLogger()
    # Keep this run's handler: the rename below must not touch fw.main's own log
    # handler when delegated.
    _own_file_handler = create_logfile_handler(_log_file_path, _file_level)
    root_logger.addHandler(_own_file_handler)
    root_logger.setLevel(min(root_logger.level, _file_level))

    logger = logging.getLogger("fw.main_with_airsim")
    logger.info("Logging to file: %s", _log_file_path)
    multiprocessing.set_start_method("spawn", force=True)

    from airsim.config.airsim_config import (
        DEFAULT_THROTTLE_VISUAL_GAIN,
        get_default_runtime_settings,
        get_runtime_settings,
        merge_runtime_settings,
    )
    from fw.common.tools.config_utils import get_validated_bool
    from fw.common.tools.path_utils import resolve_path_relative_to_src
    from airsim.train.train_airsim import _resolve_effective_training_settings

    runtime_settings = get_default_runtime_settings()

    try:
        runtime_settings = merge_runtime_settings(get_runtime_settings())
    except Exception as exc:
        logger.warning("Could not load runtime settings (%s). Using built-in defaults.", exc)

    visualization_cfg = runtime_settings.get("visualization", {}) if isinstance(runtime_settings, dict) else {}
    airsim_runtime_cfg = runtime_settings.get("airsim", {}) if isinstance(runtime_settings, dict) else {}

    _, _, effective_training_cfg = _resolve_effective_training_settings(runtime_settings)
    if get_validated_bool(effective_training_cfg, "use_pause_stepping", False):
        if get_validated_bool(effective_training_cfg, "use_sim_time_stepping", False):
            logger.info(
                "Step mode: simContinueForTime(%.3fs)",
                float(effective_training_cfg.get('sim_time_per_action', effective_training_cfg.get('time_step', 0.1))),
            )
        else:
            logger.info(
                "Step mode: simContinueForFrames(%d)",
                int(effective_training_cfg.get('frames_per_step', 1)),
            )
    # Visualization flags switch to visualize mode only without an explicit action
    # override, so a train step delegated from fw.main stays a train step.
    if not _action_was_explicit and (
        get_validated_bool(visualization_cfg, "model_visualise", False)
        or get_validated_bool(visualization_cfg, "inference_visualise", False)
    ):
        if action != "visualize":
            action = "visualize"
            # Rename the log file, which was created with "train" in its name.
            _new_log_file_path = _log_dir / f"AirSimEnv_{_PPO_POLICY_NAME}_{action}_{_log_ts}.log"
            _root_logger = logging.getLogger()
            _old_file_handler = _own_file_handler if _own_file_handler in _root_logger.handlers else None
            if _old_file_handler is not None and _new_log_file_path != _log_file_path:
                _root_logger.removeHandler(_old_file_handler)
                _old_file_handler.close()
                try:
                    _log_file_path.rename(_new_log_file_path)
                    _log_file_path = _new_log_file_path
                except OSError:
                    pass  # Keep logging to the original filename rather than losing the log.
                _new_file_handler = logging.FileHandler(_log_file_path, encoding="utf-8")
                _new_file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
                _new_file_handler.setLevel(_file_level)
                _root_logger.addHandler(_new_file_handler)
                _own_file_handler = _new_file_handler
                logger.info("Log file renamed to: %s", _log_file_path)

    def _run_airsim_visualization_from_runtime() -> None:
        """
        Replay a framework model in UE5 if model_visualise is set, else run the trained
        AirSimEnv policy.
        """

        model_visualise = get_validated_bool(visualization_cfg, "model_visualise", False)
        inference_visualise = get_validated_bool(visualization_cfg, "inference_visualise", False)

        if model_visualise and inference_visualise:
            logger.warning("Both model_visualise and inference_visualise are true. "
                            "Running model_visualise and skipping inference_visualise.")

        ip = airsim_runtime_cfg.get("ip", "")
        port = int(airsim_runtime_cfg.get("port", 41451))
        simulation_speed = float(airsim_runtime_cfg.get("simulation_speed", 1.0))
        save_slot = str(airsim_runtime_cfg.get("save_slot", ""))

        max_steps = int(visualization_cfg.get("max_steps", 14000))
        episodes = int(visualization_cfg.get("episodes", 1))
        device = str(visualization_cfg.get("device", "cpu"))
        log_every = int(visualization_cfg.get("log_every", 50))
        draw_ref = get_validated_bool(visualization_cfg, "draw_calibration_reference", True)

        if model_visualise:
            import airsim.inference.run_visualise_models as run_visualise_models_module

            logging.getLogger("airsim").setLevel(_airsim_log_level)
            run_visualise_models_module.run_visualise_models(
                model_path=str(
                    resolve_path_relative_to_src(
                        str(visualization_cfg.get("model_path", "models/PySimEnv_PPO_policy.zip")),
                        _SRC_DIR,
                    )
                ),
                model_family=str(visualization_cfg.get("model_family", "auto")),
                env_name=str(visualization_cfg.get("environment_name", "auto")),
                ip=ip,
                port=port,
                max_steps=max_steps,
                num_episodes=episodes,
                device=device,
                draw_calibration_reference=draw_ref,
                log_every=log_every,
                save_slot=save_slot,
                simulation_speed=simulation_speed,
                mirror_controls_in_ue5=get_validated_bool(visualization_cfg, "mirror_controls_in_ue5", False),
                animate_steering_in_ue5=get_validated_bool(visualization_cfg, "animate_steering_in_ue5", True),
                animate_throttle_in_ue5=get_validated_bool(visualization_cfg, "animate_throttle_in_ue5", True),
                render_interpolation_steps=int(visualization_cfg.get("render_interpolation_steps", 8)),
                steering_visual_gain=float(visualization_cfg.get("steering_visual_gain", 0.35)),
                throttle_visual_gain=float(
                    visualization_cfg.get("throttle_visual_gain", DEFAULT_THROTTLE_VISUAL_GAIN)
                ),
                use_kinematics_in_ue5=get_validated_bool(visualization_cfg, "use_kinematics_in_ue5", False),
                min_render_hz=float(visualization_cfg.get("min_render_hz", 90.0)),
                max_translation_step=float(visualization_cfg.get("max_translation_step", 0.15)),
                max_yaw_step_deg=float(visualization_cfg.get("max_yaw_step_deg", 1.5)),
                lock_path_in_ue5=get_validated_bool(visualization_cfg, "lock_path_in_ue5", False),
                vehicle_object_name=str(visualization_cfg.get("vehicle_object_name", "")),
                min_log_interval_s=float(visualization_cfg.get("min_log_interval_s", 0.25)),
                bridge_telemetry_hz=float(visualization_cfg.get("bridge_telemetry_hz", 12.0)),
                startup_settle_s=float(visualization_cfg.get("startup_settle_s", 0.4)),
                verbose=get_validated_bool(visualization_cfg, "verbose", _verbose_airsim),
            )
            return

        from airsim.train.train_airsim import run_visualization

        logging.getLogger("airsim").setLevel(_airsim_log_level)
        run_visualization(runtime_settings, verbose=_verbose_airsim)

    if action == "visualize":
        try:
            _run_airsim_visualization_from_runtime()
            raise SystemExit(0)
        except ConnectionError as exc:
            print(f"[main_with_airsim] {exc}")
            print(
                "[main_with_airsim] UE5-dependent AirSim visualisation was requested, "
                "but UE5 is not reachable. Start UE5 in Play mode or disable the "
                "AirSim visualisation flags in runtime_settings.json."
            )
            logger.error(
                "%s. UE5-dependent AirSim visualisation was requested, but UE5 is "
                "not reachable. Start UE5 in Play mode or disable the AirSim "
                "visualisation flags in runtime_settings.json.",
                exc,
            )
            raise SystemExit(1)

    if action == "train":
        from airsim.train.train_airsim import run_training

        metrics = run_training(runtime_settings)
        if metrics:
            logger.info("Training metrics: %s", metrics)

        raise SystemExit(0)
