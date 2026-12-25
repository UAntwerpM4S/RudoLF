# AirSim Integration Manual

This document is the single technical reference for the AirSim integration in RudoLF. It covers installation, configuration, all runtime modes, architecture, and testing.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Installation and Setup](#2-installation-and-setup)
3. [How to Invoke AirSim](#3-how-to-invoke-airsim)
4. [Configuration Reference](#4-configuration-reference)
   - [config.py](#41-configpy)
   - [runtime_settings.json](#42-runtime_settingsjson)
5. [Training](#5-training)
   - [Standard Training](#51-standard-training)
   - [Speed Profiles](#52-speed-profiles)
   - [Curriculum Learning](#53-curriculum-learning)
   - [Transfer Learning](#54-transfer-learning)
   - [Training Session Exports](#55-training-session-exports)
   - [AirSim Training Safeguards](#56-airsim-training-safeguards)
   - [StrictSuccessStoppingCallback](#57-strictsuccessstoppingcallback)
6. [Visualization of Trained Models in AirSim](#6-visualization-of-trained-models-in-airsim)
   - [Model Selection](#61-model-selection)
   - [Visualization Settings](#62-visualization-settings)
7. [Inference of AirSim-Trained Models](#7-inference-of-airsim-trained-models)
8. [Adding Support for New Model Families](#8-adding-support-for-new-model-families)
9. [Architecture](#9-architecture)
   - [Module Layout](#91-module-layout)
   - [Runtime Routing](#92-runtime-routing)
   - [AirSimEnv](#93-airsimenv)
   - [Communication Layer](#94-communication-layer)
   - [Coordinate System](#95-coordinate-system)
   - [Steering Dynamics](#96-steering-dynamics)
   - [Exports](#97-exports)
10. [Testing](#10-testing)

---

## 1. Overview

The AirSim integration layer connects the RudoLF reinforcement learning framework to Unreal Engine 5 via CosysAirSim. It provides three runtime paths:

- **AirSimEnv training** — UE5 physics is the authoritative simulator during PPO training.
- **AirSimEnv inference** — a trained AirSimEnv policy is run against live UE5 state.
- **Framework-model replay** — a framework-trained model (PySimEnv or FhSimEnv) drives physics; UE5 is used as a renderer and visual mirror.

The integration is scoped to the `src/airsim/` package. All AirSim behavior is invoked through the standard framework entry point at `src/fw/main.py` using configuration in `src/fw/config.py` and `src/airsim/config/runtime_settings.json`.

---

## 2. Installation and Setup

### Prerequisites

- Windows machine with Unreal Engine 5 installed.
- The RudoLF UE5 project with the CosysAirSim integration enabled.
- Python 3.12 (or the version that matches the project `.venv`).
- Access to the `package_airsim/cosysairsim.zip` file in the repository root.

### Step 1 — Create and Activate `.venv`

From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Upgrade packaging tools before installing dependencies:

```powershell
python -m pip install --upgrade pip setuptools wheel
```

### Step 2 — Install All Dependencies from `requirements.txt`

```powershell
python -m pip install -r requirements.txt
```

This installs all project dependencies including the base `cosysairsim` package. After this step, `cosysairsim` is present at:

```text
.venv\Lib\site-packages\cosysairsim\
```

### Step 3 — Replace `cosysairsim` with the Bespoke Project Version

The standard pip-installed `cosysairsim` is missing project-specific RPC calls required by RudoLF. You must replace it with the bespoke version bundled in the repository.

1. Locate the bespoke package in the repository root:

```text
package_airsim\cosysairsim.zip
```

2. Extract the contents of `cosysairsim.zip`. The zip contains a `cosysairsim` folder.

3. Delete or rename the installed package folder:

```text
.venv\Lib\site-packages\cosysairsim\
```

4. Copy the extracted `cosysairsim` folder into that exact location:

```text
.venv\Lib\site-packages\cosysairsim\
```

After replacement the import path is unchanged — only the contents differ.

Verify the replacement:

```powershell
python -c "import cosysairsim; print(cosysairsim.__file__)"
```

The printed path must point inside `.venv\Lib\site-packages\cosysairsim\`.

### Step 4 — Prepare UE5

- Open the RudoLF UE5 project.
- Ensure the CosysAirSim plugin is enabled in the project.
- Enter Play mode so the AirSim RPC server becomes reachable.

Default connection parameters expected by RudoLF:

| Parameter | Default                 |
|-----------|-------------------------|
| IP        | `127.0.0.1` (localhost) |
| Port      | `41451`                 |
| Save slot | `simulator_1`           |

These are configurable in `src/airsim/config/runtime_settings.json` under the `airsim` section.

### Step 5 — Validate the Connection

With UE5 running in Play mode:

```powershell
cd src
python -m pytest tests/airsim/communication/test_bridge.py -q
```

Or run the full entry point and check for a successful connection:

```powershell
cd src
python -m fw.main_with_airsim
```

### Step 6 — Optional: Coordinate Calibration

If calibration data is missing or needs to be refreshed:

```powershell
cd src
python -m fw.common.airsim.tools.calibrate_coords
```

This creates or updates `src/airsim/config/calibration.json`, which stores the anchor pair, scale, rotation, and axis mirrors used to convert between framework coordinates (east/north) and AirSim coordinates (north/east).

### Troubleshooting

| Symptom                                  | Cause                              | Fix                                                                                              |
|------------------------------------------|------------------------------------|--------------------------------------------------------------------------------------------------|
| `cosysairsim` imports but RPC calls fail | Public pip version still installed | Re-copy the bespoke folder from `package_airsim/cosysairsim.zip` into `.venv\Lib\site-packages\` |
| UE5 starts but RudoLF does not connect   | Port mismatch or firewall          | Verify port matches `runtime_settings.json`, check firewall                                      |
| Visualisation starts in wrong state      | Save slot reload incomplete        | Verify the save slot exists and UE5 had enough time to reload                                    |

---

## 3. How to Invoke AirSim

**AirSim is only invoked through `src/fw/main.py` and configured in `src/fw/config.py`.**

Direct execution of any file inside `src/airsim/` is not the supported workflow. The framework entry point is always:

```powershell
cd src
python -m fw.main
```

### How Routing Works

The execution decision is made in three layers:

**Layer 1 — `src/fw/config.py`** selects the simulators and the high-level action:

- `env_type` — which environment(s) to run (can be a single name or an ordered list).
- `action` — `"train"` or `"visualize"`.

**Layer 2 — `src/fw/main.py`** executes environments in the configured order:

- Non-AirSim environments (PySimEnv, FhSimEnv, etc.) are batched and run through the generic Trainer.
- Whenever `AirSimEnv` appears in the ordered list, that step is delegated to `fw.main_with_airsim` via `runpy.run_module("fw.main_with_airsim")`.
- The active action is forwarded via the `FW_MAIN_ACTION_OVERRIDE` environment variable; `main_with_airsim` reads it at startup and falls back to `runtime_settings.json` if absent.
- If a delegated AirSim step fails (UE5 unreachable, non-zero exit), that step is skipped and execution continues with remaining environments.

**Layer 3 — `src/fw/main_with_airsim.py`** reads `src/airsim/config/runtime_settings.json` and decides:

- `action = "train"` → AirSimEnv training via `train_airsim.run_training()`.
- `action = "visualize"` → checks runtime flags:
  - `visualization.model_visualise = true` → framework-model replay via `run_visualise_models.py`.
  - `visualization.inference_visualise = true` → AirSimEnv inference via `run_inference.py`.
  - If both flags are true, `model_visualise` wins.
  - If neither flag is set, AirSimEnv inference runs too.

### Runtime Decision Flowchart

```
fw.main (config.py env_type/action)
    │
    ├── non-AirSim env → generic Trainer (profile loaded from config.py)
    │
    └── AirSimEnv entry → fw.main_with_airsim (FW_MAIN_ACTION_OVERRIDE env var)
            │
            ├── action = "train"
            │       └── train_airsim.run_training()
            │               │   (loads VesselProfile from config.py profile key)
            ├── transfer_learning.enabled = true
            │               │       └── build_transfer_policy → SinglePPOAgent(profile) → AirSimEnv → UE5
            │               └── standard
            │                       └── Trainer(profile) → SinglePPOAgent → AirSimEnv → UE5
            │
            └── action = "visualize"
                    ├── model_visualise = true  → run_visualise_models.py (framework replay)
                    ├── inference_visualise = true  → run_inference.py (AirSim inference)
                    └── neither → run_inference.py as well
```

### Verbose Mode

Set `FW_AIRSIM_VERBOSE=1` to enable detailed AirSim and simulator log output:

```powershell
$env:FW_AIRSIM_VERBOSE = "1"
cd src
python -m fw.main
```

---

## 4. Configuration Reference

### 4.1 `config.py`

File: `src/fw/config.py`

This file controls framework-level behavior. For AirSim, three things matter:

#### Environment and Action Keys

| Key        | Type                 | Example                                      | Description                                                                                                                      |
|------------|----------------------|----------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------|
| `env_type` | `str` or `list[str]` | `"AirSimEnv"` or `["PySimEnv", "AirSimEnv"]` | Which environment(s) to run, in order. Include `"AirSimEnv"` to activate the AirSim step.                                        |
| `action`   | `str`                | `"train"` or `"visualize"`                   | High-level mode for all environments.                                                                                            |
| `profile`  | `str`                | `"default_profile"`                          | VesselProfile key loaded from `ProfileRegistry`. Controls speed envelope and scenario parameters threaded into `SinglePPOAgent`. |

Valid `env_type` values: `"PySimEnv"`, `"FhSimEnv"`, `"AirSimEnv"`, `"PySimColavEnv"`, `"LunarLander"`.

Example — AirSim training only:

```python
CONFIG_PARAMETERS = {
    'env_type': ["AirSimEnv"],
    'action': "train",
    'profile': "default_profile",
    ...
}
```

Example — PySimEnv training followed by AirSim training:

```python
CONFIG_PARAMETERS = {
    'env_type': ["PySimEnv", "AirSimEnv"],
    'action': "train",
    ...
}
```

#### AirSim PPO Hyperparameter Overrides

`config.py` defines `AIRSIM_HYPERPARAMETER_OVERRIDES`, which is applied on top of `DEFAULT_HYPERPARAMETERS` whenever `env_name == "AirSimEnv"` is passed to `get_hyperparameters()`. This gives AirSim training its own PPO tuning separate from 2D environments:

| Hyperparameter          | Default (2D) | AirSim override                                           |
|-------------------------|--------------|-----------------------------------------------------------|
| `learning_rate`         | `1e-4`       | `3e-4`                                                    |
| `gamma`                 | `0.95`       | `0.99`                                                    |
| `clip_range`            | `0.05`       | `0.2`                                                     |
| `device`                | `"cpu"`      | `"cuda"` (GPU strongly recommended)                       |
| `steps_per_update`      | one episode  | `training.steps_per_update` (`2048`)                      |
| `eval_frequency`        | `100`        | `training.checkpoint_every_updates` (`5`)                 |
| `episode_return_metric` | `False`      | `True`: `Best_` is judged on the total reward per episode |

The last three are filled in by `train_airsim.run_training()`; a value in `AIRSIM_HYPERPARAMETER_OVERRIDES` takes precedence.

All other hyperparameters (`gae_lambda`, `entropy_coef`, `value_loss_coef`, `max_grad_norm`, `batch_size`, `num_epochs`, etc.) inherit their 2D defaults.

The `get_hyperparameters(agent_name, env_name=None)` function applies the override:

```python
params = DEFAULT_HYPERPARAMETERS[agent_name].copy()
if env_name == "AirSimEnv":
    params.update(AIRSIM_HYPERPARAMETER_OVERRIDES.get(agent_name, {}))
return params
```

This is called inside `run_training()` → `_run_training_with_transfer()` as:

```python
hyperparams = get_hyperparameters(PPO_POLICY_NAME, env_name="AirSimEnv")
```

All AirSim-specific parameters (speed, curriculum, transfer learning, connection, visualization mode) are configured in `runtime_settings.json`, not in `config.py`.

### 4.2 `runtime_settings.json`

File: `src/airsim/config/runtime_settings.json`

This file refines AirSim behavior once the AirSim step is selected. It is read by `fw.main_with_airsim`. All keys have code-level defaults; absent keys fall back to those defaults, not to JSON zeros. A file that is not valid JSON is refused with an error.

The file has four top-level sections:

---

#### `airsim` — Connection and Bridge Settings

| Key                     | Default         | Description                                                                                    |
|-------------------------|-----------------|------------------------------------------------------------------------------------------------|
| `use_airsim`            | `true`          | Master on/off switch for the AirSim bridge.                                                    |
| `ip`                    | `""`            | AirSim RPC host IP. Empty string resolves to `127.0.0.1`.                                      |
| `port`                  | `41451`         | AirSim RPC port.                                                                               |
| `timeout`               | `10.0`          | Connection timeout in seconds.                                                                 |
| `max_retries`           | `3`             | Maximum connection retry attempts.                                                             |
| `health_check_interval` | `30.0`          | Seconds between periodic health-check pings.                                                   |
| `save_slot`             | `"simulator_1"` | UE5 save slot loaded on startup world reload.                                                  |
| `simulation_speed`      | `20.0`          | Base UE5 speed multiplier (used for visualization; training overrides this via speed profile). |
| `csv_log_path`          | `""`            | Optional CSV path for bridge-level low-level telemetry. Empty string disables.                 |

---

#### `training` — Training Behavior

| Key                                | Default                                  | Description                                                                                                                                               |
|------------------------------------|------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------|
| `speed_profile`                    | `"safe"`                                 | Named timing preset. See [Speed Profiles](#52-speed-profiles).                                                                                            |
| `max_policy_updates`               | `400`                                    | The training stops after this many PPO policy updates, or earlier at `max_training_hours`.                                                                |
| `max_training_hours`               | `14.0`                                   | The training stops after the first policy update past this real time in hours. `0` = no limit.                                                            |
| `steps_per_update`                 | `2048`                                   | Collect whole episodes until at least this many steps before each PPO update. `0` = update after every episode.                                           |
| `checkpoint_every_updates`         | `5`                                      | Save the policy as `models/ppo_checkpoint_<update>.zip` every this many updates (about 9 minutes each at 10x).                                            |
| `max_steps`                        | `2400`                                   | Episode step cap during training (4800 s of simulated time at 2.0 s per step; the route takes about 3650 s at 4 m/s).                                     |
| `simulation_speed`                 | `10.0`                                   | UE5 speed multiplier (overridden by the active speed profile). At most 10 with sim-time stepping, see [Speed Profiles](#52-speed-profiles).               |
| `use_pause_stepping`               | `true`                                   | Deterministic pause-step mode. Recommended for all non-debug runs.                                                                                        |
| `use_sim_time_stepping`            | `true`                                   | Advance each RL step by a fixed simulated time via `simContinueForTime()`. Requires `use_pause_stepping`.                                                 |
| `sim_time_per_action`              | `2.0`                                    | Simulated seconds per RL action when `use_sim_time_stepping` is active.                                                                                   |
| `frames_per_step`                  | `8`                                      | UE5 physics frames per RL step when using frame stepping (not sim-time stepping).                                                                         |
| `time_step`                        | `2.0`                                    | Nominal RL step duration (overwritten by `sim_time_per_action` when both pause flags are active).                                                         |
| `physics_update_timeout`           | `1.2`                                    | Watchdog timeout (s) waiting for step completion. For a sim-time step it counts on top of the real time the step takes.                                   |
| `state_poll_interval`              | `0.003`                                  | Polling cadence (s) waiting for UE5 to re-pause after a step.                                                                                             |
| `normalize_reward`                 | `true`                                   | Scale shaped reward into `[-1, 1]` before PPO consumes it.                                                                                                |
| `reward_normalization_scale`       | `5.0`                                    | Absolute scale used for reward clipping.                                                                                                                  |
| `reset_mode`                       | `"rewind_pose"`                          | `rewind_pose` teleports to start without a full bridge reset. `bridge_reset` uses the heavier AirSim reset path.                                          |
| `load_world_on_start`              | `true`                                   | Issue one save-slot world reload at startup to force the spawn state.                                                                                     |
| `capture_live_start_pose`          | `true`                                   | After startup reload settles, adopt the live spawn pose as the reset anchor.                                                                              |
| `no_rendering_mode`                | `true`                                   | Disable UE5 scene rendering during training (keeps physics active, reduces GPU load).                                                                     |
| `draw_calibration_reference`       | `false`                                  | Draw calibration ridges, route line, and markers during training.                                                                                         |
| `episode_log_path`                 | `"logs/airsim_training_episode_log.csv"` | CSV path for the training telemetry: every 5th step and the last step of each episode. Empty string disables.                                             |
| `progress_log_interval_steps`      | `100`                                    | Print a training heartbeat every N AirSim steps. `0` disables.                                                                                            |
| `log_pause_watchdog_warnings`      | `false`                                  | Print pause watchdog timeout warnings (false keeps output clean).                                                                                         |
| `control_interface`                | `"car_physics"`                          | UE5 control interface. Keep `"car_physics"` for the current ship setup.                                                                                   |
| `observation_profile`              | `"ppo_route_relative_car"`               | Observation contract. See [AirSimEnv](#93-airsimenv).                                                                                                     |
| `guidance_assist_enabled`          | `false`                                  | Add a residual guidance correction to policy outputs. Disabled for PPO training stability.                                                                |
| `steering_dynamics_enabled`        | `true`                                   | Apply vessel-like steering dynamics before controls are sent to UE5.                                                                                      |
| `steering_smoothing_alpha`         | `0.65`                                   | Low-pass blend factor for steering dynamics. Higher = tracks policy faster.                                                                               |
| `max_steering_rate_per_second`     | `3.2`                                    | Maximum steering change per simulated second in normalized `[-1, 1]` space.                                                                               |
| `target_speed_ms`                  | `4.0`                                    | Speed (m/s) at which the reward is highest. UE5 limits the ship to 5.6 m/s.                                                                               |
| `max_throttle`                     | `0.1`                                    | UE5 throttle (0 to 1) of the policy's highest throttle action. About 0.03 holds 4 m/s.                                                                    |
| `max_start_speed_ms`               | `4.5`                                    | Each training episode starts at a random speed (m/s) between 0 and this.                                                                                  |
| `guidance_residual_steering_scale` | `0.45`                                   | Guidance residual steering blend scale. Only applies when `guidance_assist_enabled = true`.                                                               |
| `guidance_residual_throttle_scale` | `0.55`                                   | Guidance residual throttle blend scale. Only applies when `guidance_assist_enabled = true`.                                                               |
| `latency_warning_threshold`        | _(not set)_                              | Optional float (seconds). If a UE5 step round-trip exceeds this value, a latency warning is logged. Absent by default — add the key to enable.            |
| `curriculum_enabled`               | `false`                                  | Activate checkpoint-based episode start randomization. See [Curriculum Learning](#53-curriculum-learning).                                                |
| `curriculum_window_size`           | `8`                                      | Initial number of checkpoints in the start window.                                                                                                        |
| `curriculum_target_checkpoint`     | _(not set)_                              | Optional integer. If set, overrides the computed initial frontier checkpoint position. When absent the frontier is derived from `curriculum_window_size`. |
| `curriculum_frontier_increment`    | `4`                                      | Checkpoints added to frontier per advancement.                                                                                                            |
| `curriculum_window_increment`      | `6`                                      | Window size growth per advancement.                                                                                                                       |
| `curriculum_success_patience`      | `2`                                      | Consecutive clean successes required before frontier advances.                                                                                            |
| `curriculum_randomization_scale`   | `0.0`                                    | Optional Gaussian start-position noise in metres.                                                                                                         |

---

#### `visualization` — Visualization and Inference Behavior

| Key                          | Default                             | Description                                                                                                                           |
|------------------------------|-------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------|
| `model_visualise`            | `true`                              | Run framework-model replay in UE5 via `run_visualise_models.py`.                                                                      |
| `inference_visualise`        | `false`                             | Run AirSimEnv inference via `run_inference.py`.                                                                                       |
| `model_family`               | `"auto"`                            | Adapter selector for replay: `auto`, `pysim`, or `fhsim`. `auto` infers from checkpoint filename.                                     |
| `model_path`                 | `"models/PySimEnv_PPO_policy.zip"`  | Path to the framework `.zip` policy used by `run_visualise_models`. Relative to repo root or absolute.                                |
| `inference_model_path`       | `"models/AirSimEnv_PPO_policy.zip"` | Path to the AirSim `.zip` policy used by `run_inference`. Ignored when `model_visualise` is true.                                     |
| `environment_name`           | `"auto"`                            | Framework environment name for replay. `auto` lets the adapter resolve it.                                                            |
| `episodes`                   | `1`                                 | Number of replay/inference episodes before the visualizer exits.                                                                      |
| `max_steps`                  | `60000`                             | Episode step cap for visualization.                                                                                                   |
| `device`                     | `"cpu"`                             | PyTorch device for policy inference during visualization (`"cpu"` or `"cuda"`).                                                       |
| `log_every`                  | `50`                                | Print a step log line every N steps.                                                                                                  |
| `draw_calibration_reference` | `true`                              | Draw calibration ridges, route line, and markers during visualization.                                                                |
| `mirror_controls_in_ue5`     | `true`                              | Stream policy control outputs to the UE5 vehicle during replay.                                                                       |
| `animate_steering_in_ue5`    | `false`                             | Play the steering servo animation on the UE5 vehicle during replay.                                                                   |
| `animate_throttle_in_ue5`    | `false`                             | Play the throttle animation on the UE5 vehicle during replay.                                                                         |
| `steering_visual_gain`       | `0.35`                              | Scales steering output before sending to UE5 animation.                                                                               |
| `throttle_visual_gain`       | `0.892`                             | Scales throttle so UE5 visual matches the framework speed envelope.                                                                   |
| `render_interpolation_steps` | `8`                                 | Sub-steps interpolated between policy steps when mirroring motion to UE5. Higher = smoother.                                          |
| `use_kinematics_in_ue5`      | `false`                             | Drive UE5 vehicle via kinematics API instead of car-physics controls during replay.                                                   |
| `min_render_hz`              | `90.0`                              | Minimum render loop rate in Hz.                                                                                                       |
| `max_translation_step`       | `0.15`                              | Maximum position delta (m) per render frame during motion interpolation.                                                              |
| `max_yaw_step_deg`           | `1.5`                               | Maximum yaw rotation (degrees) per render frame during motion interpolation.                                                          |
| `vehicle_object_name`        | `""`                                | UE5 actor name of the vehicle to control. Empty string uses the AirSim default vehicle.                                               |
| `lock_path_in_ue5`           | `false`                             | Freeze the drawn route path in place so it does not redraw during replay.                                                             |
| `min_log_interval_s`         | `0.25`                              | Minimum real-time interval (s) between step-log prints. Prevents log flooding at high simulation step rates.                          |
| `bridge_telemetry_hz`        | `12.0`                              | Rate (Hz) at which bridge telemetry is sampled and appended to the session exporter during replay.                                    |
| `startup_settle_s`           | `0.4`                               | Seconds to wait after world-reload before starting replay — allows UE5 physics to stabilize before the first policy step.             |
| `verbose`                    | `false`                             | Enable verbose AirSim and simulator log output during visualization. Inherits from `FW_AIRSIM_VERBOSE` env var if not explicitly set. |

---

#### `transfer_learning` — Transfer from 2D to AirSimEnv

| Key                    | JSON default                       | Description                                                                                                                                                                                                                                                                                                                         |
|------------------------|------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `enabled`              | `true`                             | Initialise the AirSimEnv policy from a pretrained 2D checkpoint instead of random weights.                                                                                                                                                                                                                                          |
| `source_policy_path`   | `"models/FhSimEnv_PPO_policy.zip"` | Path to the 2D `.zip` policy (relative to repo root or absolute). Either `FhSimEnv_PPO_policy.zip` or `PySimEnv_PPO_policy.zip` — both are 13-dim observation (17-dim with wind and current), 2-dim action.                                                                                                                                                        |
| `freeze_shared_layers` | `true`                             | When `true`, freeze **only** `shared_network[2]` (the 256→128 backbone hidden layer). The mapping layer (`shared_network[0]`) and the actor/critic heads remain trainable so the policy distribution can adapt to AirSim's 3D physics and reward structure. When `false`, no parameters are frozen and the full network fine-tunes. |

> **Important behavior change (sprint 11–12 fix):** Earlier revisions froze every transferred layer — including the actor and critic heads — when `freeze_shared_layers = true`. That locked the policy distribution and prevented the agent from getting past the first significant route bend (~checkpoint 33). The current implementation freezes only the backbone hidden layer; the actor head, critic head, and mapping layer all keep `requires_grad = True`. This matches the long-standing docstring intent in `transfer_learning.py` and is what makes Phase 1 (freeze ON) usable as a learning phase rather than a hard ceiling.

---

## 5. Training

### 5.1 Standard Training

Set in `src/fw/config.py`:

```python
CONFIG_PARAMETERS = {
    'env_type': ["AirSimEnv"],
    'action': "train",
}
```

Run:

```powershell
cd src
python -m fw.main
```

AirSim training behavior is controlled by the `training` section of `runtime_settings.json`. The default settings use the `safe` speed profile, pause stepping with sim-time stepping, reward normalization, and no curriculum or transfer learning.

Training stops when the number of PPO policy updates reaches `training.max_policy_updates` (default: `400`), or after the first update past `training.max_training_hours` (default: `14`).

Policies are saved in `src/models/`:

| File                            | Saved                                                                      |
|---------------------------------|----------------------------------------------------------------------------|
| `AirSimEnv_PPO_policy.zip`      | At the end of a completed training                                         |
| `Best_AirSimEnv_PPO_policy.zip` | From the 21st update on, at each new highest mean total reward per episode |
| `ppo_checkpoint_<n>.zip`        | Every `training.checkpoint_every_updates` updates                          |
| `ppo_interrupt_<n>.zip`         | After Ctrl+C                                                               |
| `ppo_crash_<n>.zip`             | When the training ends with an error, such as a lost UE5 connection        |

Training telemetry is written (every 5th step and the last step of each episode) to `logs/airsim_training_episode_log.csv` (path configurable via `training.episode_log_path`).

The vessel speed profile is loaded from `config.py` (`profile` key, e.g. `"default_profile"`) and threaded through to `SinglePPOAgent`. The profile must be registered in `ProfileRegistry`.

#### Startup Log Analysis

If `training.episode_log_path` points to an existing CSV from a previous run, `train_airsim` reads and analyzes it at startup before training begins, printing a summary like:

```
============================================================
  AIRSIM TRAINING LOG ANALYSIS
============================================================
  Rows analysed:             18423
  Episodes analysed:         312
  Median max checkpoint:     9
  Modal max checkpoint:      7
  Best max checkpoint:       22
  High-speed off-track rate: 14.2%
============================================================
```

This summary is informational only — it does not automatically configure curriculum settings. Use the values to decide appropriate `curriculum_target_checkpoint` and `curriculum_window_size` before the next run. The recommendation logic (see [Training Log Analysis in Section 5.7](#57-strictsuccessstoppingcallback)) derives a suggested frontier as `max(window, median+2, modal+1)` and a window in the range `[6, 10]`.

#### 5.1.1 Recommended Operating Environment for Training

The following workstation setup is recommended for any AirSim training run — normal PPO, transfer learning, and curriculum learning — to steer maximum GPU and CPU resources toward the headless physics pass and keep the RPC link stable:

1. **Disconnect any secondary monitor**, or mark it as inactive via Windows display settings (`Win + P → PC screen only`, or "Show only on 1" in _Display settings_). A connected secondary monitor — even when idle — splits the GPU's rendering bandwidth between displays and adds frame-pacing overhead.
2. **Launch the M4SAirsim - Trainingmode`.exe` build in full screen**. Use `Alt + Enter` or the in-app full-screen toggle. The packaged `.exe` strips editor overhead and gives the simulation the entire window.
3. **Keep OS focus on the AirSim window**. Windows lowers the rendering and input priority of unfocused fullscreen processes. Do not Alt-Tab away during training; if you need to view logs, place the terminal on the _same_ monitor or run training from a separate keystroke-driven shell that does not steal focus.
4. **Effect on resources**: the GPU rendering budget collapses to the physics pipeline only (`training.no_rendering_mode = true`), the CPU is no longer time-sliced between display compositing and AirSim physics, and the per-RL-step latency stabilizes. Empirically this reduces step jitter and lowers the chance that the pause watchdog (`physics_update_timeout = 1.2 s`) trips.
5. **RPC link is unaffected**. The Cosys AirSim ↔ RudoLF communication runs over TCP `127.0.0.1:41451` independently of display state. Pause-stepping and sim-time stepping do not depend on whether AirSim is focused, full-screen, or even visible — but bringing AirSim into focus prevents the OS from throttling the underlying simulation process, which is what actually matters for throughput. Bridge telemetry and run-event logging continue to flush normally.

This setup is documented as a manual operating-procedure step. It is not enforced in code; the framework will run with a second monitor connected or in windowed mode, just less efficiently.

### 5.2 Speed Profiles

`training.speed_profile` selects a named timing preset that overwrites `simulation_speed`, `use_pause_stepping`, `use_sim_time_stepping`, `sim_time_per_action`, `frames_per_step`, `time_step`, `physics_update_timeout`, and `state_poll_interval`.

| Profile  | Sim speed    | Pause stepping | Sim-time stepping | sim_time_per_action | frames_per_step | Recommended use                                 |
|----------|--------------|----------------|-------------------|---------------------|-----------------|-------------------------------------------------|
| `safe`   | 10×          | yes            | yes               | 2.0 s               | 8               | Training (default)                              |
| `normal` | 1×           | no             | no                | —                   | 1               | Debug / real-time                               |
| `custom` | configurable | configurable   | configurable      | configurable        | configurable    | Manual override (uses explicit training values) |

An unknown profile name is refused. A named profile overrides the timing keys above; a warning is logged when one of them has another value in the JSON.

`safe` runs at 10× because UE5 times the steps with its own clock, which is stuck above about 10.2×.

When `use_pause_stepping = true` and `use_sim_time_stepping = true`, the effective `time_step` is set to `sim_time_per_action` at runtime regardless of the `time_step` JSON value.

Set in `runtime_settings.json`:

```json
"training": {
    "speed_profile": "safe"
}
```

### 5.3 Curriculum Learning

Curriculum learning is activated by setting `training.curriculum_enabled = true` in `runtime_settings.json`.

Episode start positions are drawn from a sliding window of checkpoints. After a configurable number of consecutive clean successes, the frontier advances and the window expands, progressively exposing the full route.

#### Success Criterion

An episode counts as a curriculum success only when **all three conditions** are met:

1. `checkpoint_index > curriculum_frontier_index` — the agent passed the current frontier checkpoint.
2. `not collision` — no physical collision occurred.
3. `not offtrack` — the vessel did not exit the cross-track limit at any point.

This means drifting past the frontier out-of-bounds is explicitly **not** a success. The agent must navigate cleanly through the frontier checkpoint; any collision or offtrack event resets the streak to zero regardless of how many checkpoints were passed.

#### Window and Frontier Mechanics

- The initial frontier is set to `min(curriculum_window_size, len(checkpoints) - 2)` at env construction.
- The start window spans from `max(0, frontier - window_size + 1)` to `frontier` (inclusive).
- Each episode, a start checkpoint is drawn uniformly at random from this window.
- After `curriculum_success_patience` consecutive clean successes, the frontier advances by `curriculum_frontier_increment` checkpoints and the window grows by `curriculum_window_increment`.
- Frontier and window are clamped so they never exceed the route length.

#### Terminal Output

Curriculum learning prints one line per episode and one additional line on frontier advancement:

```
[Curriculum] Episode PASS | checkpoints passed: 14/22 | frontier: 12 | streak: 1/2
[Curriculum] Episode FAIL | checkpoints passed: 6/22  | frontier: 12 | streak: 0/2
[Curriculum] Frontier advanced: 12 → 16 | window: 8 → 14 checkpoints | start range: [2–16]
```

- `PASS` / `FAIL` reflects whether the episode met all three success conditions.
- `checkpoints passed` shows `checkpoint_index / total_checkpoints`.
- `frontier` is the current frontier checkpoint index.
- `streak` is `current_streak / patience` (shown before the internal counter updates).
- On advancement, old and new frontier, window size, and the resulting start range are printed.

#### Configuration

Curriculum keys in `runtime_settings.json` under `training`:

| Key                              | Default     | Description                                                                                                                                          |
|----------------------------------|-------------|------------------------------------------------------------------------------------------------------------------------------------------------------|
| `curriculum_enabled`             | `false`     | Activates checkpoint-based episode start randomization.                                                                                              |
| `curriculum_window_size`         | `8`         | Initial number of checkpoints in the start window.                                                                                                   |
| `curriculum_frontier_increment`  | `4`         | Checkpoints added to frontier on each advancement.                                                                                                   |
| `curriculum_window_increment`    | `6`         | Window size growth per advancement.                                                                                                                  |
| `curriculum_success_patience`    | `2`         | Consecutive clean successes required before frontier advances.                                                                                       |
| `curriculum_target_checkpoint`   | _(not set)_ | Optional. If set, overrides the derived initial frontier. Useful to seed CL from a known good checkpoint number rather than the window-size default. |
| `curriculum_randomization_scale` | `0.0`       | Optional Gaussian start-position noise in metres.                                                                                                    |

Enable curriculum:

```json
"training": {
    "curriculum_enabled": true,
    "curriculum_window_size": 8,
    "curriculum_frontier_increment": 4,
    "curriculum_window_increment": 6,
    "curriculum_success_patience": 2
}
```

`TrainingLogSummary` (`src/fw/common/airsim/tools/airsim_training_session.py`) reads the episode CSV and recommends a curriculum frontier checkpoint based on median/modal checkpoint progress and high-speed offtrack ratios.

### 5.4 Transfer Learning

Transfer learning initializes the AirSimEnv policy from a pretrained 2D checkpoint (PySimEnv or FhSimEnv) instead of random weights. It is implemented in `src/airsim/train/transfer_learning.py`.

Both supported 2D checkpoints (`PySimEnv_PPO_policy.zip`, `FhSimEnv_PPO_policy.zip`) have:

- **input_dim = 13** (2D observation space; 17 with wind and current)
- **output_dim = 2** (steering, throttle)

AirSimEnv has **input_dim = 18** and **output_dim = 2**. Action dimensions match (transfer allowed) and the target input space is strictly larger than the source (`extra_input_dims = 5`, or 1 for a wind/current policy).

#### Recommended 3-Phase Training Strategy

The recommended workflow for producing a robust AirSimEnv policy is a sequential three-phase process. Each phase loads the previous phase's saved AirSimEnv checkpoint as its source.

**Phase 1 — Backbone-preserving warm start (freeze ON, curriculum OFF)**

Transfer the 2D weights and freeze only the backbone hidden layer (`shared_network[2]: 256→128`). The mapping layer (`shared_network[0]: 18→256`, random-init) and the actor + critic heads (transferred from the 2D source) all remain trainable. The frozen backbone preserves the pretrained mid-level feature representation while the rest of the network adapts to the 18-dim AirSim observation and the UE5 reward structure.

```json
"transfer_learning": {
    "enabled": true,
    "source_policy_path": "models/FhSimEnv_PPO_policy.zip",
    "freeze_shared_layers": true
},
"training": {
    "curriculum_enabled": false,
    "max_policy_updates": 150
}
```

**Phase 2 — Full fine-tuning (freeze OFF, curriculum OFF)**

Load the Phase 1 checkpoint as the new source. With both source and target being AirSimEnv policies (identical 18-dim input, 2-dim output), every transferable layer including `shared_network[0]` matches in shape and is copied directly. All layers are then unfrozen for full fine-tuning.

```json
"transfer_learning": {
    "enabled": true,
    "source_policy_path": "models/AirSimEnv_Phase1_policy.zip",
    "freeze_shared_layers": false
},
"training": {
    "curriculum_enabled": false,
    "max_policy_updates": 200
}
```

**Phase 3 — Curriculum optimization (freeze OFF, curriculum ON)**

Load the Phase 2 checkpoint. Enable curriculum learning to progressively expose harder start positions as the agent demonstrates competence. All layers remain trainable.

```json
"transfer_learning": {
    "enabled": true,
    "source_policy_path": "models/AirSimEnv_Phase2_policy.zip",
    "freeze_shared_layers": false
},
"training": {
    "curriculum_enabled": true,
    "curriculum_window_size": 8,
    "curriculum_frontier_increment": 4,
    "curriculum_success_patience": 2,
    "max_policy_updates": 300
}
```

#### Mapping Layer Strategy

The `ActorCriticNetwork` first layer `shared_network[0]: Linear(input_dim → 256)` is the mapping layer. Its behavior during transfer depends on whether the source and target input dimensions match:

| Source → Target                                     | `shared_network[0]` behavior                                                                                                                                                                                                                                                                                                  |
|-----------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 13-dim → 18-dim (PySim/FhSim → AirSim)              | Shape mismatch (`13×256` vs `18×256`). Layer is **not** transferred. It remains randomly initialised by `PPOPolicy.__init__()` and is always trainable. This is the implicit mapping layer that learns to project the extra 5 AirSim observation dimensions into the feature space that the deeper layers already understand. |
| 18-dim → 18-dim (AirSim Phase 1 → AirSim Phase 2/3) | Shapes match. The layer **is** transferred from source. Whether it stays trainable depends on `freeze_shared_layers`: when `false` (typical for Phase 2/3) it is trainable; when `true` it is still trainable because only the backbone is frozen.                                                                            |

There is **no** orthogonal re-init step for the mapping layer — earlier revisions had a `mapping_layer_init_gain` parameter, but that has been removed in favor of relying on `PPOPolicy`'s own initialization. If a future regression reintroduces gradient explosion at training start, dampening the mapping layer init is the first place to look.

#### Transferable Layers

The following layers are candidates for transfer (in order). Each is transferred only if both source and target have identical tensor shapes:

| Key                       | Transfer condition (13→18 case)                                                      | Transfer condition (18→18 case)                                                      |
|---------------------------|--------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------|
| `shared_network.0.weight` | Skipped (shape mismatch `13×256` vs `18×256`)                                        | Transferred                                                                          |
| `shared_network.0.bias`   | Skipped (paired with weight)                                                         | Transferred                                                                          |
| `shared_network.2.weight` | Transferred (256→128 shape is invariant)                                             | Transferred                                                                          |
| `shared_network.2.bias`   | Transferred                                                                          | Transferred                                                                          |
| `actor_mean.weight`       | Transferred (action dims match)                                                      | Transferred                                                                          |
| `actor_mean.bias`         | Transferred                                                                          | Transferred                                                                          |
| `actor_log_std`           | **Not transferred — kept at target init (`log_std = -0.5`) to preserve exploration** | **Not transferred — kept at target init (`log_std = -0.5`) to preserve exploration** |
| `critic.weight`           | Transferred                                                                          | Transferred                                                                          |
| `critic.bias`             | Transferred                                                                          | Transferred                                                                          |

`actor_log_std` is intentionally excluded from `_TRANSFERABLE_KEYS` — see the [Exploration Strategy](#exploration-strategy--why-actor_log_std-is-not-transferred) sub-section below for the rationale.

#### Compatibility Requirements

- Action dimensions must match between source and target. PySim, FhSim, and AirSim all use a 2-dim action space (steering, throttle).
- `target_input_dim >= source_input_dim`. PySim/FhSim (13, or 17 with wind and current) → AirSim (18) satisfies this.
- A `TransferIncompatibilityError` (subclass of `ValueError`) is raised with a descriptive message — including the actual source and target dimensions — if either condition fails.

#### Freezing Behavior

With `freeze_shared_layers = true`, only the backbone hidden layer is frozen:

```python
_BACKBONE_KEYS = frozenset({"shared_network.2.weight", "shared_network.2.bias"})
```

All other transferred parameters — `shared_network[0]` (mapping layer), `actor_mean.weight`, `actor_mean.bias`, `critic.weight`, `critic.bias` — retain `requires_grad = True`. `actor_log_std` is left at its fresh `PPOPolicy` init (`-0.5`) and is also trainable. This is essential for convergence: freezing the actor head locks the policy's action distribution to its 2D form and the agent cannot learn AirSim-specific steering responses.

With `freeze_shared_layers = false`, no parameters are frozen after transfer. The full network fine-tunes.

#### Source Loading

The source policy is always loaded on CPU for weight extraction, regardless of the target device. This means any checkpoint saved on CPU or CUDA can serve as source for any training device. Weight tensors are moved to the target device automatically during copy.

#### Trainer Bypass

The transfer learning path does **not** use the generic `Trainer`. It calls `_run_training_with_transfer()` (in `train_airsim.py`) which:

1. Builds AirSim-specific hyperparameters via `get_hyperparameters(PPO_POLICY_NAME, env_name="AirSimEnv")`.
2. Constructs `SinglePPOAgent(profile, environment, **hyperparams)` directly.
3. Calls `build_transfer_policy()` to produce the initialised `PPOPolicy` with weights transferred and freeze applied.
4. Replaces `agent.policy` with the transfer policy in-place.
5. Reinitialises `agent.optimizer` as `Adam(filter(lambda p: p.requires_grad, params), lr=learning_rate)` — the `filter` guarantees that frozen parameters (just the backbone, when `freeze_shared_layers=true`) receive no gradient updates.
6. Calls `agent.learn(stop_condition)` directly.

This bypass is necessary because `Trainer.train()` creates a fresh agent internally, which is too late to inject the transferred weights before training starts. If `build_transfer_policy()` fails (`TransferIncompatibilityError` or `RuntimeError`), training falls back to random-weight training with a clear printed message.

#### Terminal Output

Transfer learning prints a topology report and a transfer summary on startup. Example for the typical Phase 1 case (13→18, freeze ON):

```
==========================================================
  Transfer Learning — Network Topology Comparison
==========================================================
  Source input dim   : 13  (2D policy)
  Target input dim   : 18  (AirSimEnv)
  Extra input dims   : 5  (handled by mapping layer)
  Source output dim  : 2
  Target output dim  : 2
  Output compatible  : True
  Transferable hidden layers (shared_network[2], actor, critic):
    [0] Linear(256 → 128)
  Mapping layer      : shared_network[0] — random-init, trainable
                       Linear(18 → 256)
==========================================================

[TransferLearning] Source device : cpu (weight extraction)
[TransferLearning] Target device : cuda:0
[TransferLearning] Transferred 6 layer(s): ['shared_network.2.weight', 'shared_network.2.bias', 'actor_mean.weight', 'actor_mean.bias', 'critic.weight', 'critic.bias']
[TransferLearning] Trainable: 197,248 / 230,402 params (backbone frozen, mapping+heads trainable, actor_log_std kept at fresh init)
```

In the 18→18 case (Phase 2/3), `Transferred 8 layer(s)` instead of 6 — `shared_network.0.weight` and `shared_network.0.bias` are also copied. `actor_log_std` is still excluded.

#### Exploration Strategy — Why `actor_log_std` is Not Transferred

A converged 2D policy frequently collapses `actor_log_std` to very negative values on one or more action dimensions — typical at the end of a successful PySimEnv/FhSimEnv training run, where the optimal steering and throttle become near-deterministic. Copying that converged `log_std` into the AirSim target effectively freezes exploration on those dimensions. The agent then dies at the same pose every episode, advantage estimates collapse toward zero, and PPO's small `clip_range` (0.2 for AirSim) cannot recover.

By dropping `actor_log_std` from `_TRANSFERABLE_KEYS`, the target policy keeps its freshly initialised `log_std = -0.5`, restoring proper exploration in the new 3D environment. The actor _mean_ (`actor_mean.weight`, `actor_mean.bias`) is still transferred, so the prior action knowledge is preserved; only the exploration spread is reset. This contract is verified by the regression test `test_actor_log_std_is_not_transferred` in `tests/airsim/train/test_transfer_learning.py`.

### 5.5 Training Session Exports

Every AirSim training run (both standard and transfer learning) creates a timestamped session directory managed by `AirSimTrainingSession` (`src/fw/common/airsim/tools/airsim_training_session.py`).

#### Session Directory

```text
logs/airsim_training_sessions/AirSimEnv_PPO_{YYYYMMDD_HHMMSS}/
```

The directory is created at the start of training and all files are finalized (flushed and closed) when training ends — either normally or after a `KeyboardInterrupt`.

Example reference runs already committed in the repository (17 total between 2026-04-17 and 2026-05-12):

- `AirSimEnv_PPO_20260512_073557` — 41/400 iterations, best mean reward 0.302, `simulation_speed=20.0`, `reset_mode=rewind_pose`, save slot `simulator_1`, not interrupted.
- `AirSimEnv_PPO_20260511_201238` — 21/400 iterations, user-interrupted; demonstrates that `interrupted: true` is correctly set in `metadata.json` and that the `ppo_interrupt_{N}.zip` safeguard checkpoint is written before the process exits.
- `AirSimEnv_PPO_20260511_145027` — earlier same-day run, used to validate that route plot and metrics plot regenerate correctly across consecutive sessions.

#### Session Files

| File                                       | Contents                                                                                                                                                                                     |
|--------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `run_log.csv`                              | Per-episode structured events emitted by the environment during training (see fields below)                                                                                                  |
| `training_metrics.csv`                     | Per-PPO-iteration: reward, loss, advantage — same data used for the metrics plot                                                                                                             |
| `training_metrics.png`                     | Multi-panel training curve: normalized reward, loss, and advantage over iterations; plus per-episode max checkpoint progress                                                                 |
| `route_plot.png`                           | Overhead route overview with respawn scatter, checkpoint hit scatter, obstacle/waterway polygons, and target marker                                                                          |
| `metadata.json`                            | Session metadata: paths, config, interrupted flag, skipped short rollouts, best mean reward, stop rule, route summary                                                                        |
| `<env>_<agent>_iterations_<timestamp>.csv` | Per-iteration log from `TrainingIterationLogger` (reward, loss, advantage, elapsed time). The exact filename is built by `TrainingIterationLogger` from env name, agent type, and timestamp. |

#### `run_log.csv` Fields

Each row is one environment-emitted event (e.g. `episode_finished`, `respawn`, `checkpoint_passed`):

| Field                                                   | Description                                                                |
|---------------------------------------------------------|----------------------------------------------------------------------------|
| `timestamp_utc`                                         | UTC wall-clock time of the event                                           |
| `event_type`                                            | Event kind: `episode_finished`, `respawn`, `checkpoint_passed`, etc.       |
| `env_slot` / `env_pid`                                  | Vectorized environment slot index and subprocess PID                       |
| `episode` / `episode_step`                              | Episode number and step within that episode                                |
| `outcome`                                               | `success`, `collision`, `offtrack`, `timeout`, `truncated`, `disconnected`, `state_unavailable`, `collision_unavailable` |
| `start_checkpoint_index`                                | Curriculum start checkpoint used for this episode                          |
| `checkpoint_index`                                      | Furthest checkpoint reached                                                |
| `route_progress_m` / `route_progress_ratio`             | Distance and fraction of route completed                                   |
| `cross_track_error`                                     | Final cross-track error (m)                                                |
| `ship_x` / `ship_y` / `heading_deg` / `speed`           | Framework-frame position and velocity at episode end                       |
| `reward` / `raw_reward`                                 | Normalized and unnormalized episode reward                                 |
| `terminated` / `truncated`                              | Terminal flags                                                             |
| `start_x` / `start_y` / `start_heading_deg`             | Episode spawn position                                                     |
| `airsim_x` / `airsim_y` / `airsim_z` / `airsim_yaw_deg` | UE5-frame position at event time                                           |
| `details_json`                                          | Any extra fields that don't map to a column, serialized as JSON            |

#### Training Metrics Plot

`training_metrics.png` contains 3 or 4 panels depending on whether run-log data is available:

1. **Reward** — normalized mean episode reward per iteration (raw + 5-iteration rolling average).
2. **Loss** — normalized PPO loss per iteration.
3. **Advantage** — normalized mean advantage per iteration.
4. **Max Checkpoint per Episode** _(only if `run_log.csv` exists)_ — furthest checkpoint index per training episode, with rolling average. Shows curriculum progression visually.

All series are auto-normalized to `[-1, 1]` with raw range annotated on each panel.

#### Route Plot

`route_plot.png` renders:

- **Overall area** (brown polygon) — from `env_Sche_no_scale.csv`.
- **Waterway / obstacles** (red polygon) — from `env_Sche_250cm_no_scale.csv`.
- **Route** (green dashed) — the densified route centerline.
- **Checkpoint circles** (gray) — each checkpoint's acceptance radius.
- **Respawn scatter** (blue) — every episode start position logged during training.
- **Checkpoint hits** (orange) — every checkpoint passage logged during training.
- **Target** (red ×) — the final route target.

This plot is saved headlessly (Matplotlib `Agg` backend) and requires no display.

### 5.6 AirSim Training Safeguards

`SinglePPOAgent` (`src/fw/policies/single_ppo_agent.py`) applies these AirSim-specific safeguards during `learn()`:

#### 1. Untrainable Episode Filtering

Episodes with fewer than `MINIMUM_TRAINABLE_TRAJECTORY_LENGTH = 2` steps are discarded before PPO optimization via `filter_trainable_episodes()`. A count of skipped episodes is tracked and included in `metadata.json` as `skipped_short_rollouts`. One-step episodes produce degenerate advantage estimates and are always excluded.

#### 2. Best Policy Save Threshold

The best policy (highest mean total reward of the episodes of one update, saved before that update changes it) is only saved after `MINIMUM_ITERATIONS_FOR_BEST_SAVE = 20` iterations. This prevents saving a policy that happened to score well on a warm-up batch before the agent has had meaningful training.

#### 3. Consecutive Untrainable Batch Abort

If every episode in a batch is too short to train on, the batch is untrainable. After `MAX_CONSECUTIVE_UNTRAINABLE_AIRSIM_BATCHES = 25` consecutive untrainable batches, `learn()` raises `RuntimeError("untrainable rollout batches")` to abort training. This prevents the agent from looping forever when UE5 returns only trivially short episodes (e.g. immediate collision on every reset).

```text
25 consecutive untrainable batches → RuntimeError
```

With `training.steps_per_update` set, a batch is only untrainable if all its episodes are too short.

#### 4. Interrupt Checkpoint

When `KeyboardInterrupt` is raised during training (e.g. Ctrl+C), `learn()` immediately saves the current policy before re-raising:

```python
_interrupt_checkpoint = f"ppo_interrupt_{max(last_completed_iteration, 0)}"
self.save_policy(_interrupt_checkpoint)
```

The checkpoint is written to `{model_dir}/ppo_interrupt_{N}.zip` where `N` is the index of the last completed PPO iteration (0 if interrupted before iteration 1 completes). `training_metrics.csv` in `models/` is not written on interrupt. Training sessions where this happens have `interrupted: true` in `metadata.json`.

#### 5. Periodic and Crash Checkpoints

The policy is saved every `training.checkpoint_every_updates` updates. If the training ends with an error, the latest policy is saved as `ppo_crash_{N}.zip`: under its own name, because the policy itself may be the cause. `python -m airsim.train.train_airsim` and `python -m fw.main_with_airsim` then exit with code 1, as they do when UE5 is not reachable.

If the best policy, a checkpoint, the iteration log or `training_metrics.csv` cannot be written, for instance because the file is open in another program, a warning is logged and the training goes on.

#### 6. Failed Calls to UE5

A call to UE5 that fails or times out ends only the episode, truncated with outcome `state_unavailable` or `collision_unavailable`. So does a step in which the simulation does not advance (`timeout`). The next reset renews the connection; repeated attempts wait 10, 30 and 60 s. After 5 failures in a row (`_MAX_CONNECTION_FAILURES`), also while the world and calibration are loaded, the training ends with an error; an episode of 50 good steps starts the count again.

### 5.7 StrictSuccessStoppingCallback

`StrictSuccessStoppingCallback` (`src/airsim/train/strict_success_callback.py`) is an optional SB3-compatible callback that stops training early once the agent achieves a configurable number of consecutive _strict success_ episodes.

**This callback is not wired into the default `run_training()` path.** It is available as a standalone component for use in custom training scripts or future integration.

#### Strict Success Definition

An episode qualifies as a strict success when **all three** conditions hold across the full episode:

1. All checkpoints were passed (`checkpoint_index >= route_total_checkpoints` or `all_checkpoints_passed == True` in the step info).
2. Maximum absolute CTE never exceeded `strict_cte_limit_m` (default: `10.0 m`).
3. Average per-step reward ≥ `min_average_episode_reward` (default: `0.95`, near the normalized maximum of `1.0`).

#### Parameters

| Parameter                       | Default | Description                                                                                                 |
|---------------------------------|---------|-------------------------------------------------------------------------------------------------------------|
| `required_consecutive_episodes` | `5`     | How many consecutive strict-success episodes trigger early stopping.                                        |
| `min_average_episode_reward`    | `0.95`  | Minimum average per-step reward (normalized). With reward in `[-1, 1]`, `0.95` means near-perfect behavior. |
| `strict_cte_limit_m`            | `10.0`  | Maximum tolerated absolute CTE (metres) throughout the episode.                                             |
| `verbose`                       | `0`     | SB3 verbosity. Set to `1` to print per-episode success/fail details.                                        |

#### Verbose Output (when `verbose=1`)

```
[StrictSuccessStoppingCallback] env=0 strict_success=True cte_max=7.234m avg_reward=0.9612 consecutive=3/5
[StrictSuccessStoppingCallback] Stopping training after 5 consecutive strict-success episodes.
```

#### Training Log Analysis — `analyze_training_log()`

`src/airsim/train/training_log_analysis.py` provides `analyze_training_log(path, route_total_checkpoints)` which reads the episode CSV and returns a `TrainingLogSummary` with:

- `median_max_checkpoint`, `modal_max_checkpoint`, `best_max_checkpoint` — derived from per-episode maximum checkpoint index.
- `high_speed_offtrack_ratio` — fraction of steps where `speed ≥ 0.95 × 5.0 m/s` AND `cross_track_error ≥ 60 m`. High values indicate the agent is overspeeding while off-track.
- `recommended_curriculum_target_checkpoint` = `max(window, median+2, modal+1)`, clamped to route length.
- `recommended_curriculum_window_size` = `clamp(6, 10, median+1)`.

This is printed at startup if an existing episode log is found (see [Section 5.1](#51-standard-training)).

---

## 6. Visualization of Trained Models in AirSim

Framework-model replay keeps framework physics (PySimEnv or FhSimEnv) authoritative and mirrors the resulting motion into UE5, which acts only as a renderer.

Set in `src/fw/config.py`:

```python
CONFIG_PARAMETERS = {
    'env_type': ["AirSimEnv"],
    'action': "visualize",
}
```

Set in `runtime_settings.json`:

```json
"visualization": {
    "model_visualise": true,
    "inference_visualise": false
}
```

Run:

```powershell
cd src
python -m fw.main
```

### 6.1 Model Selection

The model to replay is selected by setting `visualization.model_path` in `runtime_settings.json`. The path is relative to the repository root or absolute.

```json
"visualization": {
    "model_path": "models/PySimEnv_PPO_policy.zip",
    "model_family": "auto",
    "environment_name": "auto"
}
```

`model_family` controls which adapter handles physics:

| Value   | Behavior                                                                               |
|---------|----------------------------------------------------------------------------------------|
| `auto`  | Inferred from the checkpoint filename (e.g. `PySimEnv` in the stem → `pysim` adapter). |
| `pysim` | Forces the `PySimVisualisationAdapter`. Environment: `PySimEnv`.                       |
| `fhsim` | Forces the `FhSimVisualisationAdapter`. Environment: `FhSimEnv`.                       |

`environment_name` controls the framework environment used for replay:

| Value      | Behavior                                                            |
|------------|---------------------------------------------------------------------|
| `auto`     | The selected adapter picks its canonical environment.               |
| `PySimEnv` | Use the PySimEnv environment (only valid with the `pysim` adapter). |
| `FhSimEnv` | Use the FhSimEnv environment (only valid with the `fhsim` adapter). |

### 6.2 Visualization Settings

Control how the replay is rendered in UE5:

| Key                          | Default | Description                                                                  |
|------------------------------|---------|------------------------------------------------------------------------------|
| `render_interpolation_steps` | `8`     | Sub-steps between policy steps. Higher = smoother motion.                    |
| `max_translation_step`       | `0.15`  | Maximum position delta (m) per sub-step (adaptive clamp).                    |
| `max_yaw_step_deg`           | `1.5`   | Maximum yaw delta (degrees) per sub-step (adaptive clamp).                   |
| `use_kinematics_in_ue5`      | `false` | Use `simSetKinematics()` for velocity-aware interpolation.                   |
| `min_render_hz`              | `90.0`  | Minimum pose-update rate to UE5.                                             |
| `mirror_controls_in_ue5`     | `true`  | Stream full propulsion and steering controls to UE5.                         |
| `animate_steering_in_ue5`    | `false` | Animate steering visuals without streaming full physics.                     |
| `animate_throttle_in_ue5`    | `false` | Animate throttle visuals independently.                                      |
| `steering_visual_gain`       | `0.35`  | Steering animation scaling factor.                                           |
| `throttle_visual_gain`       | `0.892` | Throttle animation scaling (calibrated for current ship: 5.0/5.6 ≈ 0.892).   |
| `lock_path_in_ue5`           | `false` | Keep the drawn route path frozen during replay.                              |
| `vehicle_object_name`        | `""`    | Optional named UE5 actor to move instead of the default AirSim vehicle.      |
| `episodes`                   | `1`     | Number of replay episodes before exit.                                       |
| `max_steps`                  | `60000` | Step cap per episode.                                                        |
| `draw_calibration_reference` | `true`  | Draw calibration ridges, route line, start/end markers.                      |
| `min_log_interval_s`         | `0.25`  | Minimum real-time interval (s) between step-log prints.                      |
| `bridge_telemetry_hz`        | `12.0`  | Rate (Hz) at which bridge telemetry is sampled during replay.                |
| `startup_settle_s`           | `0.4`   | Seconds to wait after world-reload before the first policy step.             |
| `verbose`                    | `false` | Enable verbose AirSim log output. Inherits from `FW_AIRSIM_VERBOSE` env var. |

---

## 7. Inference of AirSim-Trained Models

Live inference is for models trained directly in `AirSimEnv`. The inference runner mirrors the training loop: `AirSimEnv` is authoritative, episode resets and reward behave identically to training.

Set in `src/fw/config.py`:

```python
CONFIG_PARAMETERS = {
    'env_type': ["AirSimEnv"],
    'action': "visualize",
}
```

Set in `runtime_settings.json`:

```json
"visualization": {
    "model_visualise": false,
    "inference_visualise": true,
    "inference_model_path": "models/AirSimEnv_PPO_policy.zip"
}
```

Run:

```powershell
cd src
python -m fw.main
```

The inference loop:

1. Load the PPO policy from `inference_model_path`.
2. Construct `AirSimEnv` in inference mode.
3. Call `env.reset()` at the start of each episode.
4. Predict an action from the current 18-field observation.
5. Call `env.step(action)` — action validation, steering dynamics, control mapping, UE5 physics, state readback, reward, and termination all run inside `AirSimEnv`.
6. Stop the episode when `terminated` or `truncated` is true.
7. Call `env.close()` on shutdown.

**Note**: do not pass a framework-trained (PySimEnv, FhSimEnv) model to inference — use [framework-model replay](#6-visualization-of-trained-models-in-airsim) instead.

### Inference Exports

Each inference run creates a timestamped folder:

```text
exports/inference_{model_stem}_{timestamp}/
```

| File                      | Contents                                                                                            |
|---------------------------|-----------------------------------------------------------------------------------------------------|
| `inference_session.csv`   | Per-step: episode, x, y, heading, speed, reward, steering, throttle, checkpoint index, CTE, outcome |
| `airsim_telemetry.csv`    | UE5-side position, velocity, controls, timestamps                                                   |
| `metadata.json`           | Model path, runtime config, `performance_summary` block                                             |
| `trajectory_2d_vs_3d.png` | Side-by-side 2D (framework) vs 3D (UE5) trajectory comparison                                       |

`performance_summary` in `metadata.json` includes total reward, total duration, cumulative 2D and 3D distance, mean and max cross-track error, and per-episode outcome.

### Reference Sessions

Three reference sessions are committed in the repository under `src/exports/` to demonstrate the full output schema for each of the three runtime paths:

| Session                                     | Path                                                        | Steps  | Mean CTE | Notes                                                                |
|---------------------------------------------|-------------------------------------------------------------|--------|----------|----------------------------------------------------------------------|
| AirSim native inference (3D-trained policy) | `inference_AirSimEnv_PPO_policy_20260512T092208Z/`          | 21,608 | 0.98 m   | Device `cuda`, 1 episode, terminated at target                       |
| PySim 2D-replay in UE5                      | `visualisation_pysim_PySimEnv_PPO_policy_20260511T133515Z/` | 41,221 | 0.75 m   | Device `cpu`, `mirror_controls_in_ue5=true`, `simulation_speed=20.0` |
| FhSim 2D-replay in UE5                      | `visualisation_fhsim_FhSimEnv_PPO_policy_20260510T164751Z/` | 776    | —        | FhSim adapter validation, identical bridge/adapter layer as PySim    |

Each session folder contains the standard four files (`metadata.json`, the relevant `*_session.csv`, `airsim_telemetry.csv`, and `trajectory_2d_vs_3d.png`). These act as canonical examples for the output format and for sanity-checking new runs against known-good baselines.

---

## 8. Adding Support for New Model Families

The visualization replay is model-family agnostic. Family-specific logic (environment construction, pose/velocity extraction, control animation) lives in adapter classes inside:

```text
src/airsim/inference/visualisation_models/model_adapters.py
```

### How the Registry Works

The adapter registry maps family names to adapter instances:

```python
_VISUALISATION_ADAPTERS: dict[str, ModelVisualisationAdapter] = {
    "pysim": PySimVisualisationAdapter(),
    "fhsim": FhSimVisualisationAdapter(),
}
_AUTO_DETECTION_ORDER = ("fhsim", "pysim")
```

Auto-detection tries adapters in `_AUTO_DETECTION_ORDER` and picks the first whose `filename_keywords` appear in the model filename stem.

### Steps to Add a New Family

**1. Create a subclass of `ModelVisualisationAdapter`:**

```python
class MySimVisualisationAdapter(ModelVisualisationAdapter):
    family = "mysim"
    model_origin = "mysim"
    supported_environment_names = ("MySimEnv",)
    filename_keywords = ("mysimenv", "my_sim")

    def environment_builders(self) -> dict[str, Callable[[int], object]]:
        return {
            "MySimEnv": lambda max_steps: MySimEnv(
                max_steps=max_steps,
                start_pos=_DEFAULT_SHIP_POS,
                target_pos=_DEFAULT_TARGET_POS,
            ),
        }
```

The base class provides default implementations of `extract_pose`, `extract_velocity`, `extract_actuator_state`, `extract_ship_specifications`, `load_policy`, `animate_state`, and `cleanup_environment`. Override any method where your environment exposes state differently.

**2. Register the adapter:**

```python
_VISUALISATION_ADAPTERS["mysim"] = MySimVisualisationAdapter()
```

Add `"mysim"` to `_AUTO_DETECTION_ORDER` at the appropriate priority:

```python
_AUTO_DETECTION_ORDER = ("fhsim", "mysim", "pysim")
```

**3. Register the environment in the framework** (if not already done) so that `env_factory.py` can build it.

**4. Use the new family** in `runtime_settings.json`:

```json
"visualization": {
    "model_family": "mysim",
    "model_path": "models/MySimEnv_PPO_policy.zip",
    "environment_name": "MySimEnv"
}
```

The `ModelVisualisationAdapter` interface methods that may need overriding:

| Method                             | Override when                                                   |
|------------------------------------|-----------------------------------------------------------------|
| `environment_builders()`           | Always — defines which environments this family builds.         |
| `extract_pose(env)`                | Environment stores pose in a non-standard attribute.            |
| `extract_velocity(env)`            | Environment stores velocity (`u`, `v`, `r`) differently.        |
| `extract_actuator_state(env)`      | Environment does not expose `performed_action`.                 |
| `extract_ship_specifications(env)` | Environment does not expose `ships` or `ship`.                  |
| `cleanup_environment(env)`         | Environment owns backend resources that need explicit disposal. |

---

## 9. Architecture

### 9.1 Module Layout

```text
src/
├── fw/
│   ├── config.py                    ← framework config (env_type, action, profile, AIRSIM_HYPERPARAMETER_OVERRIDES)
│   ├── main.py                      ← primary entry point; routes AirSim via runpy
│   ├── main_with_airsim.py          ← AirSim-specialized entry point
│   └── common/
│       └── airsim/
│           ├── classes/
│           │   └── path_resolution.py
│           └── tools/
│               ├── airsim_export.py
│               ├── airsim_training_session.py   ← TrainingLogSummary
│               ├── analyze_telemetry.py
│               ├── angles.py
│               ├── calibrate_coords.py
│               ├── path_utils.py
│               ├── reset_stability_probe.py
│               ├── telemetry_export.py
│               ├── telemetry_exporter.py        ← AirSimSessionExporter
│               └── trajectory_analysis.py
│
└── airsim/
    ├── config/
    │   ├── airsim_config.py         ← config bridge + runtime merge
    │   ├── calibration.json         ← coordinate anchor/scale/rotation
    │   └── runtime_settings.json    ← runtime behavior (KEY FILE)
    │
    ├── communication/
    │   ├── airsim_bridge.py         ← RPC connection + vehicle control
    │   ├── control_mapping.py       ← action normalization/validation
    │   └── coord_transform.py       ← framework ↔ AirSim coordinates
    │
    ├── environments/
    │   └── airsim_env.py            ← Gymnasium-compatible AirSim environment
    │
    ├── train/
    │   ├── train_airsim.py          ← training orchestration + profile threading
    │   ├── transfer_learning.py     ← 2D→3D policy transfer (T-054–T-057)
    │   ├── strict_success_callback.py
    │   └── training_log_analysis.py
    │
    └── inference/
        ├── run_inference.py         ← live AirSimEnv inference runner
        ├── run_visualise_models.py  ← framework-model replay runner
        ├── plot_airsim_path.py      ← standalone telemetry plotter
        ├── verify_headless_plot.py  ← CI/headless verification of plot output
        └── visualisation_models/
            ├── __init__.py
            └── model_adapters.py    ← adapter registry (pysim, fhsim)
```

### 9.2 Runtime Routing

```mermaid
flowchart LR
    A["fw.main"] --> B["fw.main_with_airsim\n(via runpy + FW_MAIN_ACTION_OVERRIDE)"]
    B --> C{"runtime_settings.json"}

    C -->|train — standard| D["train_airsim.run_training\n(loads VesselProfile)\n→ Trainer(profile) → SinglePPOAgent → AirSimEnv"]
    C -->|train — transfer enabled| TL["build_transfer_policy\n→ SinglePPOAgent(profile) → AirSimEnv"]
    D --> F["AirSimBridge"]
    TL --> F
    F --> G["UE5 + CosysAirSim"]

    C -->|inference_visualise| H["run_inference → AirSimEnv"]
    H --> F

    C -->|model_visualise| J["run_visualise_models"]
    J --> K["model_adapters.py → PySimEnv or FhSimEnv"]
    K --> F

    D --> M["logs/ (episode CSV)"]
    TL --> M
    H --> N["AirSimSessionExporter"]
    J --> N
    N --> O["exports/<session>/"]
```

**Key routing details:**

- `fw.main` detects `AirSimEnv` in `env_type` and delegates to `fw.main_with_airsim` via `runpy.run_module("fw.main_with_airsim")`.
- The framework action is forwarded via `FW_MAIN_ACTION_OVERRIDE` and cleaned up from the environment after the delegated process reads it.
- Whether UE5 is available is detected by checking `env.gym_env.type_name == "AirSimEnv"` after `env_factory.get()` resolves (which falls back to PySimEnv when AirSim is unreachable). A fallback to PySimEnv means the AirSim step is skipped.
- When the AirSim delegated process exits non-zero, `fw.main` prints a warning and continues with remaining environments in the ordered list.

### 9.3 AirSimEnv

`AirSimEnv` is a Gymnasium-compatible environment backed by UE5 physics.

File: `src/airsim/environments/airsim_env.py`

**Step loop:**

1. Policy action enters `step(action)`.
2. Action is validated and clipped to `[-1, 1]`.
3. Steering dynamics filter is applied (low-pass + rate limiter).
4. `CarControls` are sent to UE5 via `AirSimBridge`.
5. UE5 advances physics (pause-stepping or sim-time-stepping).
6. AirSim state is read back.
7. Observation, reward, checkpoint progress, and termination are computed.
8. On episode end: curriculum success is evaluated and curriculum state is updated.

**Observation space — `ppo_route_relative_car` (18-dimensional, vehicle-fixed frame):**

| Index | Field                        | Description                                                                                |
|-------|------------------------------|--------------------------------------------------------------------------------------------|
| 0     | `current_checkpoint_forward` | Forward distance to current checkpoint (log-scaled to `[-1, 1]`)                           |
| 1     | `current_checkpoint_lateral` | Lateral offset to current checkpoint (log-scaled to `[-1, 1]`)                             |
| 2     | `next_checkpoint_forward`    | Forward distance to next checkpoint (log-scaled to `[-1, 1]`)                              |
| 3     | `next_checkpoint_lateral`    | Lateral offset to next checkpoint (log-scaled to `[-1, 1]`)                                |
| 4     | `target_forward`             | Forward distance to final route target (log-scaled to `[-1, 1]`)                           |
| 5     | `target_lateral`             | Lateral offset to final target (log-scaled to `[-1, 1]`)                                   |
| 6     | `heading_error_cos`          | Cosine of heading alignment error                                                          |
| 7     | `heading_error_sin`          | Sine of heading alignment error                                                            |
| 8     | `cross_track_error`          | Signed lateral deviation from route / 150 m (`_CROSS_TRACK_LIMIT_M`), clipped to `[-1, 1]` |
| 9     | `cross_track_error_delta`    | Rate of change of cross-track error, scaled by `_CROSS_TRACK_DELTA_SCALE_M = 20.0`         |
| 10    | `forward_speed`              | Speed / (2 × `target_speed_ms`), clipped to `[0, 1]`                                       |
| 11    | `yaw_rate`                   | Angular velocity normalized by `_YAW_RATE_SCALE_RADPS = 2°/s`                              |
| 12    | `executed_action_steering`   | Last applied steering command                                                              |
| 13    | `executed_action_throttle`   | Last applied throttle command                                                              |
| 14    | `route_progress_ratio`       | Fraction of total route completed                                                          |
| 15    | `checkpoint_progress_ratio`  | Progress within current checkpoint window                                                  |
| 16    | `previous_action_steering`   | Prior steering action (one-step history)                                                   |
| 17    | `los_heading_error`          | Line-of-sight heading error to next waypoint                                               |

Distance fields (indices 0–5) use logarithmic compression via `_log_scale_signed(value, scale)`: values near zero receive finer resolution; the input magnitude equal to `scale` maps to exactly ±1; and the input equal to `0.3 × scale` maps to approximately ±0.5, giving the policy more precision when close to a checkpoint.

Checkpoints are spaced every `80 m` along the route (`_ROUTE_POINT_SPACING_M`). Each checkpoint has an acceptance radius of `60 m` (`_CHECKPOINT_RADIUS_M`). The final target has a radius of `80 m` (`_TARGET_RADIUS_M`).

**Checkpoint pass gate conditions:**

A checkpoint is only credited when the vessel reaches the route distance threshold **and** both of the following hold:

| Condition           | Threshold                                        |
|---------------------|--------------------------------------------------|
| `cross_track_error` | ≤ `120 m` (`_CHECKPOINT_PASS_MAX_CROSS_TRACK_M`) |
| `heading_error`     | ≤ `75°` (`_CHECKPOINT_PASS_MAX_HEADING_RAD`)     |

This prevents the agent from earning checkpoint rewards by drifting through a checkpoint zone far off-course or backwards.

**Reward structure:**

`AirSimEnv` uses a **dense per-step reward** with terminal event bonuses/penalties stacked on top. All values are computed at every step and accumulated into `raw_reward`, which is then normalized by `_normalize_reward()`.

**Per-step dense reward formula (`calculate_reward()`):**

| Component           | Formula                                                                               | Typical range    |
|---------------------|---------------------------------------------------------------------------------------|------------------|
| Progress reward     | `+0.70 × p`, with `p = clip(new metres / (target_speed × step duration), −0.25, 1.0)` | `[−0.175, 0.70]` |
| Baseline            | `+0.30 × max(p, 0)`                                                                   | `[0, 0.30]`      |
| Track reward        | `+0.75 × max(p, 0) × exp(−CTE / 45.0)`                                                | `[0, 0.75]`      |
| Heading×speed bonus | `+0.70 × max(p, 0) × cos(heading_error) × speed_match`                                | `[0, 0.70]`      |
| Precision bonus     | `+0.35 × max(p, 0) × cos(heading_error)` when `CTE < 8 m`, else `0`                   | `[0, 0.35]`      |
| Checkpoint bonus    | `+0.90 × clip(checkpoint_reward, 0, 1)`                                               | `[0, 0.90]`      |
| CTE penalty         | `−0.25 × (CTE / 90 m)`                                                                | `[−0.375, 0]`    |
| CTE growth penalty  | `−0.20 × max(0, CTE_ratio − prev_CTE_ratio)`                                          | `[−0.30, 0]`     |
| Heading penalty     | `−0.20 × (heading_error / π)`                                                         | `[−0.20, 0]`     |
| Steering magnitude  | `−0.04 × steering`                                                                    | `[−0.04, 0]`     |
| Steering rate       | `−0.06 × Δsteering`                                                                   | `[−0.12, 0]`     |
| Yaw rate penalty    | `−0.05 × clip(yaw_rate / 2°/s, 0, 1)`                                                 | `[−0.05, 0]`     |

`speed_match` is 1 at the target speed and 0 at rest and from twice the target speed. Only metres not sailed before in the episode count as new, so waiting or circling earns nothing.

**Terminal event bonuses/penalties (added on top of dense reward):**

| Event                                                            | Added value                                                                             | Clamping      |
|------------------------------------------------------------------|-----------------------------------------------------------------------------------------|---------------|
| Route success (target reached, no collision/offtrack/disconnect) | `+5.0`                                                                                  | —             |
| Collision                                                        | `+(-5.0)`, then `raw_reward = min(raw_reward, -5.0)`                                    | floor at -5.0 |
| Offtrack                                                         | already added `_OFFTRACK_PENALTY = -4.0` in dense; `raw_reward = min(raw_reward, -4.0)` | floor at -4.0 |
| Disconnected from bridge                                         | `+(-5.0)`                                                                               | —             |
| Collision read failed                                            | `raw_reward = min(raw_reward, -0.5)`                                                    | —             |
| Pause timeout truncation                                         | `+(-2.5)`                                                                               | —             |

**Normalization:** when `normalize_reward = true`, `raw_reward` is divided by `reward_normalization_scale` (default `5.0`) and clipped to `[-1, 1]`. The success bonus is scaled separately and added after the clipping, so the last step can score up to 2.

**Off-track termination:**

An episode ends when the ship is more than 90 m from the route (`_OFFTRACK_CTE_LIMIT_M`), except in its first 4 steps (`_EARLY_FAILURE_GRACE_STEPS`). Beyond the end of the route the distance to its end counts, so passing the target too far to the side also ends as `offtrack`.

**Curriculum success criterion (internal logic):**

```python
curriculum_success = (
    self.checkpoint_index > self._curriculum_frontier_index
    and not collision
    and not offtrack
)
```

Both collision and offtrack unconditionally reset the streak to zero, even if the frontier checkpoint was passed before the terminal event.

### 9.4 Communication Layer

**`airsim_bridge.py`** — wraps the CosysAirSim RPC client:

- Auto-detects UE5 presence via TCP port probe.
- Retry with exponential backoff and periodic health checks.
- Key methods: `set_controls()`, `set_pose()`, `set_kinematics()`, `set_object_pose()`, `get_car_state()`, `get_vehicle_pose()`, `get_collision_info()`, `load_world_save()`, `plot_line_strip()`, `plot_points()`, `set_camera_pose()`.

**`control_mapping.py`** — action normalization and validation:

- `validate_policy_action()`: clips `[-1, 1]` (with tolerance), rejects NaN/Inf.
- `map_direct_policy_action()`: maps `[-1, 1]` to `CarControls` (steering, throttle, brake).

**`coord_transform.py`** — bidirectional coordinate conversion:

- `framework_to_airsim()` and inverse.
- `framework_heading_to_airsim_yaw()` and inverse.
- `framework_velocity_to_airsim()`.
- Calibration stored in `calibration.json` (anchor pair, scale, rotation, optional axis mirrors).

### 9.5 Coordinate System

| Frame        | X axis | Y axis | Heading/Yaw convention |
|--------------|--------|--------|------------------------|
| Framework    | East   | North  | CCW+ from East         |
| AirSim (NED) | North  | East   | CW+ from North         |

`CoordTransform` handles all bidirectional conversions. The calibration anchor pair (two real-world / UE5 point pairs), scale, rotation, and optional axis mirrors are stored in `calibration.json` and generated interactively by `calibrate_coords`.

### 9.6 Steering Dynamics

Before controls are sent to UE5, a two-stage filter models vessel steering inertia:

1. **Low-pass filter**: blends the new steering command with the previous value using `steering_smoothing_alpha` (default `0.65`). Higher alpha = tracks policy faster; lower = smoother.
2. **Rate limiter**: clamps the maximum steering change per simulated second to `max_steering_rate_per_second` (default `3.2` in normalized `[-1, 1]` space).

Both stages are configurable in `runtime_settings.json` under `training`. Disable the whole system with `steering_dynamics_enabled = false`.

### 9.7 Exports

There are three distinct export systems, each serving a different runtime path.

**Training — `logs/airsim_training_episode_log.csv`**

Written every 5th step and at the last step of each episode during training via `AirSimEnv` internal logging. Path is set by `training.episode_log_path`. Columns include checkpoint progress, speed, CTE, reward, and episode outcome. This is the file read by `analyze_training_log()` at startup.

**Training — `logs/airsim_training_sessions/<session>/`**

Created per training run by `AirSimTrainingSession`. Full schema documented in [Section 5.5](#55-training-session-exports). Summary:

| File                                       | Contents                                                                            |
|--------------------------------------------|-------------------------------------------------------------------------------------|
| `run_log.csv`                              | Per-episode structured events (position, speed, reward, outcome, start point)       |
| `training_metrics.csv`                     | Per-PPO-iteration: reward, loss, advantage                                          |
| `training_metrics.png`                     | Normalized reward/loss/advantage curves + max checkpoint per episode                |
| `route_plot.png`                           | Overhead route overview: route, obstacles, respawn scatter, checkpoint hits, target |
| `metadata.json`                            | Config, interrupted flag, best reward, stop rule, route geometry summary            |
| `<env>_<agent>_iterations_<timestamp>.csv` | Per-iteration log from `TrainingIterationLogger`                                    |

**Inference and visualization — `exports/<session>/`**

Both inference and visualization runners create a timestamped session folder via `AirSimSessionExporter`:

- Inference: `exports/inference_{model_stem}_{timestamp}/`
- Visualization: `exports/visualisation_{family}_{model_stem}_{timestamp}/`

| File                        | Runner        | Contents                                          |
|-----------------------------|---------------|---------------------------------------------------|
| `inference_session.csv`     | Inference     | Per-step reward, obs, outcome                     |
| `visualisation_session.csv` | Visualization | Per-step framework state, controls                |
| `airsim_telemetry.csv`      | Both          | UE5-side position, velocity, controls, timestamps |
| `metadata.json`             | Both          | Model info, runtime config, `performance_summary` |
| `trajectory_2d_vs_3d.png`   | Both          | Side-by-side 2D vs 3D trajectory comparison       |

`metadata.json` always includes a `performance_summary` block with total reward, duration, cumulative 2D/3D distance, mean/max cross-track error, and per-episode outcomes.

---

## 10. Testing

Tests are located in `tests/airsim/` and related framework tests in `tests/fw/`. All over 1200 automated tests are designed to run without a live UE5 connection using mocks and deterministic stubs. Six additional manual system tests require an active UE5 session, plus three reference visualization/inference sessions and three trained-model exercise runs (normal PPO, transfer learning, curriculum learning). The most recent regression test (`test_actor_log_std_is_not_transferred`, sprint 11-12 final) anchors the exploration-preserving design of the transfer learning pipeline.

### Running Tests

All AirSim tests:

```powershell
python -m pytest tests/airsim -v
```

Framework routing and factory tests:

```powershell
python -m pytest tests/fw -v
```

Full test suite:

```powershell
python -m pytest -v
```

### Test Organization

```text
tests/
├── airsim/
│   ├── communication/
│   │   ├── test_bridge.py                        ← connection + TCP detection, retry logic
│   │   ├── test_control_mapping.py               ← action validation + normalization
│   │   └── test_airsim_bridge.py                 ← connection state, rendering, silence
│   │
│   ├── config/
│   │   └── test_runtime_settings_validation.py   ← default keys, merge contract, error messages (R8, R10)
│   │
│   ├── enviroments/                              ← note: folder name typo in repo
│   │   └── test_airsim_env.py                    ← observation/reward contracts, reset, termination
│   │
│   ├── train/
│   │   ├── test_train_airsim.py                  ← training orchestration + stop condition
│   │   ├── test_transfer_learning.py             ← topology comparison + weight loading (T-054–T-056)
│   │   ├── test_stability.py                     ← long-run observation/reward bounds (BI-3.3.2)
│   │   └── test_model_load_errors.py             ← error type contract + message quality (R4, R10)
│   │
│   └── inference/
│       ├── test_model_visualisation_dispatch.py  ← runner selection + UE5 unreachable exit
│       ├── test_visualisation_model_adapters.py  ← adapter registry, auto-detection, family resolution
│       ├── test_run_inference_airsim_env.py       ← inference loop
│       └── test_fossen_visualisation_timing.py   ← snap/interpolate timing logic
│
└── fw/
    ├── test_main_fallback.py                     ← AirSim fallback + ordered env continuation
    ├── test_env_factory_config.py                ← environment factory, AirSim vs shared PPO hyperparams
    ├── test_telemetry_exporter.py                ← AirSimSessionExporter CSV/metadata/plot output
    ├── test_docstring_enforcement.py             ← AST-based docstring coverage gate (all src + tests)
    ├── policies/
    │   └── test_single_ppo_agent.py              ← PPO agent interrupt checkpoint + untrainable batch safeguard
    └── common/
        ├── tools/
        │   ├── test_trajectory_analysis.py       ← route summary, performance metrics
        │   ├── test_airsim_export.py             ← session row builders + exporter close
        │   └── test_training_iteration_logger.py ← iteration log formatting
        └── airsim/tools/
            └── test_airsim_training_session.py   ← TrainingLogSummary CSV parsing
```

### What Each Test Group Covers

| Group                                                 | Coverage                                                                                                                                                                                                                                                                                                                                                                                                                              |
|-------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `communication/test_control_mapping`                  | Action clipping, NaN/Inf rejection, `CarControls` construction, throttle gain (R3)                                                                                                                                                                                                                                                                                                                                                    |
| `communication/test_airsim_bridge`                    | RPC connection mock, rendering toggle, library output suppression (R5)                                                                                                                                                                                                                                                                                                                                                                |
| `communication/test_bridge`                           | TCP port detection, retry logic, health-check, stale-state guard (R1, R5)                                                                                                                                                                                                                                                                                                                                                             |
| `config/test_runtime_settings_validation`             | Default key contract, merge semantics, `AirSimConfig` error message quality (R8, R10)                                                                                                                                                                                                                                                                                                                                                 |
| `enviroments/test_airsim_env`                         | 18-field observation shape, reward event values, termination conditions, 40-step stability (R13)                                                                                                                                                                                                                                                                                                                                      |
| `train/test_train_airsim`                             | Full training path with mocked bridge, stop condition, episode logging (R12)                                                                                                                                                                                                                                                                                                                                                          |
| `train/test_transfer_learning`                        | Source/target topology compatibility, weight tensor mapping, conditional mapping-layer re-init (18→18 preserved, 13→18 re-initialized), freeze behavior, Trainer bypass path (R4, R14, T-054–T-057)                                                                                                                                                                                                                                   |
| `train/test_stability`                                | Observation and reward values stay in expected bounds over many steps (BI-3.3.2, R13)                                                                                                                                                                                                                                                                                                                                                 |
| `train/test_model_load_errors`                        | `TransferIncompatibilityError` type contract, dimension values in error messages (R4, R10)                                                                                                                                                                                                                                                                                                                                            |
| `inference/test_model_visualisation_dispatch`         | `model_visualise` / `inference_visualise` flag routing, UE5 unreachable clean exit (R9)                                                                                                                                                                                                                                                                                                                                               |
| `inference/test_visualisation_model_adapters`         | Adapter auto-detection from filename, family/env resolution (R2, R6)                                                                                                                                                                                                                                                                                                                                                                  |
| `inference/test_run_inference_airsim_env`             | Inference loop with mocked AirSimEnv (R11)                                                                                                                                                                                                                                                                                                                                                                                            |
| `inference/test_fossen_visualisation_timing`          | Snap vs interpolate timing decision (R11)                                                                                                                                                                                                                                                                                                                                                                                             |
| `fw/test_main_fallback`                               | Graceful skip when AirSim step fails (non-zero exit); ordered env continuation including repeated env types; action forwarding via `FW_MAIN_ACTION_OVERRIDE`; visualize/train ordering (R9)                                                                                                                                                                                                                                           |
| `fw/test_env_factory_config`                          | Environment registration, factory correctness, `gym_env` wrapper attribute, AirSim-vs-shared PPO hyperparameter selection (R4)                                                                                                                                                                                                                                                                                                        |
| `fw/test_telemetry_exporter`                          | `AirSimSessionExporter` CSV output, metadata, trajectory plot generation (R10)                                                                                                                                                                                                                                                                                                                                                        |
| `fw/test_docstring_enforcement`                       | AST-based docstring coverage gate across all `src/` and `tests/` Python files (R10, quality)                                                                                                                                                                                                                                                                                                                                          |
| `fw/policies/test_single_ppo_agent`                   | `filter_trainable_episodes` skips one-step rollouts; `learn()` saves interrupt checkpoint (`ppo_interrupt_{N}`) on `KeyboardInterrupt`; raises `RuntimeError` after repeated untrainable AirSim batches; agent can be instantiated without a profile (profile-optional construction path); `load_policy()` rebinds the Adam optimizer to the new policy parameter set so gradient updates actually reach the loaded weights (R4, R14) |
| `fw/common/tools/test_trajectory_analysis`            | Route summary, performance metrics from session CSV (R10)                                                                                                                                                                                                                                                                                                                                                                             |
| `fw/common/tools/test_airsim_export`                  | Session row builders, exporter open/close, CSV structure (R10)                                                                                                                                                                                                                                                                                                                                                                        |
| `fw/common/tools/test_training_iteration_logger`      | Iteration log formatting (R10)                                                                                                                                                                                                                                                                                                                                                                                                        |
| `fw/common/airsim/tools/test_airsim_training_session` | `TrainingLogSummary` CSV parsing and frontier recommendation (R10)                                                                                                                                                                                                                                                                                                                                                                    |

### Verification Strategy — Coordinate Calibration

The `CoordTransform` class (`src/airsim/communication/coord_transform.py`) is **deliberately verified through an interactive system test, not a pytest unit test.** This is a design choice, not an oversight.

The reason is structural: `CoordTransform` converts between framework coordinates (east/north, calibrated against the real-world map) and UE5 world coordinates (north/east, with axis mirrors that depend on which UE5 level is loaded). The transform is parameterized by an anchor pair, a scale, a rotation, and optional axis mirrors — all of which can only be measured **from inside a live UE5 + Cosys AirSim session** where the operator physically drives the simulated vehicle to two known real-world reference points.

The script that performs this calibration is `src/fw/common/airsim/tools/calibrate_coords.py`. Its docstring states:

> Run this script while UE5 (M4SAirsim.exe "NON TRAINING .EXE!!!") + CosysAirSim is running. It will:
>
> 1. Ask you to drive the vehicle to 2 known reference points
> 2. Compute the transform (scale, rotation, mirror, offset)
> 3. Save calibration as `calibration.json`
> 4. Visually verify by drawing the Framework polygon in UE5

Because the validation requires real UE5-world coordinate samples obtained interactively, an automated unit test would not validate anything meaningful — it would only verify the arithmetic of `CoordTransform` against synthetic numbers, which the code already does implicitly through its visualization adapters (`tests/airsim/inference/test_visualisation_model_adapters.py`, `_FakeCoordTransform`).

The manual coordinate-calibration system test confirmed a stable residual offset of approximately 0.3 m, well inside the 1.0 m tolerance set in the test plan. This residual originates from rounding inside the calibration profile and is consistent across all checked positions.
