# Navigation environments

How the ship navigation environments fit together, and where to change or add something.
Not covered: `MultiSimEnv`, AirSim and LunarLander.

## Building blocks

An environment is one core class plus a world, an observation layout and, for COLAV, mixins.

| Block | File | Holds |
|---|---|---|
| Core | `nav_env.py` (`ShipNavEnv`) | `reset()` and `step()`, LOS guidance, banks and ray casting, rendering loop, deep copy |
| Path following | `py_sim_env.py`, `py_sim_towing_tank.py` | Simulator, map loading, reward and termination of one world |
| World | `core/world.py` (`WorldConfig`) | Distances, speeds, default files, and the world's reward target speed and default reward weights |
| Observation | `core/observations.py` | `CheckpointObs`, `LegacyColavObs`, `CircleObs`. Stateless: they read the env they get |
| Geometry | `core/geometry.py` | Pure functions, no env needed |
| COLAV | `colav/colav_mixin.py` | Target ships, collisions, scenario classification, CRI; random start segment (Western Scheldt only) |
| Polar scan | `colav/polar_mixin.py` | Polar scan and TCPA observation, COLREG reward shaping |
| Legacy COLAV | `colav/legacy_profile.py` | Everything old COLAV policies need that differs from `PySimEnv` |

## Classes

Python looks a method up from left to right, so a class further left overrides the ones after it.

| Class | Lookup order |
|---|---|
| `PySimEnv` | `ShipNavEnv` |
| `PySimTowingTankEnv` | `ShipNavEnv` |
| `PySimColavPolarEnv` | `PolarRangefinderMixin`, `PySimColavBaseEnv`, `ColavMixin`, `PySimEnv`, `ShipNavEnv` |
| `PySimColavLegacyPolarEnv` | `LegacyColavProfile`, then as `PySimColavPolarEnv` |
| `PySimColavPlannerEnv` | `LegacyColavProfile`, `PySimColavBaseEnv`, `ColavMixin`, `PySimEnv`, `ShipNavEnv` |
| `PySimTowingTankMultiAgentEnv` | `PolarRangefinderMixin`, `PySimTowingTankColavBaseEnv`, `ColavMixin`, `PySimTowingTankEnv`, `ShipNavEnv` |

Class attributes select the settings: `WORLD`, `OBSERVATION`, `COLAV_CONFIG`, `POLAR_CONFIG`.

## Order of construction

The path-following constructor already builds the observation space and places the ship, and both
use mixin attributes. A COLAV class therefore sets the mixin state first:

1. `_init_polar_state()`
2. `_init_colav_state()`
3. the path-following `__init__()`
4. `_init_colav_after_base()`
5. `_init_polar_after_base()`

## Order of an episode

`reset()`:

1. `env_specific_reset()`: per-episode state; COLAV builds its target ships.
2. `_initialize_simulation()`: position, then heading, then simulator. `PySimEnv` calls
   `_choose_start_position()` here, before the heading is computed.
3. `_after_simulation_reset()`: take over the actual state of FH or the towing tank.

`step()`:

1. `_hand_back_if_outside_control_limits()` (towing tank only)
2. Simulator step
3. Reward and termination, then truncation at `max_steps`
4. `_control_handover_after_step()` (towing tank only)

- `ColavMixin` has its own `step()`, which also moves the target ships and checks collisions. A
  change to `ShipNavEnv.step()` may be needed there too.
- `max_steps` counts per checkpoint, not per episode.
- The towing tank does not call `_choose_start_position()`: its COLAV episodes always start at the route
  start, whatever `random_segment_start` says, and `_episode_step` keeps counting over episodes.

## LOS guidance

All environments use the same law (`core/geometry.py`), with the ship's `length` as Lpp. The towing tank had
its own version until December 2026. Tank policies trained before that still load without a warning, since the
observation size is the same, but they get a different LOS error: retrain or re-validate them in simulation.

## COLAV profiles

The config key `colav_profile` applies to `PySimColavEnv` and `MultiPolicyColavEnv`. A policy only
fits the profile it was trained with.

| | `"default"` | `"legacy"` |
|---|---|---|
| Path features | 13 (`CheckpointObs`) | 12 (`LegacyColavObs`) |
| Distance range | 2 km, clamped | 10 km, beyond it raises |
| Start speed | `initial_speed` | 0 m/s |
| Reward weights | configurable | fixed (equal to the defaults) |
| Bank and UKC switches | from the config | always on |
| UGent bank forces | yes | no |

Both profiles save policies under the same file name.

## Policies for the physical tank

`FhRosSyncEnv` and `FhRosSyncColavEnv` only visualize and never train. Each loads a policy with its own name, so
copy the trained file in `src/models` first:

| Trained as | Copy to |
|---|---|
| `PySimTowingTankEnv_PPO_policy.zip` | `FhRosSyncEnv_PPO_policy.zip` |
| `PySimTowingTankMultiAgentEnv_MPSA_policy.zip` | `FhRosSyncColavEnv_MPSA_policy.zip` |

`FhRosSyncColavEnv` also needs `PySimTowingTankEnv_PPO_policy.zip` itself (the frozen path-following policy).

## Adding something

- **Another world:** add a `WorldConfig`. If only numbers and files differ, subclass an existing
  path-following env and set `WORLD`; otherwise subclass `ShipNavEnv`.
- **Another observation:** add an `ObservationStrategy` and set `OBSERVATION`. Never change an
  existing layout (order, scaling, sign): trained policies depend on it, even at the same size.
- **COLAV in another world:** combine `ColavMixin` with its path-following env and set
  `COLAV_CONFIG`; add `PolarRangefinderMixin` and `POLAR_CONFIG` for the polar scan.
- **Using it from `config.py`:** add a wrapper, a config builder, a name and an alias in
  `configuration/env_factory.py`.
- **Guarding it:** add a case to `tests/fw/reference_runs/reference_cases.py` and record only that case:
  `PYTHONPATH=src python -m tests.fw.reference_runs.record_reference_runs <case>`

## Reference runs

`tests/fw/reference_runs` replays stored runs and compares every step. Re-record only for an intended
behaviour change, and commit the new data with it. The legacy COLAV cases must never change.
