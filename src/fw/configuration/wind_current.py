"""
Wind and current settings of an RL run: the 'wind_current' dict of config.py
(a pipeline block's 'wind_current' is merged over it key by key).

Three independent settings:

    observe_wind, observe_current   "off":    no observation slots
                                    "zeros":  2 slots each, always 0
                                    "actual": 2 slots each, the simulated values
                                              (exactly 0 when nothing is simulated)
    wind, current                   source of the simulated wind / current:
                                    "none", "random", "lookup" or "exercise"
    fh_scenario                     FH exercise (fw.simulators.fh_exercise):
                                    "windcurrent", "windnocurrent", "nowindnocurrent"

Observation layout: base features, then wind (2) if observed, then current (2).

resolve_wind_current() checks the settings against the environment and dynamics
model before anything is built. It never changes a setting: dubious settings
are logged as warnings, conflicting ones raise a ValueError.

    Dynamics model          wind sources              current sources
    FH (FhSimEnv)           none, exercise, random    none, exercise
    FH (FhSimSyncEnv)       none, exercise            none, exercise
    UAntwerp full_env       none, random, lookup (wind and current equal)
    any other model         none                      none

  * FH: fh_scenario decides what FH simulates. A source that disagrees with it
    is warned about; wind "random" without wind in the scenario is an error
    (no wind field to randomize).
  * observe "actual" with a model that cannot simulate that quantity is an error
    (use "zeros" to keep the observation layout, e.g. for a later transfer).
  * Simulated but observed "off" or "zeros": warning.
  * MultiSimEnv and the COLAV environments do not support wind and current yet,
    and the towing-tank environments do not use them: both observations "off"
    and both sources "none".
"""

import logging

from dataclasses import dataclass, fields
from fw.dynamics.dynamics_model import Model
from typing import Any, Dict, Mapping, Optional, Tuple, Union
from fw.simulators.fh_exercise import FH_SCENARIOS, scenario_wind_current

logger = logging.getLogger(__name__)

OFF, ZEROS, ACTUAL = "off", "zeros", "actual"
OBSERVE_MODES = (OFF, ZEROS, ACTUAL)

NONE, RANDOM, LOOKUP, EXERCISE = "none", "random", "lookup", "exercise"
SOURCES = (NONE, RANDOM, LOOKUP, EXERCISE)

CONFIG_KEY = "wind_current"
LEGACY_KEYS = ("wind", "current", "scenario")

EXAMPLE = ("'wind_current': {'observe_wind': 'actual', 'observe_current': 'actual', "
           "'wind': 'random', 'current': 'random', 'fh_scenario': 'windcurrent'}")

# Environments (env_factory names) by wind/current support.
SUPPORTED_ENVS = frozenset({"PySimEnv", "FhSimEnv", "FhSimSyncEnv"})
# Towing tank: wind and current are never used there (not a missing feature).
TOWING_TANK_ENVS = frozenset({"PySimTowingTankEnv", "PySimTowingTankMultiAgentEnv", "FhRosSyncEnv",
                              "FhRosSyncColavEnv"})
UNSUPPORTED_ENVS = frozenset({"MultiSimEnv", "PySimColavEnv", "MultiPolicyColavEnv"}) | TOWING_TANK_ENVS
SIM_SYNC_ENV = "FhSimSyncEnv"

FH_WIND_SOURCES = (NONE, EXERCISE, RANDOM)
FH_SYNC_WIND_SOURCES = (NONE, EXERCISE)
FH_CURRENT_SOURCES = (NONE, EXERCISE)
UA_FULL_SOURCES = (NONE, RANDOM, LOOKUP)
NO_SOURCES = (NONE,)


@dataclass(frozen=True)
class WindCurrentSpec:
    """
    Validated wind/current settings (see module docstring). The default has
    no wind/current observation and nothing simulated.
    """

    observe_wind: str = OFF
    observe_current: str = OFF
    wind: str = NONE
    current: str = NONE
    fh_scenario: str = "nowindnocurrent"

    def __post_init__(self):
        """
        Raises:
            ValueError: For a value outside its allowed set.
        """

        for name in ("observe_wind", "observe_current"):
            _check_choice(name, getattr(self, name), OBSERVE_MODES)
        for name in ("wind", "current"):
            _check_choice(name, getattr(self, name), SOURCES)
        _check_choice("fh_scenario", self.fh_scenario, tuple(FH_SCENARIOS))

    @classmethod
    def from_config(cls, config: Any) -> "WindCurrentSpec":
        """
        Spec from a complete 'wind_current' dict.

        Raises:
            ValueError: Not a dict, unknown or missing keys, or invalid values.
        """

        if not isinstance(config, Mapping):
            raise ValueError(f"'{CONFIG_KEY}' must be a dict, e.g. {EXAMPLE}; got {config!r}.")
        check_partial_config(config)
        missing = [f.name for f in fields(cls) if f.name not in config]
        if missing:
            raise ValueError(f"'{CONFIG_KEY}' is missing {missing}, e.g. {EXAMPLE}.")
        return cls(**{f.name: config[f.name] for f in fields(cls)})

    @property
    def obs_dim(self) -> int:
        """
        Number of wind/current observation features (0, 2 or 4).
        """

        return 2 * (self.observe_wind != OFF) + 2 * (self.observe_current != OFF)

    @property
    def all_off(self) -> bool:
        """
        True if nothing is observed (slots) or requested to be simulated.
        """

        return self.obs_dim == 0 and self.wind == NONE and self.current == NONE

    def as_dict(self) -> Dict[str, str]:
        """
        The settings as a 'wind_current' dict.
        """

        return {f.name: getattr(self, f.name) for f in fields(self)}


def _check_choice(name: str, value: Any, choices: Tuple[str, ...]) -> None:
    """
    Raises:
        ValueError: If `value` is not one of `choices`.
    """

    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"'{CONFIG_KEY}'['{name}'] must be one of {list(choices)}, got {value!r}.")


def check_partial_config(config: Mapping) -> None:
    """
    Check the keys and values present in a (pipeline block's partial)
    'wind_current' dict.

    Raises:
        ValueError: Unknown keys or invalid values.
    """

    known = [f.name for f in fields(WindCurrentSpec)]
    unknown = sorted(set(config) - set(known))
    if unknown:
        raise ValueError(f"'{CONFIG_KEY}': unknown key(s) {unknown}; accepted: {known}.")
    for name, value in config.items():
        if name in ("observe_wind", "observe_current"):
            _check_choice(name, value, OBSERVE_MODES)
        elif name in ("wind", "current"):
            _check_choice(name, value, SOURCES)
        else:
            _check_choice(name, value, tuple(FH_SCENARIOS))


def reject_legacy_keys(config: Mapping, where: str = "config") -> None:
    """
    Raises:
        ValueError: If `config` still has the former 'wind'/'current'/'scenario'
            keys or ua_surrogate_config['wind_current'].
    """

    legacy = [key for key in LEGACY_KEYS if key in config]
    if legacy:
        raise ValueError(f"{where}: {legacy} are no longer supported; use {EXAMPLE}.")
    ua_config = config.get("ua_surrogate_config")
    if isinstance(ua_config, Mapping) and "wind_current" in ua_config:
        raise ValueError(f"{where}: ua_surrogate_config['wind_current'] is no longer supported; set the "
                         f"source with 'wind' and 'current' in {EXAMPLE}.")


def resolve_wind_current(config: Mapping, env_name: str, *, warn: bool = True) -> WindCurrentSpec:
    """
    Validated wind/current settings for one environment (see module docstring).

    Args:
        config: Configuration with 'wind_current', 'dynamics_model' and
            'ship_model' (and 'ua_surrogate_config' for Model.UANTWERP).
        env_name: Canonical environment name (env_factory). Environments
            outside SUPPORTED_ENVS and UNSUPPORTED_ENVS (AirSim, LunarLander)
            do not use the settings; they are only parsed.
        warn: Log the warnings (False for a pre-check that runs before the
            environment is built, which then warns itself).

    Returns:
        The WindCurrentSpec, unchanged from the configuration.

    Raises:
        ValueError: Legacy keys, invalid values, or conflicting settings.
    """

    reject_legacy_keys(config)
    if CONFIG_KEY not in config:
        raise ValueError(f"The configuration has no '{CONFIG_KEY}' setting, e.g. {EXAMPLE}.")
    spec = WindCurrentSpec.from_config(config[CONFIG_KEY])

    if env_name in UNSUPPORTED_ENVS:
        if not spec.all_off and env_name in TOWING_TANK_ENVS:
            raise ValueError(f"{env_name} (towing tank) does not use wind and current: set observe_wind and "
                             f"observe_current to '{OFF}' and wind and current to '{NONE}' (got {spec.as_dict()}).")
        if not spec.all_off:
            raise ValueError(f"{env_name} does not support wind and current yet: set observe_wind and "
                             f"observe_current to '{OFF}' and wind and current to '{NONE}' (got {spec.as_dict()}).")
        return spec
    if env_name not in SUPPORTED_ENVS:
        return spec

    model = config.get("dynamics_model")
    model_name = getattr(model, "name", str(model))
    ua_full = _ua_preset_has_wind_current(config) if model == Model.UANTWERP else False
    if ua_full is None:
        return spec     # unknown preset: the surrogate itself reports it
    if model == Model.FH_TABULAR:
        sync = env_name == SIM_SYNC_ENV
        check_sources(spec, f"{env_name}", "FH", FH_SYNC_WIND_SOURCES if sync else FH_WIND_SOURCES,
                      FH_CURRENT_SOURCES, wind_hint=" (simSync owns its wind field)." if sync else ".",
                      current_hint=" (the current comes from the exercise).")
        simulated = _check_fh_scenario(spec, env_name, warn)
    elif ua_full:
        preset = (config.get("ua_surrogate_config") or {}).get("preset")
        check_sources(spec, f"UANTWERP preset '{preset}'", "this preset", UA_FULL_SOURCES, UA_FULL_SOURCES,
                      same_source=True)
        simulated = (spec.wind != NONE, spec.current != NONE)
    else:
        if model == Model.UANTWERP:
            model_name = f"UANTWERP preset '{(config.get('ua_surrogate_config') or {}).get('preset')}'"
        check_sources(spec, model_name, model_name, NO_SOURCES, NO_SOURCES)
        simulated = (False, False)

    if warn:
        for name, sim, observe in (("wind", simulated[0], spec.observe_wind),
                                   ("current", simulated[1], spec.observe_current)):
            if sim and observe != ACTUAL:
                logger.warning("%s with %s: %s is simulated but observe_%s='%s', so the agent does not see it.",
                               env_name, model_name, name, name, observe)
    return spec


def _ua_preset_has_wind_current(config: Mapping) -> Optional[bool]:
    """
    Whether the configured UAntwerp preset has wind and current inputs; None
    for a missing or unknown preset (the surrogate reports that itself).
    """

    from fw.surrogate.presets import get_preset

    preset = (config.get("ua_surrogate_config") or {}).get("preset")
    try:
        return bool(get_preset(preset).scenario.includes_wind_current)
    except (ValueError, KeyError, TypeError):
        return None


def _check_fh_scenario(spec: WindCurrentSpec, env_name: str, warn: bool) -> Tuple[bool, bool]:
    """
    FH scenario rules (the sources are checked by check_sources); returns what
    the scenario simulates (wind, current).
    """

    sim_wind, sim_current = scenario_wind_current(spec.fh_scenario)
    if spec.wind == RANDOM and not sim_wind:
        raise ValueError(f"{env_name}: wind='{RANDOM}' needs an FH scenario with wind, but "
                         f"fh_scenario='{spec.fh_scenario}' has none (no wind field to randomize).")
    if warn:
        for name, source, sim in (("wind", spec.wind, sim_wind), ("current", spec.current, sim_current)):
            if (source != NONE) != sim:
                logger.warning("%s: %s='%s', but fh_scenario='%s' has %s; FH simulates %s.",
                               env_name, name, source, spec.fh_scenario, name if sim else f"no {name}",
                               f"the scenario's {name}" if sim else f"no {name}")
    return sim_wind, sim_current


def check_sources(spec: WindCurrentSpec, where: str, model_name: str, wind_sources: Tuple[str, ...],
                  current_sources: Tuple[str, ...], *, same_source: bool = False, wind_hint: str = ".",
                  current_hint: str = ".") -> None:
    """
    Check the wind and current sources of `spec` against one dynamics model
    (shared by resolve_wind_current and check_against_dynamics).

    Rules, per quantity (wind, then current):
        - A model that does not simulate the quantity (sources (NONE,))
          needs source "none", and observe "actual" is refused ("zeros" or
          "off" instead).
        - Otherwise the source must be one of the supported sources.
    Then, if `same_source`, wind and current must be the same source.

    Args:
        spec: The wind/current settings to check.
        where: Prefix of the error messages (e.g. the environment or preset).
        model_name: Name of the model in the unsupported-source message.
        wind_sources: Supported wind sources; (NONE,) = the model does not
            simulate wind.
        current_sources: Supported current sources; (NONE,) = the model does
            not simulate current.
        same_source: Require wind == current (one shared source, e.g. the
            UAntwerp full_env surrogate).
        wind_hint: Appended to the unsupported wind source message, with
            its final punctuation (default ".").
        current_hint: Appended to the unsupported current source message,
            with its final punctuation (default ".").

    Raises:
        ValueError: For the first violated rule.
    """

    for name, source, sources, hint in (("wind", spec.wind, wind_sources, wind_hint),
                                        ("current", spec.current, current_sources, current_hint)):
        if tuple(sources) == NO_SOURCES:
            if source != NONE:
                raise ValueError(f"{where} does not simulate {name}: set {name}='{NONE}' (got '{source}').")
            if getattr(spec, f"observe_{name}") == ACTUAL:
                raise ValueError(f"{where} does not simulate {name}, so observe_{name}='{ACTUAL}' is not "
                                 f"possible; use '{ZEROS}' to keep the observation slots (e.g. for a later "
                                 f"transfer) or '{OFF}'.")
        elif source not in sources:
            raise ValueError(f"{where}: {name}='{source}' is not possible with {model_name}; use one of "
                             f"{list(sources)}{hint}")
    if same_source and spec.wind != spec.current:
        raise ValueError(f"{where}: wind='{spec.wind}' and current='{spec.current}' must be the same source.")


def check_against_dynamics(spec: WindCurrentSpec, dynamics) -> None:
    """
    The rules of check_sources for a built dynamics model (its
    supported_wind_current_sources), plus, for a model whose engine decides on
    random wind (FH), that the engine randomizes exactly when wind='random'.
    Errors only: the warnings come from resolve_wind_current. Used by PySimEnv,
    so a directly built env is checked like a configured one.

    Raises:
        ValueError: For a violated rule.
    """

    name = type(dynamics).__name__
    wind_sources, current_sources = dynamics.supported_wind_current_sources()
    check_sources(spec, name, name, wind_sources, current_sources,
                  same_source=bool(dynamics.single_wind_current_source))
    randomizes = dynamics.engine_randomizes_wind()
    if randomizes is not None and randomizes != (spec.wind == RANDOM):
        verb = "randomizes" if randomizes else "does not randomize"
        raise ValueError(f"{name}: wind='{spec.wind}', but its engine {verb} the wind (random_wind={randomizes}).")


def check_transfer_layout(source: WindCurrentSpec, target: WindCurrentSpec, source_name: str,
                          target_name: str) -> None:
    """
    A policy transfers only between blocks that agree on which of observe_wind
    and observe_current are "off" ("zeros" and "actual" share a layout). The
    shape check of the policy cannot tell wind-only from current-only (both 2
    slots), and the surge scale depends on observe_current.

    Raises:
        ValueError: If the two layouts differ.
    """

    def layout(spec: WindCurrentSpec) -> str:
        """
        The spec's observation settings, for the message.
        """

        return f"observe_wind={spec.observe_wind}, observe_current={spec.observe_current}"

    if (source.observe_wind == OFF) != (target.observe_wind == OFF) or \
            (source.observe_current == OFF) != (target.observe_current == OFF):
        raise ValueError(
            f"Block '{target_name}' reuses the policy of '{source_name}', but their wind/current observation "
            f"layouts differ ('{source_name}': {layout(source)}; '{target_name}': {layout(target)}). Make both "
            f"blocks agree on which of observe_wind and observe_current are '{OFF}' ('{ZEROS}' and '{ACTUAL}' "
            f"share a layout).")


def spec_or_default(spec: Union[WindCurrentSpec, Mapping, None]) -> WindCurrentSpec:
    """
    `spec` as a WindCurrentSpec: the default (nothing observed or simulated) for
    None, a 'wind_current' dict merged over the default.

    Raises:
        TypeError: For any other type.
        ValueError: Unknown keys or invalid values in a dict.
    """

    if spec is None:
        return WindCurrentSpec()
    if isinstance(spec, WindCurrentSpec):
        return spec
    if isinstance(spec, Mapping):
        check_partial_config(spec)
        return WindCurrentSpec.from_config({**WindCurrentSpec().as_dict(), **spec})
    raise TypeError(f"wind_current must be a WindCurrentSpec, a '{CONFIG_KEY}' dict or None, e.g. {EXAMPLE}; "
                    f"got {type(spec).__name__}.")
