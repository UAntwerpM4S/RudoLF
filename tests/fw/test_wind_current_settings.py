"""
resolve_wind_current: the agreed OK / warning / error matrix per dynamics model
and environment, legacy keys, and that the settings are never changed.
"""

import logging
import pytest

from fw.dynamics.dynamics_model import Model
from fw.configuration.wind_current import WindCurrentSpec, resolve_wind_current

LOGGER = "fw.configuration.wind_current"


def _config(model, preset=None, **wind_current):
    """
    Minimal config for resolve_wind_current; unset settings are off / none.
    """

    settings = {"observe_wind": "off", "observe_current": "off", "wind": "none", "current": "none",
                "fh_scenario": "nowindnocurrent", **wind_current}
    config = {"dynamics_model": model, "wind_current": settings}
    if preset is not None:
        config["ua_surrogate_config"] = {"preset": preset}
    return config


def _resolve(config, env_name="PySimEnv", caplog=None):
    """
    resolve_wind_current; returns (spec, warning messages) with caplog.
    """

    if caplog is None:
        return resolve_wind_current(config, env_name), []
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        spec = resolve_wind_current(config, env_name)
    return spec, [r.getMessage() for r in caplog.records if r.name == LOGGER]


# ---------------------------------------------------------------- models without wind and current

@pytest.mark.parametrize("model", [Model.FOSSEN, Model.NOMOTO, Model.UGENT_SURROGATE, Model.FOSSEN_SWAY_FLIP])
@pytest.mark.parametrize("observe", ["off", "zeros"])
def test_model_without_wind_current_accepts_off_and_zeros(model, observe, caplog):
    """
    "off" and "zeros" with nothing simulated: OK, no message.
    """

    spec, warnings = _resolve(_config(model, observe_wind=observe, observe_current=observe), caplog=caplog)
    assert spec.observe_wind == observe and warnings == []


@pytest.mark.parametrize("settings, match", [
    ({"observe_wind": "actual"}, "observe_wind='actual' is not possible; use 'zeros'"),
    ({"observe_current": "actual"}, "observe_current='actual'"),
    ({"wind": "random"}, "does not simulate wind"),
    ({"current": "exercise"}, "does not simulate current"),
    ({"wind": "lookup", "observe_wind": "actual"}, "does not simulate wind"),
])
def test_model_without_wind_current_refuses_sources_and_actual(settings, match):
    """
    A source other than "none", or "actual", is an error.
    """

    with pytest.raises(ValueError, match=match):
        resolve_wind_current(_config(Model.FOSSEN, **settings), "PySimEnv")


@pytest.mark.parametrize("preset", ["myzako_clean", "myzako_confined", "tripoli_confined"])
def test_ua_preset_without_wind_current_is_a_model_without_them(preset):
    """
    UA presets without wind/current inputs follow the same rules.
    """

    resolve_wind_current(_config(Model.UANTWERP, preset, observe_wind="zeros"), "PySimEnv")
    with pytest.raises(ValueError, match=f"preset '{preset}' does not simulate wind"):
        resolve_wind_current(_config(Model.UANTWERP, preset, wind="random", current="random"), "PySimEnv")


# ---------------------------------------------------------------- UAntwerp full_env

@pytest.mark.parametrize("source", ["none", "random", "lookup"])
@pytest.mark.parametrize("observe", ["off", "zeros", "actual"])
def test_ua_full_combinations(source, observe, caplog):
    """
    Any source with any observation: OK; a warning only when something is
    simulated but observed "off" or "zeros". "actual" with "none": no message.
    """

    config = _config(Model.UANTWERP, "myzako_full", observe_wind=observe, observe_current=observe,
                     wind=source, current=source)
    spec, warnings = _resolve(config, caplog=caplog)
    assert spec.wind == spec.current == source
    if source != "none" and observe != "actual":
        assert len(warnings) == 2 and all("the agent does not see it" in w for w in warnings)
    else:
        assert warnings == []


def test_ua_full_needs_one_source_and_no_exercise():
    """
    Different sources, or "exercise", are errors.
    """

    with pytest.raises(ValueError, match="same source"):
        resolve_wind_current(_config(Model.UANTWERP, "myzako_full", wind="random", current="none"), "PySimEnv")
    with pytest.raises(ValueError, match="'exercise' is not possible"):
        resolve_wind_current(_config(Model.UANTWERP, "myzako_full", wind="exercise", current="exercise"),
                             "PySimEnv")


def test_unknown_ua_preset_is_left_to_the_surrogate():
    """
    A preset typo is not judged here (the surrogate raises the clear error).
    """

    resolve_wind_current(_config(Model.UANTWERP, "myzako_fulll", wind="random", current="random"), "PySimEnv")


# ---------------------------------------------------------------- FH

@pytest.mark.parametrize("scenario, wind, current", [
    ("windcurrent", "exercise", "exercise"),
    ("windcurrent", "random", "exercise"),
    ("windnocurrent", "random", "none"),
    ("nowindnocurrent", "none", "none"),
])
def test_fh_sources_matching_the_scenario(scenario, wind, current, caplog):
    """
    Sources that match the scenario, observed "actual": no message.
    """

    config = _config(Model.FH_TABULAR, observe_wind="actual", observe_current="actual", wind=wind, current=current,
                     fh_scenario=scenario)
    assert _resolve(config, "FhSimEnv", caplog)[1] == []


@pytest.mark.parametrize("scenario, wind, current, expected", [
    ("windcurrent", "none", "exercise", "wind='none', but fh_scenario='windcurrent' has wind; FH simulates the "
                                        "scenario's wind"),
    ("windnocurrent", "exercise", "exercise", "current='exercise', but fh_scenario='windnocurrent' has no "
                                              "current; FH simulates no current"),
    ("nowindnocurrent", "exercise", "none", "wind='exercise', but fh_scenario='nowindnocurrent' has no wind"),
])
def test_fh_scenario_decides_and_a_mismatch_warns(scenario, wind, current, expected, caplog):
    """
    The scenario decides; a source that disagrees only warns, and the settings stay unchanged.
    """

    config = _config(Model.FH_TABULAR, observe_wind="actual", observe_current="actual", wind=wind, current=current,
                     fh_scenario=scenario)
    spec, warnings = _resolve(config, "FhSimEnv", caplog)
    assert any(expected in w for w in warnings)
    assert spec.as_dict() == config["wind_current"]


def test_fh_unobserved_scenario_wind_warns(caplog):
    """
    A scenario with wind/current observed "off"/"zeros": warning per quantity.
    """

    config = _config(Model.FH_TABULAR, observe_wind="zeros", observe_current="off", wind="exercise",
                     current="exercise", fh_scenario="windcurrent")
    warnings = _resolve(config, "FhSimEnv", caplog)[1]
    assert sum("the agent does not see it" in w for w in warnings) == 2


@pytest.mark.parametrize("settings, match", [
    ({"wind": "random", "fh_scenario": "nowindnocurrent"}, "needs an FH scenario with wind"),
    ({"wind": "lookup"}, "wind='lookup' is not possible with FH"),
    ({"current": "random"}, "current='random' is not possible with FH"),
    ({"current": "lookup"}, "current='lookup' is not possible with FH"),
])
def test_fh_errors(settings, match):
    """
    Random wind without wind in the scenario, and sources FH cannot produce.
    """

    with pytest.raises(ValueError, match=match):
        resolve_wind_current(_config(Model.FH_TABULAR, **settings), "FhSimEnv")


def test_sim_sync_has_no_random_wind():
    """
    simSync owns its wind field; otherwise the FH rules apply to the declared scenario.
    """

    with pytest.raises(ValueError, match="simSync owns its wind field"):
        resolve_wind_current(_config(Model.FH_TABULAR, wind="random", fh_scenario="windcurrent"), "FhSimSyncEnv")
    resolve_wind_current(_config(Model.FH_TABULAR, wind="exercise", current="exercise", fh_scenario="windcurrent",
                                 observe_wind="actual", observe_current="actual"), "FhSimSyncEnv")


# ---------------------------------------------------------------- settings and legacy keys

def test_settings_are_validated_and_never_changed():
    """
    Invalid values and missing keys raise; a valid dict comes back as given.
    """

    config = _config(Model.FOSSEN, observe_wind="zeros")
    assert resolve_wind_current(config, "PySimEnv").as_dict() == config["wind_current"]
    with pytest.raises(ValueError, match="observe_current"):
        WindCurrentSpec(observe_current="maybe")
    incomplete = dict(config, wind_current={"observe_wind": "off"})
    with pytest.raises(ValueError, match="is missing"):
        resolve_wind_current(incomplete, "PySimEnv")
    with pytest.raises(ValueError, match="no 'wind_current' setting"):
        resolve_wind_current({"dynamics_model": Model.FOSSEN}, "PySimEnv")


@pytest.mark.parametrize("legacy", [{"wind": True}, {"current": False}, {"scenario": "DDShip_scenario3_windcurrent"},
                                    {"ua_surrogate_config": {"preset": "myzako_full", "wind_current": "random"}}])
def test_legacy_keys_are_refused_with_the_new_syntax(legacy):
    """
    The former keys are a hard error that shows the new setting.
    """

    from fw.configuration.env_factory import build_pysim_config
    from fw.configuration.config import load_config_parameters

    config = dict(_config(Model.FOSSEN), **legacy)
    with pytest.raises(ValueError, match="no longer supported.*wind_current"):
        resolve_wind_current(config, "PySimEnv")
    with pytest.raises(ValueError, match="no longer supported"):
        build_pysim_config(dict(load_config_parameters(), **legacy))


def test_airsim_and_lunar_do_not_use_the_settings():
    """
    Environments without wind/current support beyond PySim are not judged.
    """

    for env_name in ("AirSimEnv", "LunarLander"):
        resolve_wind_current(_config(Model.FOSSEN, wind="random", observe_wind="actual"), env_name)


def test_obs_dim_follows_the_layout():
    """
    2 features per observed quantity, in the order wind, current.
    """

    assert WindCurrentSpec().obs_dim == 0
    assert WindCurrentSpec(observe_wind="zeros").obs_dim == 2
    assert WindCurrentSpec(observe_current="actual").obs_dim == 2
    assert WindCurrentSpec(observe_wind="actual", observe_current="zeros").obs_dim == 4


# ---------------------------------------------------------------- call sites across the source tree

@pytest.mark.parametrize("callee, target", [
    ("PySimEnv", "fw.environments.py_sim_env:PySimEnv"),
    ("FhSimBridge", "fw.simulators.fh_sim_bridge:FhSimBridge"),
    ("SimSyncBridge", "fw.simulators.sync_sim_bridge:SimSyncBridge"),
    ("UAntwerpSurrogate", "fw.dynamics.uantwerp_surrogate:UAntwerpSurrogate"),
])
def test_every_call_site_uses_existing_keyword_arguments(callee, target):
    """
    Every call in src (tools and validation scripts included) passes only
    keywords the constructor accepts, so a removed argument cannot linger in
    code that is only imported by the tests.
    """

    import ast
    import inspect
    import importlib
    from pathlib import Path

    module_name, class_name = target.split(":")
    accepted = set(inspect.signature(getattr(importlib.import_module(module_name), class_name).__init__).parameters)
    src = Path(__file__).resolve().parents[2] / "src"
    bad = []
    for path in src.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", getattr(node.func, "attr", None))
            if name != callee:
                continue
            for kw in node.keywords:
                if kw.arg is not None and kw.arg not in accepted:
                    bad.append(f"{path.relative_to(src)}:{node.lineno} {kw.arg}=")
    assert not bad, bad


def test_legacy_ua_wind_current_in_a_block_shows_the_new_syntax():
    """
    A block's ua_surrogate_config['wind_current'] is refused with the new setting in the message.
    """

    from fw.scheduling.run_loader import PipelineSpecError, _parse_spec

    block = {"name": "b0", "env_type": "PySimEnv", "action": "train",
             "ua_surrogate_config": {"preset": "myzako_full", "wind_current": "random"}}
    with pytest.raises(PipelineSpecError, match="no longer supported.*observe_wind"):
        _parse_spec({"blocks": [block]}, "test")


def test_diagnose_fh_initialization_config_is_accepted(monkeypatch):
    """
    model_comparison.diagnose_fh_initialization's config passes the wind/current
    check for FhSimEnv (the env build itself is stubbed: no FH here).
    """

    from fw.configuration import env_factory
    from fw.surrogate.validation import model_comparison

    checked = []

    def build(name, config):
        """
        Run the real check on the config the tool builds, then stop.
        """

        checked.append(resolve_wind_current(config, name))
        raise RuntimeError("stop before FH")

    monkeypatch.setattr(env_factory, "build_default_environment", build)
    with pytest.raises(RuntimeError, match="stop before FH"):
        model_comparison.diagnose_fh_initialization()
    assert checked and checked[0].all_off and checked[0].fh_scenario == "nowindnocurrent"


def test_wind_current_env_names_match_the_factory():
    """
    The env names the check knows are exactly the factory's wind/current envs.
    """

    from fw.configuration.env_factory import WIND_CURRENT_ENVS
    from fw.configuration.wind_current import SUPPORTED_ENVS, UNSUPPORTED_ENVS, SIM_SYNC_ENV

    assert SUPPORTED_ENVS | UNSUPPORTED_ENVS == WIND_CURRENT_ENVS
    assert not SUPPORTED_ENVS & UNSUPPORTED_ENVS and SIM_SYNC_ENV in SUPPORTED_ENVS


def test_fh_sim_env_builds_the_bridge_only_for_fh_dynamics(monkeypatch):
    """
    FhSimEnv with a non-FH model needs no FH installation (no bridge, no exercise
    written); with FH the bridge randomizes the wind exactly for wind='random'.
    """

    from fw.configuration import env_factory
    from fw.ships.ship_factory import ShipModel
    from fw.configuration.config import get_config_parameters

    off = {"observe_wind": "off", "observe_current": "off", "wind": "none", "current": "none",
           "fh_scenario": "windcurrent"}
    created = []

    class _Bridge:
        """
        Records FhSimBridge arguments; reports the scenario's wind/current.
        """

        ship_model = ShipModel.MYZAKO_37

        def __init__(self, **kwargs):
            """
            Record kwargs.
            """

            created.append(kwargs)
            self.simulates_wind = self.simulates_current = True
            self.random_wind = kwargs["random_wind"]
            self.initial_vessel_state = None

    monkeypatch.setattr(env_factory, "FhSimBridge", _Bridge)
    config = dict(get_config_parameters(), dynamics_model=Model.FOSSEN, ship_model=ShipModel.MYZAKO_37,
                  wind_current=off)
    env = env_factory.FhSimEnvironment("FhSimEnv", env_factory.build_fhsim_config(config))
    assert created == [] and env.env._fh_sim is None
    for wind in ("random", "exercise"):
        fh = dict(off, observe_wind="actual", observe_current="actual", wind=wind, current="exercise")
        config = dict(config, dynamics_model=Model.FH_TABULAR, wind_current=fh)
        env_factory.FhSimEnvironment("FhSimEnv", env_factory.build_fhsim_config(config))
        assert created[-1] == {"ship_model": ShipModel.MYZAKO_37, "fh_scenario": "windcurrent",
                               "random_wind": wind == "random"}


# ---------------------------------------------------------------- directly built PySimEnv, run record

@pytest.mark.parametrize("settings, match", [
    ({"wind": "random"}, "Fossen does not simulate wind"),
    ({"observe_current": "actual"}, "observe_current='actual' is not possible; use 'zeros'"),
])
def test_directly_built_env_is_checked_like_a_configured_one(settings, match):
    """
    PySimEnv applies the same model rules without resolve_wind_current.
    """

    from fw.environments.py_sim_env import PySimEnv
    from fw.ships.ship_factory import ShipModel

    with pytest.raises(ValueError, match=match):
        PySimEnv(dynamics_model=Model.FOSSEN, ship_model=ShipModel.MYZAKO_37, wind_current=WindCurrentSpec(**settings))


def test_run_record_has_fh_scenario_only_for_fh_blocks():
    """
    describe_block_config drops fh_scenario for blocks that do not run FH.
    """

    from fw.scheduling import pipeline_env
    from fw.scheduling.run_loader import _parse_spec

    off = {"observe_wind": "off", "observe_current": "off", "wind": "none", "current": "none",
           "fh_scenario": "nowindnocurrent"}
    blocks = _parse_spec({"blocks": [
        {"name": "fossen", "env_type": "PySimEnv", "dynamics_model": "FOSSEN", "action": "train", "wind_current": off},
        {"name": "fh", "env_type": "FhSimEnv", "dynamics_model": "FH_TABULAR", "ship_model": "MYZAKO_37",
         "action": "train", "wind_current": off},
    ]}, "test").blocks
    record = pipeline_env.resolved_block_configs(blocks)
    assert "fh_scenario" not in record["fossen"]["wind_current"]
    assert record["fossen"]["wind_current"]["wind"] == "none"
    assert record["fh"]["wind_current"]["fh_scenario"] == "nowindnocurrent"


def test_config_py_defaults_build_a_fossen_env_without_wind_current():
    """
    config.py's defaults: Fossen with default_profile, nothing observed or simulated, 14 features
    (13 base and the target speed).
    """

    from fw.configuration import env_factory
    from fw.configuration.config import get_config_parameters

    config = get_config_parameters()
    assert config["dynamics_model"] == Model.FOSSEN and config["profile"] == "default_profile"
    spec = resolve_wind_current(config, "PySimEnv")
    assert spec.all_off and spec.fh_scenario == "nowindnocurrent"
    env = env_factory.PySimEnvironment("PySimEnv", env_factory.build_pysim_config(config))
    assert env.env.observation_space.shape == (14,)


def test_spec_or_default_takes_a_dict_and_refuses_other_types():
    """
    A 'wind_current' dict is merged over the default; another type is a TypeError
    (also from PySimEnv, before anything is built); an unknown key is a ValueError.
    """

    from fw.environments.py_sim_env import PySimEnv
    from fw.configuration.wind_current import WindCurrentSpec, spec_or_default

    assert spec_or_default(None) == WindCurrentSpec()
    assert spec_or_default({"observe_wind": "zeros"}) == WindCurrentSpec(observe_wind="zeros")
    for wrong in ("zeros", 3):
        with pytest.raises(TypeError, match="must be a WindCurrentSpec"):
            spec_or_default(wrong)
    with pytest.raises(TypeError, match="must be a WindCurrentSpec"):
        PySimEnv(wind_current="zeros")
    with pytest.raises(ValueError):
        spec_or_default({"bogus": 1})


def test_default_ua_preset_is_myzako_confined():
    """
    config.py's default UAntwerp preset is myzako_confined (no wind/current lookup needed).
    """

    from fw.configuration.config import load_config_parameters

    assert load_config_parameters()["ua_surrogate_config"]["preset"] == "myzako_confined"
