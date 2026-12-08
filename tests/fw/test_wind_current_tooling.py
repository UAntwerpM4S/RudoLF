"""
Wind/current tooling: importability of the FH validation scripts, early pipeline
validation of the wind_current settings, and the dataset-layout check of the scale tool.
"""

import pytest
import importlib
import numpy as np


@pytest.mark.parametrize("module", [
    "fw.surrogate.validation.model_comparison",
    "fw.surrogate.validation.model_comparison_wind",
    "fw.surrogate.validation.model_comparison_current",
    "fw.surrogate.sim_fh_dataset_generator",
])
def test_fh_validation_scripts_import(module):
    """
    The FH validation scripts import without FH (they broke when a re-export was removed).
    """

    importlib.import_module(module)


def _block(**extra):
    """
    Minimal valid pipeline block, PySimEnv training with Fossen.
    """

    block = {"name": "b1", "env_type": "PySimEnv", "action": "train"}
    block.update(extra)
    return block


OFF = {"observe_wind": "off", "observe_current": "off", "wind": "none", "current": "none"}


@pytest.mark.parametrize("legacy", [{"wind": True}, {"current": False}, {"scenario": "DDShip_scenario3_windcurrent"}])
def test_pipeline_rejects_legacy_keys_at_load(legacy):
    """
    The former wind/current/scenario block keys fail at load with the new syntax in the message.
    """

    from fw.scheduling.run_loader import PipelineSpecError, _parse_spec

    with pytest.raises(PipelineSpecError, match="no longer supported.*wind_current"):
        _parse_spec({"blocks": [_block(**legacy)]}, "test")


@pytest.mark.parametrize("wind_current, match", [
    ({"observe": "off"}, "unknown key"),
    ({"observe_wind": "yes"}, "observe_wind"),
    ({"wind": "csv"}, "'wind'"),
    ({"fh_scenario": "DDShip_scenario3_windcurrent"}, "fh_scenario"),
    ("off", "must be an object"),
])
def test_pipeline_rejects_invalid_wind_current_at_load(wind_current, match):
    """
    Unknown keys and invalid values in a block's wind_current fail at load.
    """

    from fw.scheduling.run_loader import PipelineSpecError, _parse_spec

    with pytest.raises(PipelineSpecError, match=match):
        _parse_spec({"blocks": [_block(wind_current=wind_current)]}, "test")


def test_block_wind_current_is_merged_over_config_py():
    """
    A partial block wind_current keeps config.py's other keys; no key changes otherwise.
    """

    from fw.configuration.config import load_config_parameters
    from fw.scheduling import pipeline_env
    from fw.scheduling.run_loader import _parse_spec

    block = _parse_spec({"blocks": [_block(wind_current={"observe_wind": "zeros"})]}, "test").blocks[0]
    resolved = pipeline_env.block_framework_config(block, pipeline_env.resolve_block_profile(block))
    expected = dict(load_config_parameters()["wind_current"], observe_wind="zeros")
    assert resolved["wind_current"] == expected
    assert "wind" not in resolved and "current" not in resolved and "scenario" not in resolved


def test_scale_tool_refuses_a_non_full_env_csv(tmp_path):
    """
    A confined_ukc CSV (37 columns, wider than a full_env raw row) is refused.
    """

    from fw.surrogate.compute_wind_current_obs_scales import load_env_columns
    from fw.surrogate.schema import get_scenario

    width = get_scenario("confined_ukc").raw_input_dim + 3 + 1
    path = tmp_path / "confined.csv"
    np.savetxt(path, np.ones((3, width)), delimiter=",")
    with pytest.raises(ValueError, match="full_env"):
        load_env_columns(path)


def test_current_line_follower_stays_in_range():
    """
    The direction is always in [-pi, pi), also for a line along -x (where atan2 can give +pi).
    """

    from fw.dynamics.uantwerp_surrogate import CurrentLineFollower

    f = CurrentLineFollower(-1.0, 10.0)
    for _ in range(50):
        d = f.step(0.0, 1.0, 0.1)
        assert -np.pi <= d < np.pi



def _pipeline_blocks(**block):
    """
    Parsed pipeline blocks for one block with the given fields.
    """

    from fw.scheduling.run_loader import _parse_spec

    return _parse_spec({"blocks": [_block(**block)]}, "test").blocks


@pytest.fixture
def full_preset_config(monkeypatch):
    """
    Pipeline config whose UAntwerp surrogate uses the myzako_full preset.
    """

    from fw.configuration import config as config_module
    from fw.scheduling import pipeline_env

    def load():
        """
        config.py with the myzako_full preset.
        """

        cfg = config_module.load_config_parameters()
        cfg["ua_surrogate_config"] = {"preset": "myzako_full"}
        return cfg

    monkeypatch.setattr(pipeline_env, "load_config_parameters", load)


def test_preflight_rejects_conflicting_settings(full_preset_config):
    """
    A UAntwerp full_env block with two sources, or a Fossen block with a source
    or an "actual" observation, fails before any block runs; unobserved wind is accepted.
    """

    from fw.scheduling.pipeline_scheduler import PipelineScheduler

    mixed = {"observe_wind": "actual", "observe_current": "actual", "wind": "random", "current": "none"}
    with pytest.raises(ValueError, match="same source"):
        PipelineScheduler._preflight(_pipeline_blocks(dynamics_model="UANTWERP", ship_model="MYZAKO_37",
                                                      wind_current=mixed))
    with pytest.raises(ValueError, match="does not simulate wind"):
        PipelineScheduler._preflight(_pipeline_blocks(dynamics_model="FOSSEN", wind_current={"wind": "random"}))
    with pytest.raises(ValueError, match="use 'zeros'"):
        PipelineScheduler._preflight(_pipeline_blocks(dynamics_model="FOSSEN",
                                                      wind_current=dict(OFF, observe_current="actual")))
    PipelineScheduler._preflight(_pipeline_blocks(dynamics_model="FOSSEN",
                                                  wind_current=dict(OFF, observe_current="zeros")))
    PipelineScheduler._preflight(_pipeline_blocks(dynamics_model="UANTWERP", ship_model="MYZAKO_37",
                                                  wind_current={"observe_wind": "off", "observe_current": "off",
                                                                "wind": "random", "current": "random"}))


def test_preflight_simsync_owns_its_wind():
    """
    simSync: wind "random" is refused, the declared exercise's wind/current are accepted.
    """

    from fw.scheduling.pipeline_scheduler import PipelineScheduler

    fh = {"wind": "exercise", "current": "exercise", "fh_scenario": "windcurrent"}
    PipelineScheduler._preflight(_pipeline_blocks(env_type="FhSimSyncEnv", dynamics_model="FH_TABULAR",
                                                  wind_current=fh))
    with pytest.raises(ValueError, match="simSync owns its wind field"):
        PipelineScheduler._preflight(_pipeline_blocks(env_type="FhSimSyncEnv", dynamics_model="FH_TABULAR",
                                                      wind_current=dict(fh, wind="random")))


def test_preflight_leaves_other_errors_to_the_block(monkeypatch):
    """
    A block whose configuration cannot be resolved is not rejected up front (unchanged behavior).
    """

    from fw.scheduling import pipeline_scheduler
    from fw.scheduling.pipeline_scheduler import PipelineScheduler

    def broken(_block):
        """
        Profile resolution that fails.
        """

        raise KeyError("no such profile")

    monkeypatch.setattr(pipeline_scheduler, "resolve_block_profile", broken)
    PipelineScheduler._preflight(_pipeline_blocks(wind_current={"wind": "lookup"}))


def _execute(monkeypatch, blocks, ua_preset):
    """
    PipelineScheduler.execute() with config.py's UAntwerp preset set to
    `ua_preset` and a stubbed _run_block that resolves the block's config and
    raises like the real one for an unknown preset; returns the metrics.
    """

    from fw.configuration import config as config_module
    from fw.scheduling import pipeline_env
    from fw.scheduling.pipeline_scheduler import PipelineScheduler
    from fw.surrogate.presets import get_preset

    def load():
        """
        config.py with the given UAntwerp preset and dynamics model.
        """

        cfg = config_module.load_config_parameters()
        cfg["ua_surrogate_config"] = {"preset": ua_preset}
        return cfg

    monkeypatch.setattr(pipeline_env, "load_config_parameters", load)

    def run_block(self, block, *_args):
        """
        Stand-in for _run_block: fails, as building the env would, on an unknown preset.
        """

        cfg = pipeline_env.block_framework_config(block, pipeline_env.resolve_block_profile(block))
        if cfg["dynamics_model"].name == "UANTWERP" and block.env_type == "PySimEnv":
            get_preset(cfg["ua_surrogate_config"]["preset"])
        return {"duration": 0.0}

    monkeypatch.setattr(PipelineScheduler, "_run_block", run_block)
    return PipelineScheduler(agent_mgr=None, blocks=blocks).execute()


def _blocks(*raw):
    """
    Parsed pipeline blocks (names b0, b1, ...).
    """

    from fw.scheduling.run_loader import _parse_spec

    return _parse_spec({"blocks": [dict(name=f"b{i}", action="train", **r) for i, r in enumerate(raw)]},
                       "test").blocks


def test_execute_runs_a_lunar_block_under_a_full_preset_config(monkeypatch):
    """
    Pre-flight only checks PySimEnv-based blocks: a Lunar block next to a UA full block runs.
    """

    blocks = _blocks(dict(env_type="PySimEnv", dynamics_model="UANTWERP", ship_model="MYZAKO_37"),
                     dict(env_type="LunarLander", dynamics_model="UANTWERP"))
    metrics = _execute(monkeypatch, blocks, "myzako_full")
    assert [metrics[b]["status"] for b in ("b0", "b1")] == ["success", "success"]


def test_execute_leaves_a_preset_typo_to_its_block(monkeypatch):
    """
    An unknown preset is not raised by pre-flight: that block fails, the next one still runs.
    """

    blocks = _blocks(dict(env_type="PySimEnv", dynamics_model="UANTWERP", ship_model="MYZAKO_37"),
                     dict(env_type="PySimEnv", dynamics_model="FOSSEN", wind_current=OFF))
    metrics = _execute(monkeypatch, blocks, "myzako_confinedd")
    assert metrics["b0"]["status"] == "failure" and "myzako_confinedd" in metrics["b0"]["error"]
    assert metrics["b1"]["status"] == "success"


def test_execute_stops_before_any_block_on_a_wind_current_conflict(monkeypatch):
    """
    A conflicting wind_current in a later block stops the run before the first block.
    """

    blocks = _blocks(dict(env_type="PySimEnv", dynamics_model="FOSSEN", wind_current=OFF),
                     dict(env_type="PySimEnv", dynamics_model="UANTWERP", ship_model="MYZAKO_37",
                          wind_current={"wind": "lookup", "current": "random"}))
    with pytest.raises(ValueError, match="Block 'b1'.*same source"):
        _execute(monkeypatch, blocks, "myzako_full")


def test_unsupported_envs_need_everything_off():
    """
    MultiSimEnv and the COLAV envs refuse any wind/current setting but all off.
    """

    from fw.dynamics.dynamics_model import Model
    from fw.configuration.wind_current import resolve_wind_current

    for env_name in ("MultiSimEnv", "PySimColavEnv", "MultiPolicyColavEnv"):
        config = {"dynamics_model": Model.FOSSEN, "wind_current": dict(OFF, fh_scenario="windcurrent")}
        resolve_wind_current(config, env_name)
        for change in ({"observe_wind": "zeros"}, {"current": "exercise"}):
            config["wind_current"] = dict(OFF, fh_scenario="windcurrent", **change)
            with pytest.raises(ValueError, match="does not support wind and current yet"):
                resolve_wind_current(config, env_name)


def test_fh_scenario_on_a_non_fh_block_warns(caplog):
    """
    A block that sets fh_scenario itself without FH dynamics is warned about;
    an FH block, or a block that only inherits fh_scenario, is not.
    """

    import logging
    from fw.scheduling.run_loader import _parse_spec

    def warnings_for(**block):
        """
        'has no effect' warnings when loading one block.
        """

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="fw.scheduling.run_loader"):
            _parse_spec({"blocks": [_block(**block)]}, "test")
        return [r.getMessage() for r in caplog.records if "has no effect" in r.getMessage()]

    lines = warnings_for(dynamics_model="FOSSEN", wind_current=dict(OFF, fh_scenario="windcurrent"))
    assert len(lines) == 1 and "fh_scenario" in lines[0] and "FOSSEN" in lines[0]
    assert warnings_for(dynamics_model="FOSSEN", wind_current=OFF) == []
    assert warnings_for(env_type="FhSimEnv", dynamics_model="FH_TABULAR", ship_model="MYZAKO_37",
                        wind_current=dict(OFF, fh_scenario="windcurrent")) == []


def test_model_comparison_treats_tripoli_38_as_the_tripoli(monkeypatch):
    """
    model_comparison's Tripoli models (UGent, UA tripoli_*) run for SHIP_MODEL = TRIPOLI_38.
    """

    from fw.ships.ship_factory import ShipModel
    from fw.surrogate.validation import model_comparison

    monkeypatch.setattr(model_comparison, "SHIP_MODEL", ShipModel.TRIPOLI_38)
    assert model_comparison.tripoli_models_enabled()
    assert model_comparison.ua_presets()["UA_confined"] == "tripoli_confined"
    monkeypatch.setattr(model_comparison, "SHIP_MODEL", ShipModel.TRIPOLI)
    assert not model_comparison.tripoli_models_enabled() and model_comparison.ua_presets() == {}


@pytest.mark.parametrize("spec_file, ships", [
    ("ugent_fh_pipeline.json", ["TRIPOLI_38", "TRIPOLI_38", "TRIPOLI_38"]),
    ("ua_tripoli_confined_fh_pipeline.json", ["TRIPOLI_38", "TRIPOLI_38", "TRIPOLI_38"]),
])
def test_tripoli_pipelines_validate_in_fh_on_the_38_draft(spec_file, ships):
    """
    The Tripoli surrogate pipelines run on TRIPOLI_38 throughout, the UA one
    with the Tripoli rudder limit of 35 deg in every block.
    """

    from pathlib import Path
    from fw.scheduling import pipeline_env
    from fw.scheduling.run_loader import load_pipeline_spec
    from fw.scheduling.pipeline_scheduler import PipelineScheduler

    path = Path(pipeline_env.__file__).resolve().parents[1] / spec_file
    blocks = load_pipeline_spec(str(path)).blocks
    PipelineScheduler._preflight(blocks)
    assert [b.ship_model for b in blocks] == ships
    if spec_file.startswith("ua_tripoli"):
        for block in blocks:
            assert pipeline_env.resolve_block_profile(block).actuator.max_rudder_angle_deg in (None, 35.0)


@pytest.mark.parametrize("ship_model, ok", [("TRIPOLI", False), ("TRIPOLI_38", True), ("TRIPOLI_45", False),
                                            ("MYZAKO_37", False)])
def test_ugent_accepts_only_the_tripoli_38_draft(ship_model, ok):
    """
    UGent is identified for the Tripoli at T = 3.775 m: TRIPOLI_38 only.
    """

    from fw.dynamics.dynamics_model import Model
    from fw.ships.ship_factory import ShipModel
    from fw.environments.py_sim_env import PySimEnv

    build = lambda: PySimEnv(dynamics_model=Model.UGENT_SURROGATE, ship_model=ShipModel[ship_model],
                             ugent_surrogate_config={"ukc_percent": 363})
    if ok:
        assert build().dynamics is not None
    else:
        with pytest.raises(ValueError, match="identified for the Tripoli"):
            build()


WIND_ONLY = dict(OFF, observe_wind="zeros")
CURRENT_ONLY = dict(OFF, observe_current="zeros")


@pytest.mark.parametrize("transfer", [{"from_block": "b0"}, None])
def test_preflight_rejects_transfer_between_wind_only_and_current_only(transfer):
    """
    Wind-only and current-only layouts both have 2 slots, so the policy shape
    check passes; preflight refuses the transfer (explicit and implicit chaining).
    """

    from fw.scheduling.pipeline_scheduler import PipelineScheduler

    second = dict(env_type="PySimEnv", wind_current=CURRENT_ONLY)
    if transfer:
        second["transfer"] = transfer
    blocks = _blocks(dict(env_type="PySimEnv", wind_current=WIND_ONLY), second)
    with pytest.raises(ValueError, match="layouts differ"):
        PipelineScheduler._preflight(blocks)


def test_preflight_accepts_transfer_with_the_same_layout_and_independent_blocks():
    """
    Same slots transfer; an independent block may use another layout.
    """

    from fw.scheduling.pipeline_scheduler import PipelineScheduler

    PipelineScheduler._preflight(_blocks(dict(env_type="PySimEnv", wind_current=WIND_ONLY),
                                         dict(env_type="PySimEnv", wind_current=WIND_ONLY)))
    PipelineScheduler._preflight(_blocks(dict(env_type="PySimEnv", wind_current=WIND_ONLY),
                                         dict(env_type="PySimEnv", wind_current=CURRENT_ONLY,
                                              transfer={"independent": True})))


def test_transfer_layout_zeros_and_actual_are_interchangeable():
    """
    "zeros" and "actual" share a layout; "off" against either does not.
    """

    from fw.configuration.wind_current import WindCurrentSpec, check_transfer_layout

    zeros = WindCurrentSpec(observe_wind="zeros", observe_current="zeros")
    actual = WindCurrentSpec(observe_wind="actual", observe_current="actual")
    check_transfer_layout(zeros, actual, "a", "b")
    with pytest.raises(ValueError, match="layouts differ"):
        check_transfer_layout(zeros, WindCurrentSpec(observe_wind="zeros"), "a", "b")


def test_preflight_leaves_a_bad_policy_strategy_to_the_block():
    """
    A block built in Python with an unknown policy_strategy does not stop the
    pipeline in preflight; the block itself reports it when it runs.
    """

    from fw.scheduling.pipeline_scheduler import PipelineScheduler
    from fw.scheduling.run_spec import PipelineBlock, TransferSpec

    PipelineScheduler._preflight([PipelineBlock(name="b0", env_type="PySimEnv"),
                                  PipelineBlock(name="b1", env_type="PySimEnv",
                                                transfer=TransferSpec(policy_strategy="REUSE_OTHER"))])


def test_preflight_checks_an_external_name_only_against_an_earlier_train_block():
    """
    An external_training_name equal to an earlier train block loads that block's
    policy and is checked; one equal to a later block is not (another run's policy).
    """

    from fw.scheduling.pipeline_scheduler import PipelineScheduler

    with pytest.raises(ValueError, match="layouts differ"):
        PipelineScheduler._preflight(_blocks(
            dict(env_type="PySimEnv", wind_current=WIND_ONLY),
            dict(env_type="PySimEnv", wind_current=CURRENT_ONLY, transfer={"external_training_name": "b0"})))
    PipelineScheduler._preflight(_blocks(
        dict(env_type="PySimEnv", wind_current=WIND_ONLY, transfer={"external_training_name": "b1"}),
        dict(env_type="PySimEnv", wind_current=CURRENT_ONLY, transfer={"independent": True})))


def test_preflight_skips_the_layout_of_environments_without_wind_current():
    """
    AirSim/LunarLander do not use wind_current, so differing settings do not block a transfer.
    """

    from fw.scheduling.pipeline_scheduler import PipelineScheduler

    specs = PipelineScheduler._preflight(_blocks(dict(env_type="LunarLander", wind_current=WIND_ONLY),
                                                 dict(env_type="LunarLander", wind_current=CURRENT_ONLY)))
    assert specs == {"b0": None, "b1": None}


def test_run_time_transfer_check_uses_completed_train_blocks_only():
    """
    During the run only a completed train block of this pipeline is compared
    (a failed block wrote no policy in this run).
    """

    from fw.configuration.wind_current import WindCurrentSpec
    from fw.scheduling.pipeline_scheduler import PipelineScheduler

    specs = {"a": WindCurrentSpec(observe_wind="zeros"), "b": WindCurrentSpec(observe_current="zeros")}
    PipelineScheduler._check_transfer("b", "a", specs, set())
    PipelineScheduler._check_transfer("b", "other_run", specs, {"a"})
    with pytest.raises(ValueError, match="layouts differ"):
        PipelineScheduler._check_transfer("b", "a", specs, {"a"})


def test_execute_refuses_chaining_past_a_failed_block_to_another_layout(monkeypatch):
    """
    b0 (current only) succeeds, b1 (wind only, independent) fails, and b2 (wind
    only) then chains implicitly to b0: preflight saw b2 after b1 (same layout),
    so the run-time check fails b2 before its policy is loaded.
    """

    from types import SimpleNamespace
    from fw.scheduling import pipeline_scheduler
    from fw.scheduling.pipeline_scheduler import PipelineScheduler

    loaded = []

    def build(block, _config):
        """
        Environment stand-in; b1 fails like a broken environment would.
        """

        if block.name == "b1":
            raise RuntimeError("environment failed")
        return SimpleNamespace(gym_env=SimpleNamespace(training_name=block.name, phys_sim=None)), "PySimEnv"

    monkeypatch.setattr(pipeline_scheduler, "build_block_environment", build)
    monkeypatch.setattr(pipeline_scheduler, "apply_profile", lambda *a, **k: None)
    monkeypatch.setattr(PipelineScheduler, "_resolve_hyperparameters", lambda *a: {})
    monkeypatch.setattr(PipelineScheduler, "_save_checkpoint", lambda *a: None)
    agent_mgr = SimpleNamespace(set_environment=lambda **k: loaded.append(k["other_env_name"]),
                                train=lambda **_k: None, agent_type="PPO")
    blocks = _blocks(dict(env_type="PySimEnv", wind_current=CURRENT_ONLY),
                     dict(env_type="PySimEnv", wind_current=WIND_ONLY, transfer={"independent": True}),
                     dict(env_type="PySimEnv", wind_current=WIND_ONLY))
    metrics = PipelineScheduler(agent_mgr=agent_mgr, blocks=blocks).execute()
    assert [metrics[b]["status"] for b in ("b0", "b1", "b2")] == ["success", "failure", "failure"]
    assert "layouts differ" in metrics["b2"]["error"] and loaded == [None]
