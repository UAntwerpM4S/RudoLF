"""
FhSimBridge and wind/current without an FH installation: the exercise generated
from the scenario name, the per-episode wind-field transform (on a fake math
model) including the one-time check after a rewind, and PySimEnv's FH
observation per WindCurrentSpec.
"""

import os
import pytest
import logging
import numpy as np

from pathlib import Path
from types import SimpleNamespace
from fw.simulators import fh_sim_bridge
from fw.ships.ship_factory import ShipModel
from fw.simulators.fh_sim_bridge import FhSimBridge
from fw.configuration.wind_current import WindCurrentSpec
from fw.simulators.fh_interface_utils import WIND_SCALE_MAX, draw_wind_field_transform
from fw.simulators.fh_exercise import EXERCISE_SUBDIR, FH_SCENARIOS, exercise_wind_current

# Ship model -> (file name part, shi, oev), as given for the DDShip exercises.
SHIP_FILES = {
    ShipModel.MYZAKO_DEFAULT: ("myzako_default", "myzako_6DOF_34_3layers.shi", "d2b_inl.inv"),
    ShipModel.MYZAKO_29: ("myzako_29", "myzako_6DOF_29.shi", "d2b_inl.inv"),
    ShipModel.MYZAKO_37: ("myzako_37", "myzako_6DOF_37.shi", "d2b_inl.inv"),
    ShipModel.TRIPOLI: ("tripoli_default", "deseo_5layers_25.shi", "Norrbin_0.5T.inv"),
    ShipModel.TRIPOLI_38: ("tripoli_38", "deseo_5layers_38.shi", "Norrbin_0.5T.inv"),
    ShipModel.TRIPOLI_45: ("tripoli_45", "deseo_5layers_45.shi", "Norrbin_0.5T.inv"),
}

# The DDShip_Myzako_scenario_windcurrent.tab exercise from FH (CRLF, no final newline).
MYZAKO_DEFAULT_WINDCURRENT = (
    "shi,myzako_6DOF_34_3layers.shi\r\noev,d2b_inl.inv\r\n \r\nalg,DDSHIP_scenario1.inv\r\n"
    "ini,schelde.coordinate-systems.v30.xml\r\nkan,ECA_TGD_Duplex.inv\r\necdis,default\r\n"
    "rad,ECATGDDuplex.cnt\r\ndata,..\\win\\SW5.wind.v30.xml\r\n"
    "data,..\\bod\\Duplex_005.sea-floor.v30.xml\r\n"
    "data,..\\sne\\Duplex_005_-01h00HWstat_HwPros20190324_1704_3Dt.current.v30.xml\r\n"
    "data,..\\tide\\Duplex_005_-01h00HWstat_HwPros20190324_1704_2Dt.tide.v30.xml\r\n"
    "**col,ECA_TGD_Duplex_col.inv\r\npos,DDShip_scenario1.xml\r\nsle,none.inv"
)


@pytest.fixture
def tra(tmp_path, monkeypatch):
    """
    FH's exercise folder under a temporary SIMEXE_REPO_FOLDER.
    """

    folder = tmp_path / EXERCISE_SUBDIR
    folder.mkdir(parents=True)
    monkeypatch.setattr(fh_sim_bridge, "simexe_path", str(tmp_path))
    return folder


@pytest.mark.parametrize("ship", list(SHIP_FILES))
@pytest.mark.parametrize("scenario", list(FH_SCENARIOS))
def test_exercise_is_generated_from_the_scenario(tra, tmp_path, ship, scenario):
    """
    DDShip_<ship>_scenario_<scenario>.tab in the exercise folder, with the ship's
    shi/oev lines and the wind/current lines active as the scenario says; the
    tide line always stays active.
    """

    part, shi, oev = SHIP_FILES[ship]
    bridge = FhSimBridge(ship_model=ship, fh_scenario=scenario, output_path=str(tmp_path / "out"))
    try:
        path = Path(bridge.exercise_path)
        assert path.parent == tra and path.name == f"DDShip_{part}_scenario_{scenario}.tab"
        lines = path.read_bytes().decode("ascii").split("\r\n")
        assert lines[:2] == [f"shi,{shi}", f"oev,{oev}"]
        wind, current = FH_SCENARIOS[scenario]
        assert (bridge.simulates_wind, bridge.simulates_current) == (wind, current)
        assert any(l == ("" if wind else "**") + "data,..\\win\\SW5.wind.v30.xml" for l in lines)
        assert any(l.startswith(("" if current else "**") + "data,..\\sne\\") for l in lines)
        assert any(l.startswith("data,..\\tide\\") for l in lines)
        assert bridge.fh_scenario == scenario and not bridge.random_wind
    finally:
        bridge.dispose()


def test_generated_exercise_equals_the_fh_file(tra, tmp_path):
    """
    The Myzako default windcurrent exercise is byte-identical to FH's own file.
    """

    bridge = FhSimBridge(ship_model=ShipModel.MYZAKO_DEFAULT, fh_scenario="windcurrent",
                         output_path=str(tmp_path / "out"))
    assert Path(bridge.exercise_path).read_bytes() == MYZAKO_DEFAULT_WINDCURRENT.encode("ascii")
    bridge.dispose()


def test_existing_exercise_is_overwritten(tra, tmp_path):
    """
    A file of the same name is replaced by the generated exercise.
    """

    stale = tra / "DDShip_myzako_37_scenario_nowindnocurrent.tab"
    stale.write_text("data,..\\win\\SW5.wind.v30.xml")
    bridge = FhSimBridge(ship_model=ShipModel.MYZAKO_37, fh_scenario="nowindnocurrent",
                         output_path=str(tmp_path / "out"))
    assert Path(bridge.exercise_path) == stale and not bridge.simulates_wind
    assert stale.read_text().startswith("shi,myzako_6DOF_37.shi")
    bridge.dispose()


def test_missing_exercise_folder_fails_at_construction(tmp_path, monkeypatch):
    """
    Without FH's exercise folder the bridge refuses to be built.
    """

    monkeypatch.setattr(fh_sim_bridge, "simexe_path", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="SIMEXE_REPO_FOLDER"):
        FhSimBridge(ship_model=ShipModel.MYZAKO_37, output_path=str(tmp_path / "out"))


def test_unknown_scenario_and_unsupported_ship_are_refused(tra, tmp_path):
    """
    Only FH_SCENARIOS; model-scale ships have no FH exercise.
    """

    with pytest.raises(ValueError, match="Unknown FH scenario"):
        FhSimBridge(ship_model=ShipModel.MYZAKO_37, fh_scenario="DDShip_scenario3_windcurrent",
                    output_path=str(tmp_path / "out"))
    with pytest.raises(ValueError, match="model-scale"):
        FhSimBridge(ship_model=ShipModel.B01, output_path=str(tmp_path / "out"))


def test_random_wind_needs_a_scenario_with_wind(tra, tmp_path):
    """
    No wind line, no wind field to randomize.
    """

    with pytest.raises(ValueError, match="random_wind"):
        FhSimBridge(ship_model=ShipModel.MYZAKO_37, fh_scenario="nowindnocurrent", random_wind=True,
                    output_path=str(tmp_path / "out"))
    FhSimBridge(ship_model=ShipModel.MYZAKO_37, fh_scenario="windnocurrent", random_wind=True,
                output_path=str(tmp_path / "out")).dispose()


def test_explicit_exercise_path_is_loaded_as_it_is(tra, tmp_path):
    """
    exercise_path: no file is generated; wind/current come from its active lines.
    """

    custom = tmp_path / "custom.tab"
    custom.write_text("shi,x.shi\n**data,..\\win\\SW5.wind.v30.xml\ndata,..\\sne\\a.current.v30.xml\n")
    bridge = FhSimBridge(ship_model=ShipModel.TRIPOLI_38, exercise_path=str(custom),
                         output_path=str(tmp_path / "out"))
    assert bridge.exercise_path == str(custom) and bridge.fh_scenario is None
    assert (bridge.simulates_wind, bridge.simulates_current) == (False, True)
    assert list(tra.iterdir()) == []
    bridge.dispose()
    with pytest.raises(FileNotFoundError):
        FhSimBridge(ship_model=ShipModel.MYZAKO_37, exercise_path=str(tmp_path / "missing.tab"),
                    output_path=str(tmp_path / "out"))


def test_wind_draw_matches_the_generator_distribution():
    """
    Rotation in [0, 360), Scale in [0, WIND_SCALE_MAX]; reproducible with a seed.
    """

    draws = [draw_wind_field_transform(np.random.default_rng(7)) for _ in range(2)]
    assert draws[0] == draws[1]
    rng = np.random.default_rng(0)
    rot, scale = np.array([draw_wind_field_transform(rng) for _ in range(2000)]).T
    assert rot.min() >= 0.0 and rot.max() < 360.0
    assert scale.min() >= 0.0 and scale.max() <= WIND_SCALE_MAX


class _FakeMathModel:
    """
    FH math model stand-in: wind = Scale * BASE_SPEED (ship at rest, so
    apparent = true). As measured on FH (diagnose_fh_rewind_wind): a transform
    is applied, and WindState updated, only at the 1 Hz environment update
    (t = k + UPDATE_OFFSET, k >= 1); a rewind returns to t = 0, discards a
    transform not applied yet and keeps the applied one.
    """

    BASE_SPEED = 1.1
    UPDATE_OFFSET = 0.1

    def __init__(self, ignore_after_rewind: bool):
        """
        ignore_after_rewind: transforms set after a rewind are never applied.
        """

        self.ignore_after_rewind = ignore_after_rewind
        self.time = 0.0
        self.pending = None          # transform set, not applied yet
        self.active = (0.0, 1.0)     # applied transform
        self.shown = (0.0, 1.0)      # transform WindState reports
        self.init_transform = None
        self.rewound = False
        self.updates_enabled = True  # False: WindState never updates
        self.requested = SimpleNamespace(Rotation=0.0, Scale=1.0, Offset=0.0)
        control = SimpleNamespace(getFieldTransform=lambda: SimpleNamespace(**vars(self.requested)),
                                  setFieldTransform=self._set_transform)
        self._env = SimpleNamespace(getWindFieldControl=lambda: control)
        self.ship = SimpleNamespace(getWindState=self._wind_state,
                                    getShipVelocityOverGround=lambda: SimpleNamespace(x=0.0, y=0.0))

    def _wind_state(self):
        """
        WindState of the shown transform.
        """

        return SimpleNamespace(Speed=self.shown[1] * self.BASE_SPEED, Direction=(90.0 - self.shown[0]) % 360)

    def _set_transform(self, t):
        """
        setFieldTransform: pending until the next environment update.
        """

        self.requested = t
        if not (self.rewound and self.ignore_after_rewind):
            self.pending = (t.Rotation, t.Scale)

    def getEnvironmentInterface(self):
        """
        Environment interface with the wind field control.
        """

        return self._env

    def getSimInterface(self):
        """
        Sim interface with the simulation time.
        """

        return SimpleNamespace(getSimulationTime=lambda: self.time)

    def simulateSeconds(self, dt):
        """
        Advance time; at an environment update apply the pending transform.
        """

        before, self.time = self.time, self.time + dt
        n_before, n_after = (np.floor(t - self.UPDATE_OFFSET + 1e-9) for t in (before, self.time))
        if self.updates_enabled and n_after > n_before and n_after >= 1:
            if self.pending is not None:
                self.active, self.pending = self.pending, None
            self.shown = self.active

    def SimulateRewindTo(self, t):
        """
        Back to t = 0 (as FH does for t = 0.25); the pending transform is discarded.
        """

        self.time = 0.0
        self.pending = None
        self.shown = self.active
        self.rewound = True


def _bridge(tmp_path, monkeypatch, ignore_after_rewind=False, real_dispose=False):
    """
    FhSimBridge(random_wind=True) whose initialization creates a _FakeMathModel
    (a new one per initialization; `fake` is the first). real_dispose keeps the
    bridge's own _dispose_math_model (it logs the fake's missing Terminate/Dispose).
    """

    folder = tmp_path / EXERCISE_SUBDIR
    folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(fh_sim_bridge, "simexe_path", str(tmp_path))
    bridge = FhSimBridge(ship_model=ShipModel.MYZAKO_37, fh_scenario="windcurrent", random_wind=True,
                         output_path=str(tmp_path / "out"))
    fakes = [_FakeMathModel(ignore_after_rewind)]

    def init(**_kwargs):
        """
        Stand-in for _initialize_math_model (transform before the first simulateSeconds).
        """

        if fakes[-1].init_transform is not None:
            fakes.append(_FakeMathModel(ignore_after_rewind))
        fake = fakes[-1]
        bridge._math_model, bridge._ship_interface = fake, fake.ship
        bridge.math_model_initialized, bridge.initialize_math_model = True, False
        if bridge.initial_wind_field_transform is not None:
            bridge._apply_wind_field_transform(*bridge.initial_wind_field_transform)
        fake.init_transform = fake.pending
        fake.simulateSeconds(0.125)

    monkeypatch.setattr(bridge, "_initialize_math_model", init)
    if not real_dispose:
        monkeypatch.setattr(bridge, "_dispose_math_model", lambda: None)
    return bridge, fakes[0]


def test_every_episode_gets_its_own_wind(tmp_path, monkeypatch):
    """
    Initialization and every rewind apply a new draw, which holds after the warm-up.
    """

    bridge, fake = _bridge(tmp_path, monkeypatch)
    rng, ref = np.random.default_rng(3), np.random.default_rng(3)
    for _ in range(3):
        bridge.reset(wind_rng=rng)
        rot, scale = draw_wind_field_transform(ref)
        assert bridge.episode_wind_field_transform == (rot, scale, 0.0)
        assert fake.active == fake.shown == (rot, scale)
    assert bridge._rewind_wind_verified
    bridge.dispose()


def test_rewind_warm_up_reaches_the_environment_update(tmp_path, monkeypatch):
    """
    A 1.0 s warm-up after a rewind ends before FH's first environment update, so
    the probe sees the previous transform; REWIND_WIND_WARMUP_TIME must pass it.
    """

    monkeypatch.setattr(FhSimBridge, "REWIND_WIND_WARMUP_TIME", 1.0)
    bridge, _ = _bridge(tmp_path, monkeypatch)
    rng = np.random.default_rng(3)
    bridge.reset(wind_rng=rng)
    with pytest.raises(RuntimeError, match="ignores a wind-field transform"):
        bridge.reset(wind_rng=rng)
    bridge.dispose()


def test_ignored_transform_after_rewind_is_detected(tmp_path, monkeypatch):
    """
    If FH ignores transforms set after SimulateRewindTo, the first rewind raises.
    """

    bridge, _ = _bridge(tmp_path, monkeypatch, ignore_after_rewind=True)
    rng = np.random.default_rng(1)
    bridge.reset(wind_rng=rng)
    with pytest.raises(RuntimeError, match="ignores a wind-field transform"):
        bridge.reset(wind_rng=rng)
    bridge.dispose()


def test_random_wind_needs_an_rng(tra, tmp_path):
    """
    reset() without wind_rng is refused with random_wind.
    """

    bridge = FhSimBridge(ship_model=ShipModel.MYZAKO_37, fh_scenario="windcurrent", random_wind=True,
                         output_path=str(tmp_path / "out"))
    with pytest.raises(ValueError, match="wind_rng"):
        bridge.reset()
    bridge.dispose()


class _FakeShipInterface:
    """
    FH ship interface stand-in: heading 90 deg (north), wind 5 m/s from 30 deg
    to starboard, sailing 2 m/s through water with a 0.5 m/s current to port.
    """

    @staticmethod
    def getShipHeading():
        """
        Heading [deg], math convention.
        """

        return 90.0

    @staticmethod
    def getWindState():
        """
        Apparent wind.
        """

        return SimpleNamespace(Speed=5.0, Direction=30.0)

    @staticmethod
    def getShipVelocityOverGround():
        """
        Body-frame velocity over ground (sway port positive).
        """

        return SimpleNamespace(x=2.0, y=0.5)

    @staticmethod
    def getShipVelocityThroughWater():
        """
        Body-frame velocity through water.
        """

        return SimpleNamespace(x=2.0, y=0.0)

    @staticmethod
    def getShipPosition():
        """
        World position [m], away from the configured start.
        """

        return SimpleNamespace(x=2250.0, y=-40.0)

    @staticmethod
    def getShipYawRate():
        """
        Yaw rate [deg/s], counter-clockwise positive.
        """

        return 0.5


class _FakeEnvBridge:
    """
    Bridge stand-in for PySimEnv: records reset() keyword arguments.
    """

    ship_model = ShipModel.MYZAKO_37

    def __init__(self, simulates_wind=True, simulates_current=True, random_wind=True):
        """
        No math model; the ship interface is _FakeShipInterface.
        """

        self.simulates_wind, self.simulates_current, self.random_wind = simulates_wind, simulates_current, random_wind
        self.initial_vessel_state = None
        self.ship_interface = _FakeShipInterface()
        self.resets = []

    def reset(self, **kwargs):
        """
        Record the call.
        """

        self.resets.append(kwargs)

    def dispose(self):
        """
        Nothing to release.
        """


FH_RANDOM = WindCurrentSpec(observe_wind="actual", observe_current="actual", wind="random", current="exercise",
                            fh_scenario="windcurrent")


def test_fh_observed_wind_current_in_the_dataset_convention():
    """
    Wind from 30 deg starboard; current 0.5 m/s to port (negative to starboard).
    """

    from fw.dynamics.fh_tabular_model import FhTabularModel
    from fw.ships.ship_factory import create_ship

    model = FhTabularModel(create_ship(ShipModel.MYZAKO_37).specifications, _FakeEnvBridge())
    np.testing.assert_allclose(model.observed_wind_current(None),
                               [5.0 * np.cos(np.radians(30.0)), 2.5, 0.0, -0.5], atol=1e-9)


def test_env_reset_draws_the_wind_from_its_rng_and_observes_fh():
    """
    PySimEnv passes its RNG to the bridge and appends FH's normalized wind/current.
    """

    from fw.dynamics.dynamics_model import Model
    from fw.environments.py_sim_env import PySimEnv
    from fw.environments.wind_current_obs import normalize_wind_current

    bridge = _FakeEnvBridge()
    env = PySimEnv(dynamics_model=Model.FH_TABULAR, ship_model=ShipModel.MYZAKO_37, fh_bridge=bridge,
                   wind_current=FH_RANDOM)
    obs, _ = env.reset(seed=0)
    assert bridge.resets == [{"wind_rng": env._rng}]
    np.testing.assert_allclose(obs[-4:], normalize_wind_current([5.0 * np.cos(np.radians(30.0)), 2.5, 0.0, -0.5]),
                               atol=1e-6)


def test_env_reset_starts_from_fh_state():
    """
    After reset() the env state, positions for the first step's reward and the
    observed velocities are FH's state after its reset, not the configured start.
    """

    from fw.dynamics.dynamics_model import Model
    from fw.environments.py_sim_env import PySimEnv, YAW_RATE_OBS_SCALES

    env = PySimEnv(dynamics_model=Model.FH_TABULAR, ship_model=ShipModel.MYZAKO_37, fh_bridge=_FakeEnvBridge(),
                   wind_current=FH_RANDOM)
    obs, _ = env.reset(seed=0)
    s = env.phys_sim.state
    assert (s.x, s.y, s.u, s.v) == (2250.0, -40.0, 2.0, 0.5)
    assert s.heading == pytest.approx(np.pi / 2)
    assert s.r == pytest.approx(np.radians(0.5))
    np.testing.assert_array_equal(env.ship_pos, np.array([2250.0, -40.0], dtype=np.float32))
    np.testing.assert_array_equal(env.previous_ship_pos, env.ship_pos)
    spec = env.ship.specifications
    np.testing.assert_allclose(obs[:3], [2.0 / env._surge_cap(), 0.5 / spec.sway_limits[1],
                                         np.radians(0.5) / YAW_RATE_OBS_SCALES[Model.FH_TABULAR]], rtol=1e-6)


def test_fh_observation_is_zero_for_what_the_exercise_lacks():
    """
    observe "actual" gives exactly 0 for a quantity the exercise does not have
    (FH's WindState would still report a wind), and the observation follows
    the spec's layout; without random_wind reset() gets no wind_rng.
    """

    from fw.dynamics.dynamics_model import Model
    from fw.environments.py_sim_env import PySimEnv
    from fw.environments.wind_current_obs import normalize_wind_current

    spec = WindCurrentSpec(observe_wind="actual", observe_current="actual", wind="none", current="exercise",
                           fh_scenario="nowindnocurrent")
    bridge = _FakeEnvBridge(simulates_wind=False, simulates_current=True, random_wind=False)
    env = PySimEnv(dynamics_model=Model.FH_TABULAR, ship_model=ShipModel.MYZAKO_37, fh_bridge=bridge,
                   wind_current=spec)
    obs, _ = env.reset(seed=0)
    assert bridge.resets == [{}]
    np.testing.assert_allclose(obs[-4:], normalize_wind_current([0.0, 0.0, 0.0, -0.5]), atol=1e-6)
    assert obs[-4] == 0.0 and obs[-3] == 0.0

    current_only = WindCurrentSpec(observe_wind="off", observe_current="actual", wind="exercise",
                                   current="exercise", fh_scenario="windcurrent")
    env = PySimEnv(dynamics_model=Model.FH_TABULAR, ship_model=ShipModel.MYZAKO_37,
                   fh_bridge=_FakeEnvBridge(random_wind=False), wind_current=current_only)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (15,)
    np.testing.assert_allclose(obs[-2:], normalize_wind_current([0.0, 0.0, 0.0, -0.5])[2:], atol=1e-6)


def test_engine_without_wind_current_attributes_is_refused():
    """
    Fail fast: an FH engine must report simulates_wind, simulates_current and random_wind.
    """

    from fw.dynamics.fh_tabular_model import FhTabularModel
    from fw.ships.ship_factory import create_ship

    engine = SimpleNamespace(ship_model=ShipModel.MYZAKO_37, simulates_wind=False)
    with pytest.raises(ValueError, match=r"does not report \['simulates_current', 'random_wind'\]"):
        FhTabularModel(create_ship(ShipModel.MYZAKO_37).specifications, engine)


@pytest.mark.parametrize("wind, random_wind, match", [
    ("exercise", True, "its engine randomizes the wind"),
    ("random", False, "its engine does not randomize the wind"),
])
def test_directly_built_fh_env_must_match_the_engine_wind(wind, random_wind, match):
    """
    wind='random' exactly when the engine randomizes the wind, also for a directly built PySimEnv.
    """

    from fw.dynamics.dynamics_model import Model
    from fw.environments.py_sim_env import PySimEnv

    spec = WindCurrentSpec(observe_wind="actual", observe_current="actual", wind=wind, current="exercise",
                           fh_scenario="windcurrent")
    with pytest.raises(ValueError, match=match):
        PySimEnv(dynamics_model=Model.FH_TABULAR, ship_model=ShipModel.MYZAKO_37,
                 fh_bridge=_FakeEnvBridge(random_wind=random_wind), wind_current=spec)


@pytest.mark.parametrize("scenario", list(FH_SCENARIOS))
def test_sim_sync_bridge_declares_its_running_scenario(monkeypatch, scenario):
    """
    SimSyncBridge reports wind/current from the declared scenario, never
    randomizes, and reset() takes (and ignores) a wind_rng.
    """

    from fw.simulators.sync_sim_bridge import SimSyncBridge

    bridge = SimSyncBridge(ship_model=ShipModel.MYZAKO_37, fh_scenario=scenario)
    assert (bridge.simulates_wind, bridge.simulates_current) == FH_SCENARIOS[scenario]
    assert bridge.random_wind is False and bridge.episode_wind_field_transform is None
    connects = []
    monkeypatch.setattr(bridge, "_connect", lambda: connects.append(True))
    bridge.reset(wind_rng=np.random.default_rng(0))
    assert connects == [True]
    with pytest.raises(ValueError, match="Unknown FH scenario"):
        SimSyncBridge(ship_model=ShipModel.MYZAKO_37, fh_scenario="scenario3")


def test_fh_sim_sync_environment_passes_the_scenario(monkeypatch):
    """
    FhSimSyncEnvironment builds its SimSyncBridge with fh_scenario from wind_current.
    """

    from fw.dynamics.dynamics_model import Model
    from fw.configuration import env_factory

    created = []

    class _RecordingBridge(_FakeEnvBridge):
        """
        Records the SimSyncBridge keyword arguments.
        """

        def __init__(self, **kwargs):
            """
            Record kwargs; wind/current from the declared scenario.
            """

            wind, current = FH_SCENARIOS[kwargs["fh_scenario"]]
            super().__init__(simulates_wind=wind, simulates_current=current, random_wind=False)
            created.append(kwargs)

    monkeypatch.setattr(env_factory, "SimSyncBridge", _RecordingBridge)
    from fw.configuration.config import get_config_parameters

    for scenario in ("windcurrent", "nowindnocurrent"):
        wind_current = {"observe_wind": "actual", "observe_current": "actual", "wind": "exercise",
                        "current": "exercise", "fh_scenario": scenario}
        config = dict(get_config_parameters(), env_type=["FhSimSyncEnv"], dynamics_model=Model.FH_TABULAR,
                      ship_model=ShipModel.MYZAKO_37, wind_current=wind_current)
        env_factory.FhSimSyncEnvironment("FhSimSyncEnv", env_factory.build_fhsimsync_config(config))
        assert created[-1]["fh_scenario"] == scenario


def test_non_finite_rewind_probe_fails(tmp_path, monkeypatch):
    """
    A NaN true-wind measurement does not pass the rewind check.
    """

    bridge, _ = _bridge(tmp_path, monkeypatch)
    rng = np.random.default_rng(1)
    bridge.reset(wind_rng=rng)
    monkeypatch.setattr(fh_sim_bridge, "fh_true_wind_speed", lambda _si: float("nan"))
    with pytest.raises(RuntimeError, match="ignores a wind-field transform"):
        bridge.reset(wind_rng=rng)
    bridge.dispose()


def test_user_set_initial_transform_is_refused_with_random_wind(tmp_path, monkeypatch):
    """
    reset() draws the wind itself: a caller's initial_wind_field_transform is an error.
    """

    bridge, _ = _bridge(tmp_path, monkeypatch)
    bridge.initial_wind_field_transform = (90.0, 2.0, 0.0)
    with pytest.raises(ValueError, match="initial_wind_field_transform"):
        bridge.reset(wind_rng=np.random.default_rng(0))
    bridge.dispose()


def test_reinitialization_after_dispose_draws_again(tmp_path, monkeypatch):
    """
    After dispose(), reset() re-initializes with a new draw (its own transform is not refused).
    """

    bridge, _ = _bridge(tmp_path, monkeypatch, real_dispose=True)
    rng = np.random.default_rng(5)
    bridge.reset(wind_rng=rng)
    bridge.reset(wind_rng=rng)                  # rewind
    first = bridge.initial_wind_field_transform
    bridge._dispose_math_model()
    bridge.reset(wind_rng=rng)                  # re-initialization
    assert bridge.initial_wind_field_transform != first
    assert bridge.episode_wind_field_transform == bridge.initial_wind_field_transform
    bridge.dispose()


def test_failed_initial_warm_up_disposes_the_model(tmp_path, monkeypatch):
    """
    A wind warm-up failure at initialization disposes the model, so the next reset() re-initializes.
    """

    bridge, fake = _bridge(tmp_path, monkeypatch, real_dispose=True)
    fake.updates_enabled = False                # WindState never shows the transform
    with pytest.raises(RuntimeError, match="WindState unchanged"):
        bridge.reset(wind_rng=np.random.default_rng(0))
    assert bridge.initialize_math_model and not bridge.math_model_initialized
    bridge.dispose()


def test_read_state_in_framework_conventions():
    """
    FhTabularModel.read_state: position, heading in rad (math convention), body velocities, yaw rate in rad/s.
    """

    from fw.dynamics.fh_tabular_model import FhTabularModel
    from fw.ships.ship_factory import create_ship

    model = FhTabularModel(create_ship(ShipModel.MYZAKO_37).specifications, _FakeEnvBridge())
    np.testing.assert_allclose(model.read_state(), [2250.0, -40.0, np.pi / 2, 2.0, 0.5, np.radians(0.5)])


# The DDShip_Tripoli_scenario_<scenario>.tab exercises from FH (CRLF, no final newline). Besides the
# template they only have a disabled old oev line, which the generated exercise leaves out.
_TRIPOLI_FH_OLD_OEV = "**oev,d2b_inl.inv"


def _tripoli_fh_exercise(wind: str, current: str) -> str:
    """
    FH's Tripoli exercise with the given wind and current line prefixes ("" or "**").
    """

    return "\r\n".join((
        "shi,deseo_5layers_38.shi", _TRIPOLI_FH_OLD_OEV, "oev,Norrbin_0.5T.inv", " ",
        "alg,DDSHIP_scenario1.inv", "ini,schelde.coordinate-systems.v30.xml", "kan,ECA_TGD_Duplex.inv",
        "ecdis,default", "rad,ECATGDDuplex.cnt",
        wind + "data,..\\win\\SW5.wind.v30.xml",
        "data,..\\bod\\Duplex_005.sea-floor.v30.xml",
        current + "data,..\\sne\\Duplex_005_-01h00HWstat_HwPros20190324_1704_3Dt.current.v30.xml",
        "data,..\\tide\\Duplex_005_-01h00HWstat_HwPros20190324_1704_2Dt.tide.v30.xml",
        "**col,ECA_TGD_Duplex_col.inv", "pos,DDShip_scenario1.xml", "sle,none.inv"))


@pytest.mark.parametrize("scenario, fh_file", [
    ("windcurrent", _tripoli_fh_exercise("", "")),
    ("nowindnocurrent", _tripoli_fh_exercise("**", "**")),
])
def test_generated_tripoli_38_exercise_equals_the_fh_file(tra, tmp_path, scenario, fh_file):
    """
    The generated TRIPOLI_38 exercise equals FH's Tripoli exercise without its disabled old oev line.
    """

    lines = fh_file.split("\r\n")
    assert lines.count(_TRIPOLI_FH_OLD_OEV) == 1
    lines.remove(_TRIPOLI_FH_OLD_OEV)
    bridge = FhSimBridge(ship_model=ShipModel.TRIPOLI_38, fh_scenario=scenario, output_path=str(tmp_path / "out"))
    assert Path(bridge.exercise_path).read_bytes() == "\r\n".join(lines).encode("ascii")
    assert exercise_wind_current(bridge.exercise_path) == FH_SCENARIOS[scenario]
    bridge.dispose()


def test_tripoli_in_fh_uses_the_2_5m_ship_and_warns_once(tra, tmp_path, monkeypatch, caplog):
    """
    ShipModel.TRIPOLI stays allowed in FH (deseo_5layers_25.shi), with one warning
    per process that the surrogates' Tripoli is TRIPOLI_38.
    """

    monkeypatch.setattr(fh_sim_bridge, "_WARNED_SHIPS", set())
    with caplog.at_level(logging.WARNING, logger=fh_sim_bridge.__name__):
        for _ in range(2):
            bridge = FhSimBridge(ship_model=ShipModel.TRIPOLI, fh_scenario="windcurrent",
                                 output_path=str(tmp_path / "out"))
            assert Path(bridge.exercise_path).read_bytes().startswith(b"shi,deseo_5layers_25.shi\r\n")
            bridge.dispose()
    assert sum("TRIPOLI_38" in r.getMessage() for r in caplog.records) == 1


def test_identical_exercise_is_not_rewritten(tra, tmp_path):
    """
    An exercise that is already identical is left untouched (no rewrite while FH may read it).
    """

    first = FhSimBridge(ship_model=ShipModel.MYZAKO_37, fh_scenario="windcurrent", output_path=str(tmp_path / "out"))
    path = Path(first.exercise_path)
    stamp = path.stat().st_mtime_ns
    os.utime(path, ns=(stamp - 10**9, stamp - 10**9))
    FhSimBridge(ship_model=ShipModel.MYZAKO_37, fh_scenario="windcurrent", output_path=str(tmp_path / "out")).dispose()
    assert path.stat().st_mtime_ns == stamp - 10**9
    assert not list(tra.glob("*.tmp"))
    first.dispose()


def test_failed_exercise_write_leaves_no_temp_file(tra, monkeypatch):
    """
    If the swap fails (e.g. FH holds the file on Windows), the error propagates
    and no temporary file stays in the exercise folder.
    """

    from fw.simulators import fh_exercise

    def refuse(*_args):
        """
        os.replace stand-in that fails like a locked target.
        """

        raise PermissionError("locked")

    monkeypatch.setattr(fh_exercise.os, "replace", refuse)
    with pytest.raises(PermissionError):
        fh_exercise.write_exercise(ShipModel.MYZAKO_37, "windcurrent", tra)
    assert list(tra.iterdir()) == []
