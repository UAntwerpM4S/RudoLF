"""
RosSyncBridge, RosSyncModel, Model.ROS_SYNC in PySimTowingTankEnv, FhRosSyncEnv and
the FH-database towing-tank geometry. No .NET: ManagedRosSync and the RosSync server
are replaced by fakes that follow their IL (message order, control creation from
sensor names, engage flag, server-side sign and unit mapping, .NET tick timestamps).
The fake tank lives in the towing-tank database frame; FH's ship interface is that
frame mirrored in y (as the FastTime server log shows), which the server maps back.
"""

import math
import re
import threading
import time
import logging

import numpy as np
import pytest

from fw.ships.ship_factory import ShipModel, create_ship
from fw.dynamics.dynamics_model import Model
from fw.dynamics.ros_sync_model import (
    RosSyncModel, ros_sync_model_kwargs, ros_to_env_pose, ros_to_env_velocity,
)
from fw.simulators import ros_sync_bridge
from fw.simulators.ros_sync_bridge import (
    RosSyncBridge, ros_sync_bridge_kwargs, ship_fixed_velocity, TICKS_PER_SECOND,
)
from fw.common.default_positions import TOWING_TANK_SHIP_POS, TOWING_TANK_TARGET_POS

_TANK_FILES = dict(overall_contour="env_towing_tank.csv", depth_contour="env_towing_tank_depth.csv",
                   trajectory="trajectory_checkpoints_towing_tank.csv")
_ROS_CONFIG = {"rudder_sign": 1.0, "tank_max_rpm": 1650.0}
_TICK = 0.025                               # FastTime RosSync server rate (40 Hz)
_BASE_TICKS = 638_481_438_600_000_000       # .NET UtcTicks of a 2024 date, as the server's dummyDate


# ---- RosSync server mapping, as disassembled from RealTimeSimulatorInterface ----

def _server_position(fh_x, fh_y, fh_heading_deg, fh_u, fh_v, fh_r_deg):
    """
    PositionDto pose/velocity fields for an FH ship-interface state (model scale,
    scaleFactor 1): BehavioursSimulatorInterface.getPositionFromSimulatorShipInterface.

    Returns:
        (X, Y, Psi [deg], DX, DY earth-fixed, DPsi [deg/s]).
    """

    heading = fh_heading_deg
    if abs(heading) > 180.0:
        heading -= 2 * math.copysign(1.0, heading) * 180.0
    psi = -heading
    psi_rad = math.radians(psi)
    u, v = fh_u, -fh_v
    dx = u * math.cos(psi_rad) - v * math.sin(psi_rad)
    dy = u * math.sin(psi_rad) + v * math.cos(psi_rad)
    return fh_x, -fh_y, psi, dx, dy, -fh_r_deg


def _fh_interface_state(x, y, heading_deg, u, v, r_deg):
    """
    FH ship-interface state for a database-frame state: mirrored in y.
    """

    return x, -y, -heading_deg, u, -v, -r_deg


@pytest.mark.parametrize("heading_deg", [0.0, 30.0, 135.0, -100.0])
def test_conversions_recover_the_database_frame_state(heading_deg):
    """
    Server mapping, the client's ship-fixed rotation and ros_to_env_pose /
    ros_to_env_velocity give the database-frame state: heading 0 = +x CCW, v port
    positive, r CCW positive. The exercise start (20, 6, 30 deg) arrives as such.
    """

    truth = (20.0, 6.0, heading_deg, 0.7, 0.05, 1.5)
    x_r, y_r, psi, dx, dy, dpsi = _server_position(*_fh_interface_state(*truth))
    if heading_deg == 30.0:
        assert (x_r, y_r, psi) == pytest.approx((20.0, 6.0, 30.0))
    x, y, heading = ros_to_env_pose(x_r, y_r, psi)
    u, v, r = ros_to_env_velocity(*ship_fixed_velocity(dx, dy, psi), dpsi)
    assert (x, y) == pytest.approx(truth[:2])
    assert math.degrees(heading) == pytest.approx(((heading_deg + 180.0) % 360.0) - 180.0)
    assert (u, v, math.degrees(r)) == pytest.approx(truth[3:])


# ---- Fakes for ManagedRosSync and the RosSync server -----------------------------

class _ControlList(list):
    """
    List with .NET's Count.
    """

    @property
    def Count(self):
        """
        Number of elements.
        """

        return len(self)


class _FakePosition:
    """
    PositionDto stand-in.
    """

    def __init__(self, ticks, x, y, psi, dx, dy, dpsi, rudder_sensors, propeller_sensors):
        """
        Store the message fields.
        """

        self.X, self.Y, self.Psi, self.DX, self.DY, self.DPsi = x, y, psi, dx, dy, dpsi
        self.MeasurementTimestamp = type("DateTimeOffset", (), {"UtcTicks": ticks})()
        self.RudderSensors, self.PropellerSensors = rudder_sensors, propeller_sensors


class _FakeControl:
    """
    RosRudderControl / RosPropellerControl: commands go into the ship's shared
    control action under the name without suffix; actuals read the sensor with it.
    """

    def __init__(self, ship, name, sensor_key, kind):
        """
        Store the owning ship, the command name and the sensor key.
        """

        self._ship, self._name, self._sensor_key, self._kind = ship, name, sensor_key, kind

    def setDesiredAngle(self, angle):
        """
        Rudder command [deg].
        """

        self._ship.control_action["Rudders"][self._name] = float(angle)

    def setDesiredRPS(self, value):
        """
        Propeller command (fraction of max).
        """

        self._ship.control_action["Propellers"][self._name] = float(value)

    def getActualAngle(self):
        """
        Rudder sensor value.
        """

        return self._ship.position.RudderSensors[self._sensor_key]

    def getActualRPS(self):
        """
        Propeller sensor value.
        """

        return self._ship.position.PropellerSensors[self._sensor_key]


class _FakeOwnShip:
    """
    RosOwnShip: starts engaged; creates controls from sensor names matching
    ^PREFIX[^_]+SUFFIX$ while processing a message (UpdateControls).
    """

    def __init__(self):
        """
        Default suffixes as in ManagedRosSync.
        """

        self.rudder_suffix, self.propeller_suffix = "_ANGLE", "_RPM"
        self.engaged = True
        self.control_action = {"Rudders": {}, "Propellers": {}}
        self.rudders, self.propellers = _ControlList(), _ControlList()
        self.position = None

    def update_position(self, position):
        """
        Store the message and create controls for newly matching sensor names.
        """

        self.position = position
        for sensors, prefix, suffix, controls, kind in (
                (position.RudderSensors, "RUDDER_", self.rudder_suffix, self.rudders, "rudder"),
                (position.PropellerSensors, "PROPELLER_", self.propeller_suffix, self.propellers, "propeller")):
            for key in sensors:
                if re.match(f"^{re.escape(prefix)}[^_]+{re.escape(suffix)}$", key):
                    name = key[:len(key) - len(suffix)]
                    if not any(c._name == name for c in controls):
                        controls.append(_FakeControl(self, name, key, kind))

    def control_action_dto(self):
        """
        Copy of the control action; inactive when not engaged.
        """

        return (self.engaged, dict(self.control_action["Rudders"]), dict(self.control_action["Propellers"]))

    def setEngage(self, engage):
        """
        Set the engaged flag.
        """

        self.engaged = bool(engage)
        return True

    def getRudderControls(self):
        """
        Copy of the rudder controls.
        """

        return _ControlList(self.rudders)

    def getPropellerControls(self):
        """
        Copy of the propeller controls.
        """

        return _ControlList(self.propellers)


class _FakeState:
    """
    RosState: one mutable object; only OwnShipItf is public (OwnShip is internal).
    """

    def __init__(self, own_ship):
        """
        Store the own ship.
        """

        self.OwnShipItf = own_ship


class _FakeTankServer:
    """
    RosSync server over a simple database-frame kinematic model. Positive RosSync
    rudder turns the ship to port (so rudder_sign = +1). Without an active control
    action, or with ignore_client (a higher-priority behaviour has control), the
    ACS fallback holds rudder 0 and propeller 0.3.
    """

    TURN_RATE_PER_DEG = 0.2     # deg/s yaw rate per deg rudder
    SPEED_AT_FULL_RPS = 1.0     # m/s

    def __init__(self, x=30.0, y=0.0, heading_deg=0.0, rudder=0.0, propeller=0.3, sensor_suffix=""):
        """
        Initial FH-frame state and actuators (RosSync conventions).
        """

        self.x, self.y, self.heading, self.rudder, self.propeller = x, y, heading_deg, rudder, propeller
        self.u = self.SPEED_AT_FULL_RPS * propeller
        self.ticks = _BASE_TICKS
        self.suffix = sensor_suffix
        self.active_history = []
        self.time_jump_ticks = 0
        self.freeze = False
        self.ignore_client = False

    def apply(self, dto):
        """
        Apply the client's reply as the server does (only keys present, only if active).
        """

        active, rudders, propellers = dto
        self.active_history.append(active)
        if not active or self.ignore_client:
            self.rudder, self.propeller = 0.0, 0.3
            return
        self.rudder = rudders.get("RUDDER_1", self.rudder)
        self.propeller = propellers.get("PROPELLER_1", self.propeller)

    def next_message(self):
        """
        Advance one tick and return the PositionDto.
        """

        if not self.freeze:
            r = self.TURN_RATE_PER_DEG * self.rudder
            self.u = self.SPEED_AT_FULL_RPS * self.propeller
            self.heading += r * _TICK
            self.x += self.u * math.cos(math.radians(self.heading)) * _TICK
            self.y += self.u * math.sin(math.radians(self.heading)) * _TICK
            self.ticks += int(round(_TICK * TICKS_PER_SECOND)) + self.time_jump_ticks
            self.time_jump_ticks = 0
        else:
            r = 0.0
        x, y, psi, dx, dy, dpsi = _server_position(*_fh_interface_state(self.x, self.y, self.heading,
                                                                         self.u, 0.0, r))
        return _FakePosition(self.ticks, x, y, psi, dx, dy, dpsi,
                             {"RUDDER_1" + self.suffix: self.rudder},
                             {"PROPELLER_1" + self.suffix: self.propeller})


class _FakeSyncApp:
    """
    ManagedRosSync.SyncApp: per message UpdatePosition, then onRefresh, then the
    control-action reply (ProcessPosition order).
    """

    instances = []
    server_factory = _FakeTankServer
    max_messages = 200_000
    wall_per_message = 0.0002   # s, so the fake runs about 100x realtime

    def __init__(self):
        """
        New client with a new own ship.
        """

        self.onRefresh = _Event()
        self.own_ship = _FakeOwnShip()
        self.state = _FakeState(self.own_ship)
        self.server = _FakeSyncApp.server_factory()
        self.disposed = 0
        self.stop_after = None
        self._stop = threading.Event()
        _FakeSyncApp.instances.append(self)

    def SetSuffixes(self, propeller_suffix, rudder_suffix):
        """
        RosState.SetSuffixes(propeller, rudder).
        """

        self.own_ship.propeller_suffix, self.own_ship.rudder_suffix = propeller_suffix, rudder_suffix

    def Connect(self, host, port, local_host, local_port, start_thread):
        """
        Record the endpoint; always True like the real client.
        """

        self.endpoint = (host, port)
        return True

    def Start(self):
        """
        Send position messages from a thread.
        """

        def run():
            """
            Message loop.
            """

            for i in range(self.max_messages):
                if self._stop.is_set() or (self.stop_after is not None and i >= self.stop_after):
                    return
                self.own_ship.update_position(self.server.next_message())
                for handler in list(self.onRefresh.handlers):
                    handler(self, self.state)
                self.server.apply(self.own_ship.control_action_dto())
                time.sleep(self.wall_per_message)

        threading.Thread(target=run, daemon=True).start()

    def Dispose(self):
        """
        Stop sending and count the call.
        """

        self.disposed += 1
        self._stop.set()


class _Event:
    """
    .NET event stand-in supporting += and -=.
    """

    def __init__(self):
        """
        No handlers.
        """

        self.handlers = []

    def __iadd__(self, handler):
        """
        Subscribe a handler.
        """

        self.handlers.append(handler)
        return self

    def __isub__(self, handler):
        """
        Unsubscribe a handler.
        """

        self.handlers.remove(handler)
        return self


@pytest.fixture
def fake_net(monkeypatch):
    """
    Replace .NET loading and the reflection read of RosOwnShip._position.
    """

    _FakeSyncApp.instances = []
    _FakeSyncApp.server_factory = _FakeTankServer
    _FakeSyncApp.max_messages = 200_000
    _FakeSyncApp.wall_per_message = 0.0002
    monkeypatch.setattr(ros_sync_bridge, "_load_sync_app", lambda: None)
    monkeypatch.setattr(ros_sync_bridge, "_SyncApp", _FakeSyncApp)
    monkeypatch.setattr(RosSyncBridge, "_read_position", lambda self, state: state.OwnShipItf.position)
    return _FakeSyncApp


def _connected_bridge(**kwargs):
    """
    RosSyncBridge connected to the fake server.
    """

    bridge = RosSyncBridge(ShipModel.B01, **kwargs)
    bridge.reset()
    return bridge


# ---- RosSyncBridge ----------------------------------------------------------------

def test_bridge_connects_active_without_commands(fake_net):
    """
    Suffixes are set before Start (the controls come from the first message); after
    connecting the control action stays active but holds no commands (an inactive
    one ends a FastTime run without other behaviours); a second reset() does not
    reconnect.
    """

    bridge = _connected_bridge(remote_ip="10.0.0.2", remote_port=5001)
    app = fake_net.instances[0]
    assert app.endpoint == ("10.0.0.2", 5001)
    assert (app.own_ship.rudder_suffix, app.own_ship.propeller_suffix) == ("", "")
    assert app.own_ship.rudders.Count == 1 and app.own_ship.propellers.Count == 1
    assert app.own_ship.engaged is True
    assert app.own_ship.control_action == {"Rudders": {}, "Propellers": {}}
    bridge.reset()
    assert len(fake_net.instances) == 1
    bridge.dispose()


def test_step_grid_follows_tank_ticks_at_realistic_timestamps(fake_net, caplog):
    """
    With .NET tick timestamps (~6.4e17) the step targets accumulate exactly (no
    float overshoot, no drift over 100 sub-steps) and each sub-step returns at the
    first message at or after its target (on time, at most a few ticks late).
    """

    fake_net.wall_per_message = 0.006   # about 4x realtime: the caller keeps up even under load
    bridge = _connected_bridge()
    proxy = bridge.math_model
    t0 = bridge.current_time()
    assert t0 < 1.0
    with caplog.at_level(logging.WARNING):
        for i in range(1, 101):
            proxy.simulateSeconds(0.1)
            target = t0 + 0.1 * i
            assert proxy._target == pytest.approx(target, abs=1e-9)
            assert target - 1e-9 <= bridge.current_time() <= target + 3 * _TICK + 1e-9
    assert not [r for r in caplog.records if "behind" in r.message]
    bridge.dispose()


def test_time_going_backwards_is_an_error(fake_net):
    """
    A server restart (timestamps back to an earlier time) raises instead of waiting.
    """

    bridge = _connected_bridge()
    bridge.math_model.simulateSeconds(0.1)
    fake_net.instances[0].server.time_jump_ticks = -100 * TICKS_PER_SECOND
    with pytest.raises(RuntimeError, match="handler failed") as info:
        bridge.math_model.simulateSeconds(1.0)
    assert "backwards" in str(info.value.__cause__)
    bridge.dispose()


def test_frozen_timestamps_hit_the_wall_clock_deadline(fake_net):
    """
    Messages keep coming but tank time does not advance: the wait ends with an error.
    """

    bridge = _connected_bridge(step_timeout_per_tick=0.2)
    fake_net.instances[0].server.freeze = True
    with pytest.raises(RuntimeError, match="deadline"):
        bridge.math_model.simulateSeconds(0.1)
    bridge.dispose()


def test_bridge_times_out_when_messages_stop(fake_net):
    """
    No more messages: simulateSeconds raises after the per-tick timeout.
    """

    bridge = _connected_bridge(step_timeout_per_tick=0.2)
    fake_net.instances[0].stop_after = 0
    time.sleep(0.05)
    with pytest.raises(RuntimeError, match="No RosSync position message"):
        bridge.math_model.simulateSeconds(1.0)
    bridge.dispose()


def test_wrong_suffix_refuses_to_connect_and_disposes(fake_net):
    """
    No sensor name matches the suffixes: connecting raises and disposes the client.
    """

    bridge = RosSyncBridge(ShipModel.B01, rudder_sensor_suffix="_ANGLE")
    with pytest.raises(RuntimeError, match="0 rudder"):
        bridge.reset()
    assert fake_net.instances[0].disposed == 1


def test_handler_failure_is_reraised_and_cleared_by_reconnecting(fake_net, monkeypatch):
    """
    A failure in the .NET-thread handler is re-raised on the agent thread; after
    dispose() a new connection starts clean.
    """

    fail = threading.Event()

    def failing(self, state):
        """
        Fail once the test sets the flag (after connecting).
        """

        if fail.is_set():
            raise ValueError("broken timestamp")
        return state.OwnShipItf.position

    monkeypatch.setattr(RosSyncBridge, "_read_position", failing)
    bridge = _connected_bridge()
    fail.set()
    with pytest.raises(RuntimeError, match="handler failed") as info:
        bridge.math_model.simulateSeconds(1.0)
    assert isinstance(info.value.__cause__, ValueError)
    bridge.dispose()
    bridge.dispose()
    assert fake_net.instances[0].disposed == 1

    monkeypatch.setattr(RosSyncBridge, "_read_position", lambda self, state: state.OwnShipItf.position)
    bridge.reset()
    bridge.math_model.simulateSeconds(0.1)
    assert len(fake_net.instances) == 2
    bridge.dispose()


def test_dispose_releases_control_before_disconnecting(fake_net):
    """
    dispose() makes the control action inactive before stopping the client.
    """

    bridge = _connected_bridge()
    bridge.engage()
    app = fake_net.instances[0]
    assert app.own_ship.engaged
    bridge.dispose()
    assert app.own_ship.engaged is False and app.disposed == 1
    with pytest.raises(RuntimeError, match="not connected"):
        _ = bridge.math_model


def test_read_position_uses_the_private_field():
    """
    _read_position takes the own ship from the public OwnShipItf (its pythonnet
    __implementation__) and reads RosOwnShip._position through reflection.
    """

    class _Field:
        """
        FieldInfo stand-in.
        """

        def __init__(self, name):
            """
            Store the field name.
            """

            self.Name = name

        def GetValue(self, obj):
            """
            The field value.
            """

            return f"{self.Name} of {obj.name}"

    class _Reflection:
        """
        RuntimeReflectionExtensions stand-in.
        """

        @staticmethod
        def GetRuntimeFields(_type):
            """
            RosOwnShip's fields.
            """

            return [_Field("_sync"), _Field("_position")]

    class _OwnShip:
        """
        RosOwnShip stand-in.
        """

        name = "own"

    class _OwnShipItf:
        """
        IShip wrapper stand-in, as pythonnet returns it for OwnShipItf.
        """

        __implementation__ = _OwnShip()

    original = ros_sync_bridge._ReflectionExtensions, ros_sync_bridge._RosOwnShipType
    ros_sync_bridge._ReflectionExtensions, ros_sync_bridge._RosOwnShipType = _Reflection, "RosOwnShip"
    try:
        state = type("State", (), {"OwnShipItf": _OwnShipItf()})()
        assert RosSyncBridge(ShipModel.B01)._read_position(state) == "_position of own"
    finally:
        ros_sync_bridge._ReflectionExtensions, ros_sync_bridge._RosOwnShipType = original


def test_missing_dll_fails_with_a_clear_message(monkeypatch):
    """
    Without ROSSYNC_DLL, loading raises naming the variable.
    """

    monkeypatch.setattr(ros_sync_bridge, "_SyncApp", None)
    monkeypatch.delenv(ros_sync_bridge.ROSSYNC_DLL_ENV_VAR, raising=False)
    with pytest.raises(RuntimeError, match="ROSSYNC_DLL"):
        ros_sync_bridge._load_sync_app()


def test_bridge_refuses_an_empty_host():
    """
    An empty host would only fail inside ManagedRosSync's Connect.
    """

    with pytest.raises(ValueError, match="remote_ip"):
        RosSyncBridge(ShipModel.B01, remote_ip=" ")


# ---- RosSyncModel ---------------------------------------------------------------

def _model(bridge, **kwargs):
    """
    RosSyncModel for B01 with the test configuration.
    """

    params = dict(rudder_sign=1.0, n_max_rpm=1700.0, tank_max_rpm=1650.0)
    params.update(kwargs)
    return RosSyncModel(create_ship(ShipModel.B01).specifications, bridge, **params)


def test_model_commands_and_measured_actuators(fake_net):
    """
    Rudder: rudder_sign * degrees; propeller: thrust * n_max / tank_max; the
    measured actuators map back the same way.
    """

    bridge = _connected_bridge()
    model = _model(bridge, rudder_sign=-1.0)
    model.send_commands(math.radians(10.0), 0.5)
    action = fake_net.instances[0].own_ship.control_action
    assert action["Rudders"]["RUDDER_1"] == pytest.approx(-10.0)
    assert action["Propellers"]["PROPELLER_1"] == pytest.approx(0.5 * 1700.0 / 1650.0)
    rudder, thrust = model.measured_actuators()
    assert rudder == pytest.approx(0.0) and thrust == pytest.approx(0.3 * 1650.0 / 1700.0)
    bridge.dispose()


def test_full_thrust_is_clipped_and_logged_once(caplog):
    """
    Thrust 1.0 x 1700 / 1650 exceeds the tank maximum: clipped to 1.0, one warning.
    """

    model = _model(RosSyncBridge(ShipModel.B01))
    with caplog.at_level(logging.WARNING):
        assert model.propeller_command(1.0) == 1.0
        assert model.propeller_command(1.0) == 1.0
    assert sum("clipped" in r.message for r in caplog.records) == 1
    assert model.propeller_command(0.5) == pytest.approx(0.5 * 1700.0 / 1650.0)


@pytest.mark.parametrize("kwargs", [
    dict(rudder_sign=0.5), dict(rudder_sign=None), dict(rudder_sign=True),
    dict(tank_max_rpm=0.0), dict(n_max_rpm=float("nan")),
])
def test_model_refuses_invalid_settings(kwargs):
    """
    Invalid rudder_sign or rpm values are refused (also a bool rudder_sign).
    """

    with pytest.raises(ValueError):
        _model(RosSyncBridge(ShipModel.B01), **kwargs)


def test_model_accepts_numpy_rpm():
    """
    Numpy scalars are valid rpm values.
    """

    assert _model(RosSyncBridge(ShipModel.B01), tank_max_rpm=np.float32(1650.0)).tank_max_rpm == 1650.0


def test_config_split_requires_the_model_keys_and_refuses_unknown_keys():
    """
    ros_sync_config splits into bridge and model keys; model keys are required, unknown keys refused.
    """

    config = {"remote_ip": "10.0.0.2", "remote_port": 5001, **_ROS_CONFIG}
    assert ros_sync_model_kwargs(config) == _ROS_CONFIG
    assert ros_sync_bridge_kwargs(config) == {"remote_ip": "10.0.0.2", "remote_port": 5001}
    with pytest.raises(ValueError, match="rudder_sign"):
        ros_sync_model_kwargs({"tank_max_rpm": 1650.0, "rudder_sign": None})
    with pytest.raises(ValueError, match="Unknown"):
        ros_sync_model_kwargs({**_ROS_CONFIG, "local_port": 5001})


# ---- PySimTowingTankEnv with Model.ROS_SYNC (real bridge, fake server) -----------

def _ros_env(bridge, **kwargs):
    """
    PySimTowingTankEnv with Model.ROS_SYNC on the given bridge.
    """

    from fw.environments.py_sim_towing_tank import PySimTowingTankEnv

    params = dict(time_step=1.0, max_steps=3, start_pos=np.array(TOWING_TANK_SHIP_POS),
                  target_pos=np.array(TOWING_TANK_TARGET_POS), dynamics_model=Model.ROS_SYNC,
                  ship_model=ShipModel.B01, fh_bridge=bridge, ros_sync_config=dict(_ROS_CONFIG),
                  **_TANK_FILES)
    params.update(kwargs)
    return PySimTowingTankEnv(**params)


def test_episode_takes_over_bumplessly_and_hands_control_back(fake_net):
    """
    reset(): the episode starts at the tank's pose and measured actuators, which are
    commanded before engaging. step(): the pose follows the tank. The episode end
    (truncation) releases control at once.
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(x=31.0, y=0.5, heading_deg=10.0, propeller=0.3)
    fake_net.wall_per_message = 0.002   # 12.5x realtime
    bridge = RosSyncBridge(ShipModel.B01)
    env = _ros_env(bridge)
    env.reset(seed=0)
    app = fake_net.instances[0]
    ship = app.own_ship
    expected_thrust = 0.3 * 1650.0 / 1700.0

    # The fake keeps sending, so compare with the live tank within a few ticks.
    state = env.phys_sim.state
    assert (state.x, state.y) == pytest.approx((ship.position.X, ship.position.Y), abs=0.05)
    assert (state.x, state.y) == pytest.approx((31.0, 0.5), abs=0.1)
    assert math.degrees(state.heading) == pytest.approx(ship.position.Psi, abs=0.1)
    assert math.degrees(state.heading) == pytest.approx(10.0, abs=0.1)
    np.testing.assert_allclose(env.performed_action, [0.0, expected_thrust], rtol=1e-6)
    assert ship.engaged
    assert ship.control_action["Propellers"]["PROPELLER_1"] == pytest.approx(0.3)

    for _ in range(3):
        _, _, terminated, truncated, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
        state = env.phys_sim.state
        assert (state.x, state.y) == pytest.approx((ship.position.X, ship.position.Y), abs=0.05)
    assert truncated and not terminated
    assert ship.engaged is False
    time.sleep(0.01)
    assert app.server.active_history[-1] is False
    assert env.get_keel_clearance() == 0.0
    bridge.dispose()


def test_ros_sync_refuses_wrong_bridges_ships_and_wind():
    """
    Missing or wrong bridges, full-scale ships, wind and incomplete config are refused.
    """

    from fw.environments.py_sim_towing_tank import PySimTowingTankEnv

    with pytest.raises(RuntimeError, match="RosSyncBridge"):
        _ros_env(None)
    with pytest.raises(TypeError, match="RosSyncBridge"):
        _ros_env(object())
    with pytest.raises(ValueError, match="full-scale"):
        _ros_env(RosSyncBridge(ShipModel.B01), ship_model=ShipModel.MYZAKO_37)
    with pytest.raises(ValueError, match="wind"):
        _ros_env(RosSyncBridge(ShipModel.B01), wind=True)
    with pytest.raises(ValueError, match="tank_max_rpm"):
        _ros_env(RosSyncBridge(ShipModel.B01), ros_sync_config={"rudder_sign": 1.0})
    with pytest.raises(TypeError, match="ROS_SYNC"):
        PySimTowingTankEnv(dynamics_model=Model.FH_TABULAR, ship_model=ShipModel.MYZAKO_37,
                           fh_bridge=RosSyncBridge(ShipModel.B01), **_TANK_FILES)


def test_actuator_reset_takes_a_start_rudder_and_checks_it():
    """
    The actuator model starts at the given rudder angle; one beyond the limit is refused.
    """

    from fw.ships.actuator_model import ActuatorModel

    spec = create_ship(ShipModel.B01).specifications
    model = ActuatorModel(spec)
    model.reset(0.5, 0.1)
    np.testing.assert_allclose(model.current_actuator_state, [0.1, 0.5], rtol=1e-6)
    model.reset(0.5)
    assert model.current_actuator_state[0] == 0.0
    with pytest.raises(ValueError, match="rudder"):
        model.reset(0.5, spec.max_rudder_angle + 0.01)


# ---- FhRosSyncEnv -----------------------------------------------------------------

def test_fh_ros_sync_environment_builds_without_connecting():
    """
    FhRosSyncEnv builds a RosSyncModel env without connecting; a missing rudder_sign is refused.
    """

    from fw.configuration.config import get_config_parameters
    from fw.configuration.env_factory import (FhRosSyncEnvironment, build_fhrossync_config,
                                              resolve_environment_name, ros_sync_env_name)

    assert resolve_environment_name("rossync") == ros_sync_env_name
    config = dict(get_config_parameters(), ship_model=ShipModel.B01, dynamics_model=Model.UGENT_B01_SURROGATE)
    config["ros_sync_config"] = dict(config["ros_sync_config"], **_ROS_CONFIG)
    env = FhRosSyncEnvironment(ros_sync_env_name, build_fhrossync_config(config)).env
    assert env.dynamics_model == Model.ROS_SYNC
    assert isinstance(env.dynamics, RosSyncModel)
    assert (env.dynamics.n_max_rpm, env.dynamics.tank_max_rpm, env.dynamics.rudder_sign) == (1700.0, 1650.0, 1.0)
    assert isinstance(env.fh_sim, RosSyncBridge) and not env.fh_sim.math_model_initialized

    del config["ros_sync_config"]["rudder_sign"]
    with pytest.raises(ValueError, match="rudder_sign"):
        FhRosSyncEnvironment(ros_sync_env_name, build_fhrossync_config(config))


@pytest.mark.parametrize("action, allowed", [("visualize", True), ("train", False), ("evaluate_reward", False)])
def test_towing_tank_only_visualizes(action, allowed):
    """
    FhRosSyncEnv is refused for training and reward evaluation, in main and the trainer.
    """

    from fw.configuration.env_factory import require_ros_sync_visualize_only, ros_sync_env_name
    from fw.scheduling.trainer import Trainer

    if allowed:
        require_ros_sync_visualize_only(action, [ros_sync_env_name])
    else:
        with pytest.raises(ValueError, match="visualize"):
            require_ros_sync_visualize_only(action, ["PySimTowingTankEnv", ros_sync_env_name])
    require_ros_sync_visualize_only(action, ["PySimTowingTankEnv"])
    with pytest.raises(ValueError, match="towing tank"):
        Trainer._build_eval_environment(ros_sync_env_name, {})


# ---- Diagnose script ----------------------------------------------------------------

def test_diagnose_script_finds_the_rudder_sign(fake_net, monkeypatch, capsys):
    """
    End to end against the fake server (positive RosSync rudder = port turn): +1.
    """

    from fw.simulators import diagnose_ros_sync

    monkeypatch.setattr("sys.argv", ["diagnose", "--straight", "2", "--turn", "6"])
    assert diagnose_ros_sync.main() == 0
    assert "rudder_sign = +1.0" in capsys.readouterr().out
    assert fake_net.instances[0].own_ship.engaged is False


def test_diagnose_refuses_when_the_tank_ignores_the_commands(fake_net, monkeypatch, capsys):
    """
    A higher-priority behaviour (ACS) keeps control: the sensors do not follow the
    commands, so no rudder sign is reported.
    """

    from fw.simulators import diagnose_ros_sync

    def ignoring_server():
        """
        Server whose ACS keeps control.
        """

        server = _FakeTankServer()
        server.ignore_client = True
        return server

    _FakeSyncApp.server_factory = ignoring_server
    monkeypatch.setattr("sys.argv", ["diagnose", "--straight", "2", "--turn", "6"])
    assert diagnose_ros_sync.main() == 1
    out = capsys.readouterr().out
    assert "does not apply" in out and "rudder_sign =" not in out


def test_diagnose_rejects_disagreeing_conventions():
    """
    A yaw rate disagreeing with the heading change is a convention mismatch.
    """

    from fw.simulators.diagnose_ros_sync import _rudder_sign

    track = [(float(i), 0.1 * i * i, 3.0 * i, -1.0) for i in range(6)]
    with pytest.raises(RuntimeError, match="conventions"):
        _rudder_sign(track)
    track = [(float(i), 0.1 * i * i, 3.0 * i, 1.0) for i in range(6)]
    assert _rudder_sign(track) == 1.0


# ---- Towing-tank geometry (FH database) and rendering --------------------------------

def _b01_tank_env(**kwargs):
    """
    B01-surrogate towing-tank env at the default tank positions.
    """

    from fw.environments.py_sim_towing_tank import PySimTowingTankEnv

    return PySimTowingTankEnv(dynamics_model=Model.UGENT_B01_SURROGATE, ship_model=ShipModel.B01,
                              ugent_b01_surrogate_config={"ukc_percent": 379},
                              start_pos=np.array(TOWING_TANK_SHIP_POS),
                              target_pos=np.array(TOWING_TANK_TARGET_POS), **_TANK_FILES, **kwargs)


def test_tank_geometry_matches_the_fh_database():
    """
    Water = bathymetry mesh of TowingTankWithLock (2945.68 m2, lock excluded), the
    walls are banks (not map cut-offs), and the lock is dry.
    """

    env = _b01_tank_env()
    assert env.polygon_shape.area == pytest.approx(2945.6808569, abs=1e-4)
    assert env.polygon_shape.bounds == pytest.approx((-7.00158227848101, -9.5, 150.0, 9.5))
    _, cutoffs = env.bank_segments()
    assert len(cutoffs) == 0
    env.reset(seed=0)
    assert env.bank_beam_distances() == pytest.approx((9.5, 9.5))
    assert not env.ship_in_open_water(np.array([133.0, 6.5]))
    assert env.ship_in_open_water(np.array([133.0, 0.0]))
    for cp in env.checkpoints:
        assert env.ship_in_open_water(cp["pos"])


def test_hatched_area_is_the_ring_around_the_tank_plus_the_island():
    """
    The low-water hatching covers overall minus water: the ring along the walls and
    the lock island, not the water.
    """

    from shapely import Polygon, Point
    from fw.postprocessing.matplotlib_renderer import MatplotlibRenderer

    env = _b01_tank_env()
    paths = MatplotlibRenderer.create_hashed_area(env.obstacles, env.overall, env.islands)
    hatched = [Polygon(rings[0], holes=rings[1:]) for rings in (p.to_polygons() for p in paths)]
    assert sum(p.area for p in hatched) == pytest.approx(Polygon(env.overall).area - env.polygon_shape.area)
    assert any(p.contains(Point(-7.5, 0.0)) for p in hatched)
    assert any(p.contains(Point(133.0, 6.5)) for p in hatched)
    assert not any(p.contains(Point(50.0, 0.0)) for p in hatched)
