"""
RosSyncBridge, RosSyncModel, Model.ROS_SYNC in PySimTowingTankEnv, FhRosSyncEnv and
the FH-database towing-tank geometry. No .NET: ManagedRosSync and the RosSync server
autopilot are replaced by fakes that follow their IL (FastTimeOstend release of
2026-12-04): control periods with onInitialized / onRefresh / onEnded in
SyncApp.ProcessPosition order, simulation time since the tank gave control (only
updated when the message carries another ship), ISimulation.stop() sent with the
next reply, controls created from sensor names with the suffixes in the message
(the server fills them in only on the period's last message), and the IShip
convention (the framework frame; a positive rudder angle turns to starboard).
Reply timeouts are modelled as dropped replies and a reconnect gap.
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
from fw.simulators.ros_sync_bridge import RosSyncBridge, ros_sync_bridge_kwargs
from fw.common.default_positions import TOWING_TANK_SHIP_POS, TOWING_TANK_TARGET_POS

_TANK_FILES = dict(overall_contour="env_towing_tank.csv", depth_contour="env_towing_tank_depth.csv",
                   trajectory="trajectory_checkpoints_towing_tank.csv")
_ROS_CONFIG = {"rudder_sign": -1.0, "tank_max_rpm": 1650.0}
_TICK = 0.025                   # FastTime RosSync server rate (40 Hz)
_MEASUREMENT_BASE = 2.0e9       # s, measurement timestamp of the first message (any date)
_DEFAULT_DATE = -6.4e10         # s, default DateTimeOffset relative to that base


def test_ros_conversions_keep_the_iship_convention():
    """
    The IShip convention is the framework's: only units change, the heading is wrapped.
    """

    x, y, heading = ros_to_env_pose(20.0, -6.0, 200.0)
    assert (x, y, math.degrees(heading)) == pytest.approx((20.0, -6.0, -160.0))
    u, v, r = ros_to_env_velocity(0.5, -0.05, 3.0)
    assert (u, v, r) == pytest.approx((0.5, -0.05, math.radians(3.0)))


# ---- Fakes for ManagedRosSync and the RosSync server autopilot -------------------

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


class _Vector:
    """
    Vector3DOFEarthFixed / Vector2DOFShipFixed stand-in.
    """

    def __init__(self, x, y):
        """
        Store the components.
        """

        self.X, self.Y = x, y


class _FakePosition:
    """
    PositionDto stand-in (IShip convention after the autopilot's sign conversion).
    """

    def __init__(self, timestamp, x, y, psi, dx, dy, dpsi, rudder_sensors, propeller_sensors, suffixes, ended):
        """
        Store the message fields.
        """

        self.timestamp = timestamp
        self.X, self.Y, self.Psi, self.DX, self.DY, self.DPsi = x, y, psi, dx, dy, dpsi
        self.RudderSensors, self.PropellerSensors = rudder_sensors, propeller_sensors
        self.rudder_suffix, self.propeller_suffix = suffixes
        self.wasRosSyncEnded = ended


class _FakeControl:
    """
    RosRudderControl / RosPropellerControl: commands go into the ship's shared
    control action under the name without suffix; actuals read the sensor with it.
    """

    def __init__(self, ship, name, sensor_key):
        """
        Store the owning ship, the command name and the sensor key.
        """

        self._ship, self._name, self._sensor_key = ship, name, sensor_key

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
    RosOwnShip: starts engaged; takes the sensor suffixes from every message and
    creates controls from sensor names matching ^PREFIX[^_]+SUFFIX$ (UpdateControls).
    """

    def __init__(self):
        """
        No message yet.
        """

        self.engaged = True
        self.control_action = {"Rudders": {}, "Propellers": {}}
        self.rudders, self.propellers = _ControlList(), _ControlList()
        self.position = None
        self.fail = threading.Event()

    def update_position(self, position):
        """
        Store the message and create controls for newly matching sensor names.
        """

        self.position = position
        for sensors, prefix, suffix, controls in (
                (position.RudderSensors, "RUDDER_", position.rudder_suffix, self.rudders),
                (position.PropellerSensors, "PROPELLER_", position.propeller_suffix, self.propellers)):
            for key in sensors:
                if re.match(f"^{re.escape(prefix)}[^_]+{re.escape(suffix)}$", key):
                    name = key[:len(key) - len(suffix)]
                    if not any(c._name == name for c in controls):
                        controls.append(_FakeControl(self, name, key))

    def control_action_dto(self, should_stop):
        """
        (Active, rudders, propellers, ShouldStop); inactive when not engaged.
        """

        return (self.engaged, dict(self.control_action["Rudders"]), dict(self.control_action["Propellers"]),
                should_stop)

    def setEngage(self, engage):
        """
        Set the engaged flag.
        """

        self.engaged = bool(engage)
        return True

    def getShipPosition(self):
        """
        Position [m].
        """

        return _Vector(self.position.X, self.position.Y)

    def getShipHeading(self):
        """
        Heading [deg]; raises once the test sets fail.
        """

        if self.fail.is_set():
            raise ValueError("broken heading")
        return self.position.Psi

    def getShipVelocityOverGround(self):
        """
        Vector2DOFShipFixed.Get2DVelocityShipFixed(DX, DY, Psi).
        """

        psi = math.radians(self.position.Psi)
        dx, dy = self.position.DX, self.position.DY
        return _Vector(dx * math.cos(psi) + dy * math.sin(psi), -dx * math.sin(psi) + dy * math.cos(psi))

    def getShipYawRate(self):
        """
        Yaw rate [deg/s].
        """

        return self.position.DPsi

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


class _FakeSimulation:
    """
    RosSimulation: time = actual - start measurement timestamp; stop() flags the next reply.
    """

    def __init__(self):
        """
        Default timestamps.
        """

        self.start, self.actual = 0.0, _DEFAULT_DATE
        self.should_stop = False
        self.stop_calls = 0
        self.lock_to_check = None    # threading.Condition expected to be held in stop()
        self.stops_without_lock = 0

    def getSimulationTime(self):
        """
        Seconds since the start timestamp.
        """

        return self.actual - self.start

    def stop(self):
        """
        Ask the server to end the control period.
        """

        self.stop_calls += 1
        if self.lock_to_check is not None and not self.lock_to_check._is_owned():
            self.stops_without_lock += 1
        self.should_stop = True


class _FakeState:
    """
    RosState: one mutable object with the public OwnShipItf and SimItf.
    """

    def __init__(self, own_ship, simulation):
        """
        Store the own ship and the simulation.
        """

        self.OwnShipItf, self.SimItf = own_ship, simulation


class _FakeTankServer:
    """
    RosSync server autopilot over a simple kinematic model in the IShip convention.
    For each run (x, y, heading [deg], propeller): the ACS phase (gap [s] wall time,
    no messages), then a control period of messages at 40 Hz with time from 0; it
    ends after the client's ShouldStop or period_s of tank time, the last message
    with wasRosSyncEnded. A positive rudder turns to starboard (rudder_sign = -1),
    with sway to the outside of the turn. Without control (ignore_client) the ACS
    holds rudder 0 and the run's propeller.
    """

    TURN_RATE_PER_DEG = 0.2     # deg/s yaw rate per deg rudder
    SPEED_AT_FULL_RPS = 1.0     # m/s
    SWAY_PER_YAW = -0.01        # m/s sway (port positive) per deg/s yaw rate (r positive to port)

    def __init__(self, runs=((30.0, 0.0, 0.0, 0.3),), period_s=1.0e9, gap=0.02, sensor_suffix=""):
        """
        Store the runs and the period settings.
        """

        self.runs, self.period_s, self.gap = list(runs), period_s, gap
        self.suffix = sensor_suffix
        self.sensor_names = ("RUDDER_1" + sensor_suffix, "PROPELLER_1" + sensor_suffix)
        self.ignore_client = False
        self.freeze = False
        self.other_ship = True
        self.time_jump = 0.0
        self.stop_requests = 0
        self.active_history = []
        self.first_replies = []      # (rudders, propellers) of the first reply of each period
        self.drop_stop_replies = 0   # replies with ShouldStop that miss the timeout (dropped)
        self.reconnect_gap = 0.0     # s wall time without messages after the first one (late first reply)

    def start_run(self, run):
        """
        Position the ship (ACS) and start a control period at t = 0.
        """

        self.x, self.y, self.heading, self.propeller = run
        self.base_propeller = self.propeller
        self.rudder = 0.0
        self.t = 0.0
        self.first = True
        self.first_reply = True
        self.end_pending = False

    def next_message(self):
        """
        Advance one tick (not before the first message) and return the PositionDto.
        """

        r = -self.TURN_RATE_PER_DEG * self.rudder
        u = self.SPEED_AT_FULL_RPS * self.propeller
        v = self.SWAY_PER_YAW * r
        if not self.first and not self.freeze:
            self.heading += r * _TICK
            h = math.radians(self.heading)
            self.x += (u * math.cos(h) - v * math.sin(h)) * _TICK
            self.y += (u * math.sin(h) + v * math.cos(h)) * _TICK
            self.t += _TICK + self.time_jump
            self.time_jump = 0.0
        if self.freeze:
            r = 0.0
        self.first = False
        h = math.radians(self.heading)
        ended = self.end_pending or self.t >= self.period_s - 1e-9
        rudder_key, propeller_key = self.sensor_names
        return _FakePosition(_MEASUREMENT_BASE + self.t, self.x, self.y, self.heading,
                             u * math.cos(h) - v * math.sin(h), u * math.sin(h) + v * math.cos(h), r,
                             {rudder_key: self.rudder}, {propeller_key: self.propeller},
                             (self.suffix, self.suffix) if ended else ("", ""), ended)

    def apply(self, dto):
        """
        Apply the client's reply (only keys present, only if active); ShouldStop ends the period.
        """

        active, rudders, propellers, should_stop = dto
        if self.first_reply:
            self.first_reply = False
            self.first_replies.append((dict(rudders), dict(propellers)))
        if should_stop and self.drop_stop_replies > 0:
            self.drop_stop_replies -= 1
            return
        self.active_history.append(active)
        if should_stop:
            self.stop_requests += 1
            self.end_pending = True
        if not active or self.ignore_client:
            self.rudder, self.propeller = 0.0, self.base_propeller
            return
        self.rudder = rudders.get("RUDDER_1", self.rudder)
        self.propeller = propellers.get("PROPELLER_1", self.propeller)


class _FakeSyncApp:
    """
    ManagedRosSync.SyncApp: per message RosState.Update, then onInitialized (first
    message of a period, before the start time is set), onRefresh, onEnded (last
    message), then the control-action reply (ProcessPosition order).
    """

    instances = []
    server_factory = _FakeTankServer
    wall_per_message = 0.0002   # s, so the fake runs about 100x realtime

    def __init__(self):
        """
        New client with a new own ship and simulation.
        """

        self.onInitialized, self.onRefresh, self.onEnded = _Event(), _Event(), _Event()
        self.own_ship = _FakeOwnShip()
        self.own_ship.position = _FakePosition(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {}, {}, ("", ""), False)
        self.simulation = _FakeSimulation()
        self.state = _FakeState(self.own_ship, self.simulation)
        self.State = self.state
        self.server = _FakeSyncApp.server_factory()
        self.disposed = 0
        self.paused = False
        self._stop = threading.Event()
        _FakeSyncApp.instances.append(self)

    def Connect(self, host, port, local_host, local_port, start_thread):
        """
        Record the endpoint; always True like the real client.
        """

        self.endpoint = (host, port)
        return True

    def _process(self, position, initialized):
        """
        SyncApp.ProcessPosition; returns (reply, initialized).
        """

        self.own_ship.update_position(position)
        if self.server.other_ship:
            self.simulation.actual = position.timestamp
        if not initialized:
            initialized = True
            for handler in list(self.onInitialized.handlers):
                handler(self, self.state)
            self.simulation.start = position.timestamp
        for handler in list(self.onRefresh.handlers):
            handler(self, self.state)
        if position.wasRosSyncEnded:
            for handler in list(self.onEnded.handlers):
                handler(self, self.state)
            initialized = False
        should_stop, self.simulation.should_stop = self.simulation.should_stop, False
        return self.own_ship.control_action_dto(should_stop), initialized

    def Start(self):
        """
        Run the server's runs from a thread; FastTime ends after the last run.
        """

        def run():
            """
            Message loop.
            """

            initialized = False
            for tank_run in self.server.runs:
                time.sleep(self.server.gap)
                self.server.start_run(tank_run)
                while True:
                    if self._stop.is_set():
                        return
                    if self.paused:
                        time.sleep(0.001)
                        continue
                    position = self.server.next_message()
                    reply, initialized = self._process(position, initialized)
                    self.server.apply(reply)
                    time.sleep(self.wall_per_message)
                    if position.wasRosSyncEnded:
                        break
                    if self.server.reconnect_gap > 0.0 and self.server.t == 0.0:
                        # Late first reply: the server drops the client and keeps simulating
                        # (FastTime catches up); the client gets messages again after reconnecting.
                        gap_end = time.monotonic() + self.server.reconnect_gap
                        while time.monotonic() < gap_end:
                            skipped = self.server.next_message()
                            if skipped.wasRosSyncEnded:
                                break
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
    Replace .NET loading with the fake SyncApp.
    """

    _FakeSyncApp.instances = []
    _FakeSyncApp.server_factory = _FakeTankServer
    _FakeSyncApp.wall_per_message = 0.0002
    monkeypatch.setattr(ros_sync_bridge, "_load_sync_app", lambda: None)
    monkeypatch.setattr(ros_sync_bridge, "_SyncApp", _FakeSyncApp)
    return _FakeSyncApp


def _connected_bridge(**kwargs):
    """
    RosSyncBridge holding a control period of the fake server.
    """

    kwargs.setdefault("control_timeout", 5.0)
    bridge = RosSyncBridge(ShipModel.B01, **kwargs)
    bridge.reset()
    return bridge


# ---- RosSyncBridge ----------------------------------------------------------------

def test_bridge_claims_one_control_period_per_episode(fake_net):
    """
    reset() waits for the tank to give control and starts at its pose with time ~0;
    release() asks the tank to end the period (ShouldStop) and the next reset()
    claims the next run. One connection for all periods.
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((10.0, 4.0, 0.0, 0.3), (10.0, 0.0, 30.0, 0.0)))
    bridge = _connected_bridge(remote_ip="10.0.0.2", remote_port=5001)
    app = fake_net.instances[0]
    assert app.endpoint == ("10.0.0.2", 5001)
    assert bridge.has_control and not bridge.control_ended
    sample = bridge.latest_sample()
    assert sample.time < 0.5
    assert (sample.x, sample.y, sample.psi_deg) == pytest.approx((10.0, 4.0, 0.0), abs=0.2)
    assert app.own_ship.rudders.Count == 1 and app.own_ship.propellers.Count == 1
    assert app.own_ship.engaged is True

    bridge.release()
    assert bridge.wait_for_release(2.0)
    assert bridge.control_ended and app.server.stop_requests == 1

    bridge.reset()
    sample = bridge.latest_sample()
    assert sample.time < 0.5
    assert (sample.x, sample.y, sample.psi_deg) == pytest.approx((10.0, 0.0, 30.0), abs=0.2)
    assert len(fake_net.instances) == 1
    bridge.dispose()
    assert app.server.stop_requests == 2


def test_reset_ends_a_period_still_held(fake_net):
    """
    reset() while this client still holds a period first hands it back.
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((30.0, 0.0, 0.0, 0.3),) * 2)
    bridge = _connected_bridge()
    bridge.reset()
    assert fake_net.instances[0].server.stop_requests == 1 and bridge.has_control
    bridge.dispose()


def test_reset_times_out_without_control(fake_net):
    """
    No run gives control: reset() raises after control_timeout.
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=())
    with pytest.raises(RuntimeError, match="did not give control"):
        _connected_bridge(control_timeout=0.2)


def test_tank_ending_control_stops_waiting(fake_net):
    """
    The tank ends the period during a step: simulateSeconds returns early, control_ended is set.
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(period_s=0.5)
    fake_net.wall_per_message = 0.002
    bridge = _connected_bridge()
    start = time.monotonic()
    bridge.math_model.simulateSeconds(5.0)
    assert bridge.control_ended and not bridge.has_control
    assert bridge.current_time() == pytest.approx(0.5, abs=1e-6)
    assert time.monotonic() - start < 2.0
    bridge.math_model.simulateSeconds(1.0)   # returns at once
    bridge.release()                         # no-op
    assert fake_net.instances[0].server.stop_requests == 0
    bridge.dispose()


def test_step_grid_follows_tank_time(fake_net, caplog):
    """
    The step targets accumulate exactly (no drift over 100 sub-steps) and each
    sub-step returns at the first message at or after its target.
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
            assert target - 1e-6 <= bridge.current_time() <= target + 3 * _TICK + 1e-6
    assert not [r for r in caplog.records if "behind" in r.message]
    bridge.dispose()


def test_time_going_backwards_is_an_error(fake_net):
    """
    Simulation time going back within a period raises instead of waiting.
    """

    bridge = _connected_bridge()
    bridge.math_model.simulateSeconds(0.1)
    fake_net.instances[0].server.time_jump = -0.08
    with pytest.raises(RuntimeError, match="handler failed") as info:
        bridge.math_model.simulateSeconds(1.0)
    assert "backwards" in str(info.value.__cause__)
    bridge.dispose()


def test_time_without_another_ship_falls_back_to_the_wall_clock(fake_net, caplog):
    """
    Messages without another ship leave the simulation time at the default date (the
    real towing tank, 16 Dec 2026: -63933011666 s): the period is timed with the wall
    clock since its first message instead, with one warning, and time advances.
    """

    def no_other_ship():
        """
        Server sending no other ship.
        """

        server = _FakeTankServer()
        server.other_ship = False
        return server

    _FakeSyncApp.server_factory = no_other_ship
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=2.0)
    with caplog.at_level(logging.WARNING):
        bridge.reset()
        t0 = bridge.current_time()
        assert 0.0 <= t0 < 0.5
        bridge.math_model.simulateSeconds(0.2)
        t1 = bridge.current_time()
        bridge.math_model.simulateSeconds(0.2)
        t2 = bridge.current_time()
    assert t1 >= t0 + 0.2 - 2e-4 and t2 >= t1 + 0.2 - 2e-4   # wait_until tolerance 1e-4
    warnings = [r for r in caplog.records if "wall clock" in r.message]
    assert len(warnings) == 1 and "invalid" in warnings[0].message
    bridge.dispose()


def test_episode_runs_on_the_wall_clock_without_another_ship(fake_net):
    """
    A whole tank episode (handover, steps, hand-back) works when the tank's
    simulation time is invalid.
    """

    def no_other_ship():
        """
        Server sending no other ship, handing over at (35, -5).
        """

        server = _FakeTankServer(runs=((35.0, -5.0, 0.0, 0.8),))
        server.other_ship = False
        return server

    from fw.common.default_positions import TOWING_TANK_ROUTES

    _FakeSyncApp.server_factory = no_other_ship
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    trajectory, start, target = TOWING_TANK_ROUTES["straight"]
    env = _ros_env(bridge, max_steps=2, time_step=0.2, trajectory=trajectory, start_pos=np.array(start),
                   target_pos=np.array(target))
    try:
        env.reset(seed=0)
        x0 = env.ship_pos[0]
        terminated = truncated = False
        while not (terminated or truncated):
            _, _, terminated, truncated, _ = env.step(np.array([0.0, 1.0], dtype=np.float32))
        assert env.ship_pos[0] > x0
        assert not bridge.has_control
    finally:
        bridge.dispose()


def test_frozen_time_hits_the_wall_clock_deadline(fake_net):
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
    No more messages while in control: simulateSeconds raises after the per-tick timeout.
    """

    bridge = _connected_bridge(step_timeout_per_tick=0.2)
    bridge.RELEASE_TIMEOUT = 0.2   # dispose() cannot get the tank's confirmation either
    fake_net.instances[0].paused = True
    time.sleep(0.05)
    with pytest.raises(RuntimeError, match="No RosSync position message"):
        bridge.math_model.simulateSeconds(1.0)
    bridge.dispose()


def test_non_empty_sensor_suffixes_leave_no_controls(fake_net):
    """
    With non-empty sensor suffixes in the ACS config, the regular messages carry
    empty suffixes (the server sets them only on the last message), so no control
    is created from names such as RUDDER_1_ANGLE: reset() refuses. Open question
    for the real tank (FastTime uses empty suffixes).
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(sensor_suffix="_ANGLE")
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=2.0)
    with pytest.raises(RuntimeError, match="0 rudder"):
        bridge.reset()
    bridge.dispose()


def test_handler_failure_is_reraised_and_cleared_by_reconnecting(fake_net):
    """
    A failure in the .NET-thread handler is re-raised on the agent thread; after
    dispose() a new connection starts clean.
    """

    bridge = _connected_bridge()
    fake_net.instances[0].own_ship.fail.set()
    with pytest.raises(RuntimeError, match="handler failed") as info:
        bridge.math_model.simulateSeconds(1.0)
    assert isinstance(info.value.__cause__, ValueError)
    bridge.dispose()
    bridge.dispose()
    assert fake_net.instances[0].disposed == 1

    bridge.reset()
    bridge.math_model.simulateSeconds(0.1)
    assert len(fake_net.instances) == 2
    bridge.dispose()


def test_dispose_hands_control_back_before_disconnecting(fake_net):
    """
    dispose() asks the tank to end the period held, then stops the client.
    """

    bridge = _connected_bridge()
    app = fake_net.instances[0]
    bridge.dispose()
    assert app.server.stop_requests == 1 and app.disposed == 1
    assert not bridge.has_control
    with pytest.raises(RuntimeError, match="not connected"):
        _ = bridge.math_model


def test_release_requests_the_stop_under_the_bridge_lock(fake_net):
    """
    stop() is called while holding the lock that onEnded takes, so a request can
    never be read by the next period's first reply.
    """

    bridge = _connected_bridge()
    simulation = fake_net.instances[0].simulation
    simulation.lock_to_check = bridge._cond
    bridge.release()
    assert bridge.wait_for_release(2.0)
    bridge.release()   # period over: no request
    assert simulation.stop_calls >= 1 and simulation.stops_without_lock == 0
    bridge.dispose()


def test_lost_stop_request_is_repeated(fake_net):
    """
    Replies carrying the stop request miss the server's timeout: the request is
    repeated until the tank ends the period.
    """

    bridge = _connected_bridge()
    app = fake_net.instances[0]
    app.server.drop_stop_replies = 2
    bridge.release()
    assert bridge.wait_for_release(5.0) and bridge.control_ended
    assert app.simulation.stop_calls >= 3 and app.server.stop_requests == 1
    bridge.dispose()


def test_unconfirmed_release_is_an_error(fake_net):
    """
    The tank never confirms the end of the period: reset() raises instead of
    waiting for the next period while this client still steers.
    """

    bridge = _connected_bridge()
    bridge.RELEASE_TIMEOUT = 0.6
    fake_net.instances[0].server.drop_stop_replies = 10 ** 9
    with pytest.raises(RuntimeError, match="did not confirm"):
        bridge.reset()
    bridge.RELEASE_TIMEOUT = 0.1
    bridge.dispose()


def test_handover_commands_hold_the_measured_actuators(fake_net):
    """
    The first reply of every period commands the measured rudder and propeller,
    not nothing (first period) and not the previous episode's last commands.
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((30.0, 0.0, 0.0, 0.3), (30.0, 0.0, 0.0, 0.45)))
    bridge = _connected_bridge()
    ship = bridge.ship_interface
    for rudder in ship.getRudderControls():
        rudder.setDesiredAngle(-35.0)
    for propeller in ship.getPropellerControls():
        propeller.setDesiredRPS(1.0)
    bridge.math_model.simulateSeconds(0.2)
    bridge.release()
    assert bridge.wait_for_release(2.0)
    bridge.reset()
    first = fake_net.instances[0].server.first_replies
    assert first[0] == ({"RUDDER_1": 0.0}, {"PROPELLER_1": pytest.approx(0.3)})
    assert first[1] == ({"RUDDER_1": 0.0}, {"PROPELLER_1": pytest.approx(0.45)})
    bridge.dispose()


def test_first_wait_after_handover_survives_the_reconnect_gap(fake_net):
    """
    A late first reply makes the server drop the client for a while: the first
    wait after the handover allows FIRST_WAIT_TIMEOUT, later waits the per-tick timeout.
    """

    def late_first_reply():
        """
        Server dropping the client for 0.6 s after the first message.
        """

        server = _FakeTankServer()
        server.reconnect_gap = 0.6
        return server

    _FakeSyncApp.server_factory = late_first_reply
    fake_net.wall_per_message = 0.002
    bridge = _connected_bridge(step_timeout_per_tick=0.2)
    bridge.math_model.simulateSeconds(0.5)
    assert bridge.current_time() >= 0.5 - 1e-6
    bridge.math_model.simulateSeconds(0.5)
    bridge.dispose()


def test_model_refuses_non_finite_commands(fake_net):
    """
    A NaN rudder or thrust (e.g. a NaN policy output) raises before anything is sent.
    """

    bridge = _connected_bridge()
    model = _model(bridge)
    ship = fake_net.instances[0].own_ship
    before = {k: dict(v) for k, v in ship.control_action.items()}
    for rudder, thrust in ((float("nan"), 0.5), (0.0, float("nan")), (float("inf"), 0.5)):
        with pytest.raises(ValueError, match="non-finite"):
            model.send_commands(rudder, thrust)
    assert ship.control_action == before
    bridge.dispose()


def test_model_refuses_non_finite_sensor_values(fake_net):
    """
    A NaN actuator reading at the handover raises; nothing is sent.
    """

    bridge = _connected_bridge()
    app = fake_net.instances[0]
    app.paused = True
    time.sleep(0.05)
    app.own_ship.position.RudderSensors["RUDDER_1"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        _model(bridge).measured_actuators()
    app.paused = False
    bridge.dispose()


def test_bridge_refuses_a_non_integer_port():
    """
    A fractional or boolean port is refused, not truncated.
    """

    for port in (5000.7, True, "5000"):
        with pytest.raises(ValueError, match="remote_port"):
            RosSyncBridge(ShipModel.B01, remote_port=port)


def test_missing_pythonnet_fails_with_a_clear_message(monkeypatch, tmp_path):
    """
    Without pythonnet, loading raises the documented RuntimeError, not ImportError.
    """

    import sys

    dll = tmp_path / "ManagedRosSync.dll"
    dll.write_bytes(b"")
    monkeypatch.setattr(ros_sync_bridge, "_SyncApp", None)
    monkeypatch.setenv(ros_sync_bridge.ROSSYNC_DLL_ENV_VAR, str(dll))
    monkeypatch.setitem(sys.modules, "pythonnet", None)
    with pytest.raises(RuntimeError, match="pythonnet"):
        ros_sync_bridge._load_sync_app()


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

    params = dict(rudder_sign=-1.0, n_max_rpm=1700.0, tank_max_rpm=1650.0)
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
    with pytest.raises(ValueError, match="Unknown"):   # keys of the previous RosSync release
        ros_sync_model_kwargs({**_ROS_CONFIG, "connect_timeout": 20.0})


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
    env = PySimTowingTankEnv(**params)
    # The handover lane check is tested on its own: most tests hand over anywhere.
    env.ros_handover_max_cross_track = None
    return env


def test_episode_takes_over_bumplessly_and_hands_control_back(fake_net):
    """
    reset(): the episode starts when the tank gives control, at its pose and
    measured actuators, which are commanded at once. step(): the pose follows the
    tank. The episode end (truncation) hands control back (ShouldStop); the next
    reset() starts the next run.
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((31.0, 0.5, 10.0, 0.3), (12.0, 0.0, 0.0, 0.3)))
    fake_net.wall_per_message = 0.002   # 12.5x realtime
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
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
    assert bridge.wait_for_release(2.0) and app.server.stop_requests == 1
    assert env.get_keel_clearance() == 0.0

    env.reset(seed=0)
    assert (env.phys_sim.state.x, env.phys_sim.state.y) == pytest.approx((12.0, 0.0), abs=0.1)
    bridge.dispose()


def test_nan_action_is_never_sent_to_the_tank(fake_net):
    """
    env.step with a NaN action raises before the tank receives anything.
    """

    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_env(bridge)
    env.reset(seed=0)
    ship = fake_net.instances[0].own_ship
    before = {k: dict(v) for k, v in ship.control_action.items()}
    with pytest.raises(ValueError, match="non-finite"):
        env.step(np.array([np.nan, np.nan], dtype=np.float32))
    assert ship.control_action == before
    bridge.dispose()


def test_handover_outside_the_ship_limits_is_a_warning(fake_net, caplog):
    """
    A propeller stopped at the handover is below min_thrust: the clipped value is
    commanded and a warning (not info) says so.
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((30.0, 5.0, 0.0, 0.0),))
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_env(bridge)
    with caplog.at_level(logging.WARNING):
        env.reset(seed=0)
    assert any("outside the ship's limits" in r.message for r in caplog.records)
    assert float(env.performed_action[1]) == pytest.approx(env.ship.specifications.min_thrust)
    bridge.dispose()


def test_episode_is_truncated_when_the_tank_takes_control_back(fake_net):
    """
    The tank ends the period during an episode: the step returns early and truncates.
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(period_s=1.5)
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_env(bridge, max_steps=10)
    env.reset(seed=0)
    results = [env.step(np.array([0.0, 0.0], dtype=np.float32)) for _ in range(2)]
    _, _, terminated, truncated, _ = results[-1]
    assert truncated and not terminated
    assert env.step_count == 2 and bridge.control_ended
    assert fake_net.instances[0].server.stop_requests == 0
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
    assert (env.dynamics.n_max_rpm, env.dynamics.tank_max_rpm, env.dynamics.rudder_sign) == (1700.0, 1650.0, -1.0)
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
    End to end against the fake server (positive RosSync rudder = starboard turn): -1.
    """

    from fw.simulators import diagnose_ros_sync

    monkeypatch.setattr("sys.argv", ["diagnose", "--straight", "2", "--turn", "6"])
    assert diagnose_ros_sync.main() == 0
    out = capsys.readouterr().out
    assert "rudder_sign = -1.0" in out
    assert re.search(r"Control given\. Start pose at t=0\.\d{3} s: RosSync X=3\d\.\d{3} Y=0\.000", out)
    assert "velocity matches" in out and "Turn to starboard: mean sway 0." in out
    assert "[settle]" in out and "Control handed back" in out
    assert fake_net.instances[0].server.stop_requests == 1
    assert fake_net.instances[0].own_ship.control_action == {"Rudders": {"RUDDER_1": 0.0},
                                                             "Propellers": {"PROPELLER_1": 0.0}}


def test_diagnose_refuses_when_the_tank_ignores_the_commands(fake_net, monkeypatch, capsys):
    """
    The tank gives control but does not apply the commands: the sensors do not
    follow them, so no rudder sign is reported.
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


def test_diagnose_with_a_negative_rudder_reports_the_same_sign(fake_net, monkeypatch, capsys):
    """
    A negative RosSync rudder angle turns the other way, but rudder_sign stays -1;
    --settle 0 hands control back at once.
    """

    from fw.simulators import diagnose_ros_sync

    monkeypatch.setattr("sys.argv", ["diagnose", "--straight", "2", "--turn", "6", "--rudder-deg", "-20",
                                     "--settle", "0"])
    assert diagnose_ros_sync.main() == 0
    out = capsys.readouterr().out
    assert "Turn to port" in out and "rudder_sign = -1.0" in out and "[settle]" not in out


def test_diagnose_checks_the_yaw_rate_magnitude():
    """
    A yaw rate consistent with the heading change passes; one in the wrong units fails.
    """

    from fw.simulators.diagnose_ros_sync import _check_yaw_rate

    track = [(0.0, 0.0, -3.0 * i, -3.0, 0.3, 0.05, float(i)) for i in range(8)]
    _check_yaw_rate(track)
    wrong_units = [p[:3] + (math.radians(p[3]),) + p[4:] for p in track]
    with pytest.raises(RuntimeError, match="units"):
        _check_yaw_rate(wrong_units)


def test_diagnose_checks_velocity_frame_and_sway():
    """
    Velocity consistent with the positions passes, a mirrored sway fails; sway to
    the inside of the turn fails.
    """

    from fw.simulators.diagnose_ros_sync import _check_velocity_frame, _check_sway

    u, v, r = 0.5, -0.05, 5.0
    track, x, y, hdg = [], 0.0, 0.0, 0.0
    for i in range(8):
        track.append((x, y, hdg, r, u, v, float(i)))
        for _ in range(100):
            h = math.radians(hdg)
            x += (u * math.cos(h) - v * math.sin(h)) * 0.01
            y += (u * math.sin(h) + v * math.cos(h)) * 0.01
            hdg += r * 0.01
    _check_velocity_frame(track, "turn")
    _check_sway(track, 1.0)
    with pytest.raises(RuntimeError, match="inside"):
        _check_sway(track, -1.0)
    mirrored = [p[:5] + (-p[5] * 10.0,) + p[6:] for p in track]
    with pytest.raises(RuntimeError, match="does not match"):
        _check_velocity_frame(mirrored, "turn")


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
    Water = the outline of the bathymetry mesh of TowingTankWithLock (x -7.0016..150,
    y +-9.5) minus the lock, x 127..139.8, y -7.62..-5.46 (2955.38 m2; the size of
    the lock outline in FastTime's .cnt file). The side is the one seen in the real
    towing tank (16 Dec 2026): opposite the tank's run lane (run_y_start -5 in the
    tank frame, y to starboard; y +5 here, y to port), so at negative y here. FH's
    B01_unified.config walls (x > 130 at tank y > 2) agree; FastTime's bathymetry
    and .cnt put it on the other side. The walls are banks (not map cut-offs) and
    the lock is dry.
    """

    env = _b01_tank_env()
    assert env.polygon_shape.area == pytest.approx((150.0 + 7.00158227848101) * 19.0 - 12.8 * 2.16, abs=1e-4)
    assert env.polygon_shape.bounds == pytest.approx((-7.00158227848101, -9.5, 150.0, 9.5))
    _, cutoffs = env.bank_segments()
    assert len(cutoffs) == 0
    env.reset(seed=0)
    assert (env.phys_sim.state.x, env.phys_sim.state.y) == pytest.approx(TOWING_TANK_SHIP_POS)
    assert env.bank_beam_distances() == pytest.approx((9.5 - TOWING_TANK_SHIP_POS[1], 9.5 + TOWING_TANK_SHIP_POS[1]))
    assert not env.ship_in_open_water(np.array([133.0, -6.5]))
    assert env.ship_in_open_water(np.array([133.0, 6.5]))
    assert env.ship_in_open_water(np.array([133.0, 0.0]))
    for cp in env.checkpoints:
        assert env.ship_in_open_water(cp["pos"])


def test_multi_agent_env_has_the_same_lock():
    """
    PySimTowingTankMultiAgentEnv with the towing-tank contours gets the same water
    polygon (lock as a dry island), and its rangefinder sees the lock.
    """

    from fw.environments.py_sim_towing_tank_multiagent import PySimTowingTankMultiAgentEnv

    env = PySimTowingTankMultiAgentEnv(dynamics_model=Model.FOSSEN, ship_model=ShipModel.MYZAKO_37,
                                       target_pos=np.array(TOWING_TANK_TARGET_POS), **_TANK_FILES)
    assert env.polygon_shape.area == pytest.approx(_b01_tank_env().polygon_shape.area)
    assert not env.ship_in_open_water(np.array([133.0, -6.5]))
    assert env.OVERALL_CONTOUR_LABEL == "Overall contour"

    env.reset(seed=0)
    env.collision_entities = []
    env._rebuild_polar_scan_geometries()
    env.ship_pos = np.array([120.0, -6.5], dtype=np.float32)
    env.phys_sim.state.heading = 0.0
    forward = int(np.argmax(env._polar_rel_dirs[:, 0]))
    closeness = float(env._get_polar_scan()[forward])
    distance = (1.0 - closeness / env.polar_obs_max) * env.polar_max_range
    assert distance == pytest.approx(7.0, abs=0.5)   # lock at x = 127, not the end wall at x = 150


def test_hatched_area_is_the_ring_around_the_tank_plus_the_island():
    """
    The low-water hatching covers overall minus water: the ring between the tank
    contour and the bathymetry mesh, and the lock island, not the water.
    """

    from shapely import Polygon, Point
    from fw.postprocessing.matplotlib_renderer import MatplotlibRenderer

    env = _b01_tank_env()
    paths = MatplotlibRenderer.create_hashed_area(env.obstacles, env.overall, env.islands)
    hatched = [Polygon(rings[0], holes=rings[1:]) for rings in (p.to_polygons() for p in paths)]
    assert sum(p.area for p in hatched) == pytest.approx(Polygon(env.overall).area - env.polygon_shape.area)
    assert any(p.contains(Point(-7.5, 0.0)) for p in hatched)
    assert any(p.contains(Point(133.0, -6.5)) for p in hatched)
    assert not any(p.contains(Point(133.0, 6.5)) for p in hatched)
    assert not any(p.contains(Point(50.0, 0.0)) for p in hatched)


@pytest.mark.parametrize("handover, first_checkpoint", [
    ((47.5, -2.0), (50.0, 0.0)),    # late handover (client connected after the run start)
    ((35.0, -5.0), (40.0, -5.0)),   # handover at start_pos (FastTime run start): nothing skipped
    ((20.0, -5.0), (40.0, -5.0)),   # before start_pos: nothing skipped
])
def test_episode_starts_at_the_first_checkpoint_ahead_of_the_handover(fake_net, handover, first_checkpoint):
    """
    The checkpoints are built from start_pos; if the tank hands over past some of
    them, those are skipped so the policy does not steer back to a checkpoint behind
    the ship.
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((handover[0], handover[1], 0.0, 0.3),))
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_env(bridge)
    env.reset(seed=0)
    current = env.checkpoints[env.checkpoint_index]["pos"]
    assert tuple(current) == pytest.approx(first_checkpoint, abs=1e-3)
    assert env.checkpoint_index >= 1
    bridge.dispose()


def test_a_ship_outside_the_control_limits_is_handed_back_at_once(fake_net):
    """
    A ship outside ROS_CONTROL_LIMITS terminates the episode: rudder 0 and propeller
    0 are commanded, held only ROS_HANDBACK_MIN_HOLD_S, and control is handed back
    (no settle outside the limits), so the tank never has to take it back at its
    box edge.
    """

    from fw.environments import py_sim_towing_tank as tank

    y_max = tank.ROS_CONTROL_LIMITS[3]
    # Handed over 0.2 m outside the limit, heading 90 deg (to port) at 0.5 m/s.
    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((40.0, y_max + 0.2, 90.0, 0.5),))
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_env(bridge, max_steps=50)
    env.reset(seed=0)
    app = fake_net.instances[0]
    ship = app.own_ship

    _, _, terminated, truncated, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
    assert terminated and not truncated
    assert ship.control_action["Rudders"]["RUDDER_1"] == pytest.approx(0.0)
    assert ship.control_action["Propellers"]["PROPELLER_1"] == pytest.approx(0.0)
    # Confirmed before step() returned, and without the ROS_HANDBACK_SETTLE_S settle.
    assert not bridge.has_control and app.server.stop_requests >= 1
    assert app.server.t < env.time_step + tank.ROS_HANDBACK_MIN_HOLD_S + 0.3
    bridge.dispose()


def test_the_episode_ends_one_step_before_the_ship_would_leave_the_limits(fake_net):
    """
    The limits are checked one time step ahead (earth-fixed velocity x time_step),
    so the episode ends while the ship is still inside them.
    """

    from fw.environments import py_sim_towing_tank as tank

    y_max = tank.ROS_CONTROL_LIMITS[3]
    # 3 m inside the limit, heading 90 deg (to port); the fake's speed is at most 1 m/s.
    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((40.0, y_max - 3.0, 90.0, 0.5),))
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_env(bridge, max_steps=50)
    env.reset(seed=0)

    steps = 0
    terminated = truncated = False
    while not (terminated or truncated) and steps < 10:
        _, _, terminated, truncated, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
        steps += 1
    assert terminated and not truncated
    assert steps >= 2
    assert env.ship_pos[1] < y_max
    assert not bridge.has_control
    # Handed back without the ROS_HANDBACK_SETTLE_S settle (only the minimum hold).
    server = fake_net.instances[0].server
    assert server.t < steps * env.time_step + tank.ROS_HANDBACK_MIN_HOLD_S + 0.3
    bridge.dispose()


def test_a_ship_handed_over_outside_the_limits_gets_no_policy_action(fake_net):
    """
    Handed over outside ROS_CONTROL_LIMITS: the first step applies no policy action
    (rudder 0, propeller 0), terminates and hands control back at once.
    """

    from fw.environments import py_sim_towing_tank as tank

    y_max = tank.ROS_CONTROL_LIMITS[3]
    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((40.0, y_max + 0.5, 0.0, 0.5),))
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_env(bridge, max_steps=50)
    env.reset(seed=0)
    app = fake_net.instances[0]

    _, reward, terminated, truncated, _ = env.step(np.array([1.0, 1.0], dtype=np.float32))
    assert terminated and not truncated and reward == 0.0
    assert env.step_count == 0
    assert app.own_ship.control_action["Rudders"]["RUDDER_1"] == pytest.approx(0.0)
    assert app.own_ship.control_action["Propellers"]["PROPELLER_1"] == pytest.approx(0.0)
    assert not bridge.has_control
    assert app.server.t < tank.ROS_HANDBACK_MIN_HOLD_S + 0.3
    bridge.dispose()


def test_dispose_while_in_control_commands_rudder_and_propeller_zero(fake_net):
    """
    A forced hand-back (dispose while still in control, e.g. after an error) sets
    rudder 0 and propeller 0 before releasing.
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((40.0, 0.0, 0.0, 0.5),))
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_env(bridge, max_steps=50)
    env.reset(seed=0)
    env.step(np.array([0.5, 1.0], dtype=np.float32))
    app = fake_net.instances[0]
    assert bridge.has_control
    assert app.own_ship.control_action["Propellers"]["PROPELLER_1"] != pytest.approx(0.0)

    bridge.dispose()
    assert app.own_ship.control_action["Rudders"]["RUDDER_1"] == pytest.approx(0.0)
    assert app.own_ship.control_action["Propellers"]["PROPELLER_1"] == pytest.approx(0.0)
    assert app.server.stop_requests >= 1


def test_control_is_handed_back_when_the_settle_fails(fake_net, monkeypatch):
    """
    An error while holding rudder 0 / propeller 0 is re-raised, but control is
    handed back first.
    """

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((40.0, 0.0, 0.0, 0.3),))
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_env(bridge, max_steps=1)
    env.reset(seed=0)
    app = fake_net.instances[0]

    proxy = bridge.math_model
    original_simulate = proxy.simulateSeconds
    original_send = env.dynamics.send_commands
    handing_back = []

    def send(rudder, thrust):
        """
        Note the hand-back's zero command, then send as usual.
        """

        if rudder == 0.0 and thrust == 0.0:
            handing_back.append(True)
        original_send(rudder, thrust)

    def failing(dt):
        """
        Fail during the hand-back, pass the policy step through.
        """

        if handing_back:
            raise RuntimeError("simulated tank error")
        original_simulate(dt)

    monkeypatch.setattr(env.dynamics, "send_commands", send)
    monkeypatch.setattr(proxy, "simulateSeconds", failing)
    with pytest.raises(RuntimeError, match="simulated tank error"):
        env.step(np.array([0.0, 0.5], dtype=np.float32))
    assert handing_back
    assert app.server.stop_requests >= 1
    assert not bridge.has_control
    bridge.dispose()


def test_episode_end_inside_the_limits_settles_before_handing_back(fake_net):
    """
    An episode that ends inside ROS_CONTROL_LIMITS (here: truncation at max_steps)
    holds rudder 0 and propeller 0 for ROS_HANDBACK_SETTLE_S of tank time before
    handing control back.
    """

    from fw.environments import py_sim_towing_tank as tank

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((40.0, 0.0, 0.0, 0.3),))
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_env(bridge, max_steps=2)
    env.reset(seed=0)
    app = fake_net.instances[0]
    ship = app.own_ship

    for _ in range(2):
        _, _, terminated, truncated, _ = env.step(np.array([0.5, 0.5], dtype=np.float32))
    assert truncated and not terminated
    assert ship.control_action["Rudders"]["RUDDER_1"] == pytest.approx(0.0)
    assert ship.control_action["Propellers"]["PROPELLER_1"] == pytest.approx(0.0)
    assert not bridge.has_control and app.server.stop_requests >= 1
    # 2 steps of 1 s plus the hold and the settle.
    assert app.server.t >= 2.0 + tank.ROS_HANDBACK_MIN_HOLD_S + tank.ROS_HANDBACK_SETTLE_S - 0.1
    bridge.dispose()


def test_control_limits_lie_inside_the_tank_box_and_contain_the_route():
    """
    ROS_CONTROL_LIMITS lie inside rossyncserver_bounding_box (x -4..120, y -7..7)
    and contain every checkpoint of the default towing-tank route.
    """

    from fw.environments import py_sim_towing_tank as tank

    x_min, x_max, y_min, y_max = tank.ROS_CONTROL_LIMITS
    assert -4.0 < x_min < x_max < 120.0 and -7.0 < y_min < y_max < 7.0
    env = _b01_tank_env()
    for cp in env.checkpoints:
        assert env._inside_ros_control_limits(cp["pos"])


def test_tank_refuses_a_route_that_leaves_the_control_limits(fake_net):
    """
    With Model.ROS_SYNC a route that runs past ROS_CONTROL_LIMITS (Marco's training
    route, x 0..140) is refused at construction: the ship would be handed back at
    speed near x 119 instead of reaching the target. The tank routes are accepted.
    """

    from fw.common.default_positions import TOWING_TANK_ROUTES

    trajectory, start, target = TOWING_TANK_ROUTES["training"]
    with pytest.raises(ValueError, match="control limits"):
        _ros_env(RosSyncBridge(ShipModel.B01, control_timeout=5.0), trajectory=trajectory,
                 start_pos=np.array(start), target_pos=np.array(target))
    trajectory, start, target = TOWING_TANK_ROUTES["step"]
    _ros_env(RosSyncBridge(ShipModel.B01, control_timeout=5.0), trajectory=trajectory,
             start_pos=np.array(start), target_pos=np.array(target))


def test_look_ahead_uses_the_unclipped_tank_speed(fake_net):
    """
    A ship faster than the B01 surge cap (0.8 m/s) near x_max: the look-ahead uses the
    tank's measured speed, not the clipped phys_sim state, so the episode ends before
    the ship passes ROS_CONTROL_LIMITS (review 15 Dec 2026: with the clipped speed it
    ended at x 119.005, past the 119 m limit).
    """

    from fw.common.default_positions import TOWING_TANK_ROUTES
    from fw.environments.py_sim_towing_tank import ROS_CONTROL_LIMITS

    _FakeSyncApp.server_factory = lambda: _FakeTankServer(runs=((105.0, -5.0, 0.0, 1.2),))
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    trajectory, start, target = TOWING_TANK_ROUTES["straight"]
    env = _ros_env(bridge, max_steps=100, trajectory=trajectory, start_pos=np.array(start),
                   target_pos=np.array(target))
    try:
        env.reset(seed=0)
        for _ in range(40):
            _, _, terminated, truncated, _ = env.step(np.array([0.0, 1.0], dtype=np.float32))
            assert env.ship_pos[0] <= ROS_CONTROL_LIMITS[1]
            if terminated or truncated:
                break
        assert terminated
        assert env.phys_sim.state.u == pytest.approx(0.8)    # the clip itself is unchanged
    finally:
        bridge.dispose()


@pytest.mark.parametrize("handover_x, handover_y, route, acts", [
    (35.0, 5.0, "bell_mirrored", True),      # real tank: run_y_start -5 (tank frame) = +5 here
    (35.0, -5.0, "bell", True),              # local FastTime: run_y_start +5
    (35.0, -5.0, "bell_mirrored", False),    # wrong route for the lane: 10 m away
    (35.0, 5.0, "straight", False),
    (30.0, -5.0, "straight", True),          # before the route's start: only the lateral offset counts
])
def test_handover_in_another_lane_than_the_route_is_handed_back_without_acting(fake_net, handover_x, handover_y,
                                                                               route, acts):
    """
    A handover more than ROS_HANDOVER_MAX_CROSS_TRACK from the route (the route of the
    other lane) is handed straight back at the first step, without a policy action,
    instead of steering across the tank. In the right lane the policy acts.
    """

    from fw.common.default_positions import TOWING_TANK_ROUTES
    from fw.environments.py_sim_towing_tank import ROS_HANDOVER_MAX_CROSS_TRACK

    server = _FakeTankServer(runs=((handover_x, handover_y, 0.0, 0.8),))
    _FakeSyncApp.server_factory = lambda: server
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    trajectory, start, target = TOWING_TANK_ROUTES[route]
    env = _ros_env(bridge, max_steps=100, trajectory=trajectory, start_pos=np.array(start),
                   target_pos=np.array(target))
    env.ros_handover_max_cross_track = ROS_HANDOVER_MAX_CROSS_TRACK
    try:
        env.reset(seed=0)
        _, _, terminated, _, _ = env.step(np.array([0.5, 1.0], dtype=np.float32))
        if acts:
            assert not terminated
            assert env.step_count == 1
        else:
            assert terminated
            assert env.step_count == 0          # no policy action reached the tank
            assert server.stop_requests >= 1    # control handed back
    finally:
        bridge.dispose()


def test_a_non_finite_measured_propeller_is_never_echoed_to_the_tank(fake_net):
    """
    At the start of a period the bridge echoes the measured actuators as the first
    commands. A NaN measurement is replaced by 0, so NaN never goes to the tank; the
    episode then refuses to start (RosSyncModel.measured_actuators raises) and the
    tank gets control back.
    """

    server = _FakeTankServer(runs=((35.0, 5.0, 0.0, float("nan")),))
    _FakeSyncApp.server_factory = lambda: server
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    env = _ros_env(bridge, max_steps=3)
    try:
        with pytest.raises(ValueError, match="non-finite"):
            env.reset(seed=0)
        assert server.first_replies, "no reply reached the fake tank"
        for rudders, propellers in server.first_replies:
            assert all(math.isfinite(v) for v in rudders.values())
            assert all(math.isfinite(v) for v in propellers.values())
            assert list(propellers.values()) == [0.0]
    finally:
        bridge.dispose()


def test_lane_check_runs_only_once_per_episode(fake_net, caplog):
    """
    The wrong-lane check runs only at the first step after the handover: step_count
    restarts at every checkpoint, so a ship more than 2 m off the route later in the
    episode must not be handed back as a "wrong route" (review 16 Dec 2026).
    """

    from fw.common.default_positions import TOWING_TANK_ROUTES
    from fw.environments.py_sim_towing_tank import ROS_HANDOVER_MAX_CROSS_TRACK

    server = _FakeTankServer(runs=((35.0, 5.0, -8.0, 0.8),))   # right lane, heading 8 deg to starboard
    _FakeSyncApp.server_factory = lambda: server
    fake_net.wall_per_message = 0.002
    bridge = RosSyncBridge(ShipModel.B01, control_timeout=5.0)
    trajectory, start, target = TOWING_TANK_ROUTES["straight_mirrored"]
    env = _ros_env(bridge, max_steps=100, trajectory=trajectory, start_pos=np.array(start),
                   target_pos=np.array(target))
    env.ros_handover_max_cross_track = ROS_HANDOVER_MAX_CROSS_TRACK
    max_offset = 0.0
    try:
        with caplog.at_level(logging.INFO):
            env.reset(seed=0)
            for _ in range(60):
                _, _, terminated, truncated, _ = env.step(np.array([0.0, 0.5], dtype=np.float32))
                max_offset = max(max_offset, abs(float(env.ship_pos[1]) - 5.0))
                if terminated or truncated:
                    break
    finally:
        bridge.dispose()
    assert max_offset > ROS_HANDOVER_MAX_CROSS_TRACK          # the ship did get more than 2 m off
    assert env.checkpoint_index >= 2                          # and passed checkpoints
    assert not any("wrong route" in r.message for r in caplog.records)


@pytest.mark.parametrize("cap, thrust, expected", [(1.0, 1.0, 1.0), (0.86, 1.0, 0.86), (0.86, -1.0, -0.86),
                                                   (0.86, 0.5, 0.5)])
def test_max_propeller_value_caps_the_propeller_command(cap, thrust, expected):
    """
    ros_sync_config "max_propeller_value" limits the RosSync propeller value sent.
    """

    from fw.dynamics.ros_sync_model import RosSyncModel, ros_sync_model_kwargs

    kwargs = ros_sync_model_kwargs({"rudder_sign": -1.0, "tank_max_rpm": 1700.0, "max_propeller_value": cap})
    model = RosSyncModel(None, None, n_max_rpm=1700.0, **kwargs)
    assert model.propeller_command(thrust) == pytest.approx(expected)


@pytest.mark.parametrize("cap", [0.0, -0.5, 1.5, float("nan")])
def test_max_propeller_value_must_be_in_0_1(cap):
    """
    max_propeller_value outside (0, 1] is refused.
    """

    from fw.dynamics.ros_sync_model import RosSyncModel

    with pytest.raises(ValueError, match="max_propeller_value"):
        RosSyncModel(None, None, rudder_sign=-1.0, n_max_rpm=1700.0, tank_max_rpm=1700.0, max_propeller_value=cap)
