import os
import math
import time
import logging
import threading

from typing import NamedTuple, Optional
from fw.ships.ship_factory import ShipModel


# Environment variable with the full path of ManagedRosSync.dll (.NET 6). Read at
# connect time, so importing this module needs neither pythonnet nor the DLL.
ROSSYNC_DLL_ENV_VAR = "ROSSYNC_DLL"

# ManagedRosSync names the own ship's sensors <prefix><id><suffix> (RUDDER_1_ANGLE,
# PROPELLER_1_RPM by default); the FastTime RosSync server sends them without suffix.
DEFAULT_RUDDER_SENSOR_SUFFIX = ""
DEFAULT_PROPELLER_SENSOR_SUFFIX = ""

# RosSyncBehaviour's default TCP port (rossync_port in its .config).
DEFAULT_ROSSYNC_PORT = 5000

# Connection keys of the 'ros_sync_config' dict, passed to RosSyncBridge.
ROS_SYNC_BRIDGE_KEYS = frozenset({
    "remote_ip", "remote_port", "connect_timeout", "step_timeout_per_tick",
    "rudder_sensor_suffix", "propeller_sensor_suffix",
})

# .NET DateTime ticks per second.
TICKS_PER_SECOND = 10_000_000

_SyncApp = None              # ManagedRosSync.SyncApp, set on first _load_sync_app()
_RosOwnShipType = None       # System.Type of ManagedRosSync.RosOwnShip
_ReflectionExtensions = None  # System.Reflection.RuntimeReflectionExtensions


def ros_sync_bridge_kwargs(ros_sync_config: dict) -> dict:
    """
    RosSyncBridge keyword arguments from a 'ros_sync_config' dict (connection keys only).
    """

    return {key: value for key, value in ros_sync_config.items() if key in ROS_SYNC_BRIDGE_KEYS}


def ship_fixed_velocity(dx: float, dy: float, psi_deg: float):
    """
    Earth-fixed (DX, DY) rotated into the ship frame by Psi [deg], as
    ManagedRosSync's Vector2DOFShipFixed.Get2DVelocityShipFixed does.

    Returns:
        (x, y) ship-fixed velocity in RosSync conventions.
    """

    psi = math.radians(psi_deg)
    return (dx * math.cos(psi) + dy * math.sin(psi),
            -dx * math.sin(psi) + dy * math.cos(psi))


class RosSyncSample(NamedTuple):
    """
    One position message in RosSync conventions (see RosSyncModel for the
    conversion): time [s] since the first message of the connection, position
    [m], heading [deg], ship-fixed velocity [m/s], yaw rate [deg/s].
    """

    time: float
    x: float
    y: float
    psi_deg: float
    u: float
    v: float
    yaw_rate_deg: float


def _load_sync_app() -> None:
    """
    Load the .NET (Core) runtime and ManagedRosSync on first use.

    Raises:
        RuntimeError: ROSSYNC_DLL is unset or not a file, or another .NET runtime
            (e.g. .NET Framework for SimSyncBridge) is already loaded in this process.
    """

    global _SyncApp, _RosOwnShipType, _ReflectionExtensions
    if _SyncApp is not None:
        return

    dll_path = os.environ.get(ROSSYNC_DLL_ENV_VAR, "")
    if not dll_path or not os.path.isfile(dll_path):
        raise RuntimeError(
            f"{ROSSYNC_DLL_ENV_VAR} must be the full path of ManagedRosSync.dll, got {dll_path!r}."
        )

    import pythonnet
    info = pythonnet.get_runtime_info()
    if info is None:
        pythonnet.load("coreclr")   # must come before "import clr"
    elif "core" not in str(info.kind).lower():
        raise RuntimeError(
            f"ManagedRosSync needs the .NET (Core) runtime, but {info.kind} is already loaded in "
            f"this process (pythonnet allows one runtime per process). Do not use SimSyncBridge "
            f"or FhSimBridge in the same process as RosSyncBridge."
        )

    import clr  # pythonnet
    clr.AddReference(dll_path)
    from ManagedRosSync import SyncApp, RosOwnShip  # noqa: PLC0415
    from System.Reflection import RuntimeReflectionExtensions  # noqa: PLC0415
    _SyncApp = SyncApp
    _RosOwnShipType = clr.GetClrType(RosOwnShip)
    _ReflectionExtensions = RuntimeReflectionExtensions


class _RosSyncMathModelProxy:
    """
    Stand-in for the FH MathModel: simulateSeconds(dt) blocks until the tank has
    advanced dt seconds past the previous target time, with the controls set
    before the call in effect. Targets accumulate, so step boundaries stay on a
    fixed grid of tank time and Python overhead between calls is not added to
    every step. Realtime: the tank runs at 1x wall-clock.
    """

    def __init__(self, bridge: "RosSyncBridge", timeout_per_tick: float):
        """
        Args:
            bridge: The RosSyncBridge.
            timeout_per_tick: Maximum wait [s] for a single position message.
        """

        self._bridge = bridge
        self._timeout = timeout_per_tick
        self._target: Optional[float] = None
        self._logger = logging.getLogger(__name__)

    def resync(self) -> None:
        """
        Restart the target grid at the next call (episode start).
        """

        self._target = None

    def simulateSeconds(self, dt: float) -> None:
        """
        Block until the tank time reaches the previous target + dt.

        When the caller has fallen more than dt behind the tank (target + dt
        already passed), the grid restarts at the current tank time and this is
        logged: the policy is then slower than the step.

        Raises:
            RuntimeError: No position message within the per-tick timeout, no
                progress within the wall-clock deadline, time going backwards,
                or another failure of the message handler.
        """

        if dt <= 0.0:
            return

        now = self._bridge.current_time()
        if self._target is not None and self._target + dt < now:
            self._logger.warning("RosSync: %.3f s behind the tank; restarting the step grid at t=%.3f s.",
                                 now - self._target, now)
            self._target = None
        start = now if self._target is None else self._target
        self._target = start + dt
        self._bridge.wait_until(self._target, self._timeout)

    def SimulateRewindTo(self, time_point: float) -> None:
        """
        Not supported: the towing tank cannot rewind.

        Raises:
            RuntimeError: Always.
        """

        raise RuntimeError("Rewind is not supported by the towing tank (RosSync).")


class RosSyncBridge:
    """
    Connection to the towing tank (or the FastTime RosSync server) through
    ManagedRosSync, a TCP client of the RosSync server behaviour.

    Thin on purpose: it keeps the latest position message as a RosSyncSample (raw
    RosSync conventions), exposes the own-ship interface for commands, and a
    math_model proxy that waits for tank time; RosSyncModel converts to framework
    conventions. Same duck-typed surface as FhSimBridge (ship_model,
    ship_interface, math_model, initial_vessel_state, reset, dispose), so the
    environments' FH-bridge plumbing applies.

    Control: after connecting, this client's control action is active but holds
    no commands, so nothing on the ship changes. engage() makes the commands
    active, release() inactive so that the RosSync server falls back to its other
    behaviours; dispose() releases before disconnecting. FastTime ends the
    simulation when no behaviour is active, so with RosSync as its only behaviour
    a release also ends the FastTime run.

    Time base: the MeasurementTimestamp of each message, read through reflection
    from RosOwnShip's private _position field (ManagedRosSync does not expose it),
    as integer ticks since the first message. Time going backwards (e.g. a server
    restart, after which ManagedRosSync reconnects silently) is an error. Every
    message wakes waiters (SyncApp.onRefresh): onUpdate only fires when the
    message also carries another ship.
    """

    # Slack [s] when comparing a sample time with a target time (ticks are 0.1 us).
    TIME_TOLERANCE = 1e-4

    # Wall-clock deadline of a wait: this factor times the tank time to wait, plus
    # the per-tick timeout.
    MAX_SLOWDOWN = 2.0

    def __init__(self,
                 ship_model: ShipModel,
                 remote_ip: str = "127.0.0.1",
                 remote_port: int = DEFAULT_ROSSYNC_PORT,
                 connect_timeout: float = 20.0,
                 step_timeout_per_tick: float = 1.0,
                 rudder_sensor_suffix: str = DEFAULT_RUDDER_SENSOR_SUFFIX,
                 propeller_sensor_suffix: str = DEFAULT_PROPELLER_SENSOR_SUFFIX):
        """
        Args:
            ship_model: Ship running in the tank; checked by the environment, does not
                configure the tank.
            remote_ip: Host of the RosSync server (non-empty).
            remote_port: TCP port of the RosSync server.
            connect_timeout: Maximum wait [s] for the first position message.
            step_timeout_per_tick: Maximum wait [s] per position message while advancing.
            rudder_sensor_suffix: Suffix of the rudder sensor names (RUDDER_<id><suffix>).
            propeller_sensor_suffix: Suffix of the propeller sensor names (PROPELLER_<id><suffix>).

        Raises:
            ValueError: Empty host, non-positive timeouts or a port outside 1..65535.
        """

        if not str(remote_ip).strip():
            raise ValueError("remote_ip must not be empty.")
        if not (connect_timeout > 0.0 and step_timeout_per_tick > 0.0):
            raise ValueError(f"Timeouts must be positive, got connect_timeout={connect_timeout}, "
                             f"step_timeout_per_tick={step_timeout_per_tick}.")
        if not 0 < int(remote_port) <= 65535:
            raise ValueError(f"remote_port must be in 1..65535, got {remote_port}.")

        self._ship_model = ship_model
        self._remote = (str(remote_ip), int(remote_port))
        self._connect_timeout = float(connect_timeout)
        self._rudder_suffix = str(rudder_sensor_suffix)
        self._propeller_suffix = str(propeller_sensor_suffix)

        # Created lazily in _connect(), after the DLL is loaded.
        self._app = None
        self._position_field = None

        # Shared between the .NET handler thread and the agent thread (guarded by _cond).
        self._cond = threading.Condition()
        self._clear_message_state()

        self._connected = False
        self._math_model = _RosSyncMathModelProxy(self, timeout_per_tick=float(step_timeout_per_tick))
        self._logger = logging.getLogger(f"{__name__}.{id(self)}")

        # API parity with FhSimBridge.
        self._initial_vessel_state = None
        self.math_model_initialized = False
        self.initialize_math_model = True

    # ---- Public surface mirroring FhSimBridge -------------------------------

    @property
    def ship_model(self) -> ShipModel:
        """
        ShipModel given at construction (the ship running in the tank).
        """

        return self._ship_model

    @property
    def initial_vessel_state(self):
        """
        Stored for API parity only; the tank owns the vessel state.
        """

        return self._initial_vessel_state

    @initial_vessel_state.setter
    def initial_vessel_state(self, value):
        """
        Store the value (ignored: the tank cannot be positioned from here).
        """

        self._initial_vessel_state = value

    @property
    def math_model(self) -> _RosSyncMathModelProxy:
        """
        The realtime math model proxy.

        Raises:
            RuntimeError: If the bridge is not connected.
        """

        if not self._connected:
            raise RuntimeError("RosSyncBridge is not connected. Call reset() first.")
        return self._math_model

    @property
    def ship_interface(self):
        """
        RosSync own-ship interface (IShip), for commands and actuator readings.

        Raises:
            RuntimeError: If no message has been received yet.
        """

        with self._cond:
            if self._latest_state is None:
                raise RuntimeError("No RosSync position message received yet. Call reset() first.")
            return self._latest_state.OwnShipItf

    def latest_sample(self) -> RosSyncSample:
        """
        The latest position message (one consistent snapshot).

        Raises:
            RuntimeError: If no message has been received yet, or the handler failed.
        """

        with self._cond:
            self._raise_handler_error()
            if self._latest_sample is None:
                raise RuntimeError("No RosSync position message received yet. Call reset() first.")
            return self._latest_sample

    def reset(self, time_point: float = 0.25) -> None:
        """
        Connect on the first call (blocking until the first position message) and
        restart the step grid. Never rewinds: an episode continues from the tank's
        current state. No commands are sent until the caller sets them.

        Args:
            time_point: Ignored (no rewind).

        Raises:
            RuntimeError: If connecting fails or no message arrives in time.
        """

        if not self._connected:
            self._connect()
        self._math_model.resync()

    def engage(self) -> None:
        """
        Make this client's commands active on the tank.
        """

        self.ship_interface.setEngage(True)

    def release(self) -> None:
        """
        Make this client's commands inactive: the RosSync server falls back to its
        other behaviours. No-op when not connected.
        """

        if self._connected:
            self.ship_interface.setEngage(False)

    def dispose(self) -> None:
        """
        Release control, disconnect and unsubscribe (idempotent). Without a client,
        the RosSync server also falls back to its other behaviours.
        """

        if self._connected:
            try:
                self.release()
            except Exception as exc:  # .NET exceptions; disposal must go on
                self._logger.warning("RosSyncBridge: releasing control failed: %s", exc)

        app, self._app = self._app, None
        self._connected = False
        self.math_model_initialized = False
        if app is not None:
            try:
                app.onRefresh -= self._on_refresh
            except Exception as exc:  # .NET exceptions; disposal must go on
                self._logger.warning("RosSyncBridge: unsubscribing failed: %s", exc)
            try:
                app.Dispose()   # stops the TCP client
            except Exception as exc:  # .NET exceptions; disposal must go on
                self._logger.warning("RosSyncBridge: disposing ManagedRosSync failed: %s", exc)
        with self._cond:
            self._clear_message_state()

    def __repr__(self):
        """
        Return "RosSync".
        """

        return "RosSync"

    # ---- Time base used by the math-model proxy ------------------------------

    def current_time(self) -> float:
        """
        Time [s] of the latest position message, since the first message of the connection.

        Raises:
            RuntimeError: If no message has been received yet, or the handler failed.
        """

        return self.latest_sample().time

    def wait_for_next_message(self, timeout: float) -> bool:
        """
        Wait up to timeout [s] for the next position message.

        Returns:
            True if a message arrived, False on timeout.

        Raises:
            RuntimeError: If the message handler failed (the original error is chained).
        """

        with self._cond:
            seen = self._message_count
            self._cond.wait_for(lambda: self._message_count != seen or self._handler_error is not None,
                                timeout=timeout)
            self._raise_handler_error()
            return self._message_count != seen

    def wait_until(self, target_time: float, timeout_per_tick: float) -> None:
        """
        Block until a message with time >= target_time (within TIME_TOLERANCE).

        Raises:
            RuntimeError: No message within timeout_per_tick, the tank time not
                reaching target_time within the wall-clock deadline (frozen or slow
                timestamps), or a handler failure.
        """

        with self._cond:
            self._raise_handler_error()
            if self._latest_sample is None:
                raise RuntimeError("No RosSync position message received yet. Call reset() first.")
            start_time = self._latest_sample.time
            deadline = time.monotonic() + self.MAX_SLOWDOWN * max(0.0, target_time - start_time) + timeout_per_tick
            while self._latest_sample.time < target_time - self.TIME_TOLERANCE:
                seen = self._message_count
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise RuntimeError(
                        f"RosSync tank time reached {self._latest_sample.time:.3f}s, not {target_time:.3f}s, "
                        f"within the wall-clock deadline: timestamps frozen or the server too slow."
                    )
                arrived = self._cond.wait_for(
                    lambda: self._message_count != seen or self._handler_error is not None,
                    timeout=min(timeout_per_tick, remaining))
                self._raise_handler_error()
                if not arrived and remaining > timeout_per_tick:
                    raise RuntimeError(
                        f"No RosSync position message within {timeout_per_tick}s while waiting for "
                        f"t={target_time:.3f}s (at {self._latest_sample.time:.3f}s). The server is "
                        f"paused, disconnected or below the expected rate."
                    )

    # ---- Internals ------------------------------------------------------------

    def _clear_message_state(self) -> None:
        """
        Forget all per-connection message state (call with _cond held, or in __init__).
        """

        self._latest_state = None
        self._latest_sample: Optional[RosSyncSample] = None
        self._first_ticks: Optional[int] = None
        self._last_ticks: Optional[int] = None
        self._message_count = 0
        self._handler_error: Optional[BaseException] = None

    def _raise_handler_error(self) -> None:
        """
        Re-raise a failure of the .NET-thread handler on the caller's thread (call with _cond held).
        """

        if self._handler_error is not None:
            raise RuntimeError("RosSync message handler failed.") from self._handler_error

    def _connect(self) -> None:
        """
        Load ManagedRosSync, connect, wait for the first message and check that the
        own ship's rudder and propeller controls exist. The control action stays
        active (without commands): an inactive one would end a FastTime run that
        has no other behaviour.

        Raises:
            RuntimeError: If loading fails, no message arrives within
                connect_timeout, or no rudder/propeller control matches the sensor suffixes.
        """

        _load_sync_app()
        with self._cond:
            self._clear_message_state()
        try:
            app = _SyncApp()
            self._app = app
            # Before Start(): a control is created from the first message whose sensor name matches.
            app.SetSuffixes(self._propeller_suffix, self._rudder_suffix)
            app.onRefresh += self._on_refresh
            # ManagedRosSync is a TCP client: the local host/port arguments are not used.
            app.Connect(self._remote[0], self._remote[1], "", 0, True)
            app.Start()

            if not self.wait_for_next_message(self._connect_timeout):
                raise RuntimeError(
                    f"No RosSync position message from {self._remote[0]}:{self._remote[1]} within "
                    f"{self._connect_timeout}s. Is the RosSync server running?"
                )
            ship = self.ship_interface
            n_rudders = ship.getRudderControls().Count
            n_propellers = ship.getPropellerControls().Count
            if n_rudders == 0 or n_propellers == 0:
                raise RuntimeError(
                    f"RosSync own ship has {n_rudders} rudder and {n_propellers} propeller controls: "
                    f"no sensor names RUDDER_<id>{self._rudder_suffix} / "
                    f"PROPELLER_<id>{self._propeller_suffix}. Check the sensor suffixes."
                )
        except BaseException:
            self.dispose()
            raise

        self._connected = True
        self.math_model_initialized = True
        self.initialize_math_model = False
        self._logger.info("Connected to RosSync at %s:%d (%d rudder(s), %d propeller(s)).",
                          self._remote[0], self._remote[1], n_rudders, n_propellers)

    def _read_position(self, state):
        """
        The PositionDto behind *state*: RosOwnShip's private _position field.
        RosState.OwnShip is internal, so the own ship is taken from the public
        OwnShipItf (an IShip; pythonnet's __implementation__ is the RosOwnShip).

        Raises:
            RuntimeError: If RosOwnShip has no _position field (ManagedRosSync changed).
        """

        own_ship_itf = state.OwnShipItf
        own_ship = getattr(own_ship_itf, "__implementation__", own_ship_itf)
        if self._position_field is None:
            fields = _ReflectionExtensions.GetRuntimeFields(_RosOwnShipType)
            self._position_field = next((f for f in fields if f.Name == "_position"), None)
            if self._position_field is None:
                raise RuntimeError("ManagedRosSync.RosOwnShip has no _position field; the "
                                   "MeasurementTimestamp cannot be read.")
        return self._position_field.GetValue(own_ship)

    # ---- Event handler (fires on a .NET thread for every position message) ----

    def _on_refresh(self, sender, state) -> None:
        """
        Store a snapshot of the message and wake waiters. Never raises into .NET:
        a failure (also time going backwards) is kept and re-raised on the agent thread.
        """

        try:
            position = self._read_position(state)
            ticks = int(position.MeasurementTimestamp.UtcTicks)
            u, v = ship_fixed_velocity(float(position.DX), float(position.DY), float(position.Psi))
            values = (float(position.X), float(position.Y), float(position.Psi), u, v, float(position.DPsi))
        except BaseException as exc:
            self._store_error(exc)
            return

        with self._cond:
            if self._last_ticks is not None and ticks < self._last_ticks:
                if self._handler_error is None:
                    self._handler_error = RuntimeError(
                        f"RosSync time went backwards by {(self._last_ticks - ticks) / TICKS_PER_SECOND:.3f}s "
                        f"(server restarted?)."
                    )
                self._cond.notify_all()
                return
            if self._first_ticks is None:
                self._first_ticks = ticks
            self._last_ticks = ticks
            self._latest_state = state
            self._latest_sample = RosSyncSample((ticks - self._first_ticks) / TICKS_PER_SECOND, *values)
            self._message_count += 1
            self._cond.notify_all()

    def _store_error(self, exc: BaseException) -> None:
        """
        Keep the first handler failure and wake waiters.
        """

        with self._cond:
            if self._handler_error is None:
                self._handler_error = exc
                self._logger.error("RosSync message handler failed.", exc_info=exc)
            self._cond.notify_all()
