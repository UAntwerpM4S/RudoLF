import os
import math
import numbers
import time
import logging
import threading

from typing import NamedTuple, Optional
from fw.ships.ship_factory import ShipModel


# Environment variable with the full path of ManagedRosSync.dll (.NET 6). Read at
# connect time, so importing this module needs neither pythonnet nor the DLL.
ROSSYNC_DLL_ENV_VAR = "ROSSYNC_DLL"

# Default TCP port of the RosSync server autopilot (rossyncserver_rossync_port).
DEFAULT_ROSSYNC_PORT = 5000

# Default maximum wait [s] for the tank to give control: the ACS first positions
# the ship, which can take minutes.
DEFAULT_CONTROL_TIMEOUT = 900.0

# Connection keys of the 'ros_sync_config' dict, passed to RosSyncBridge.
ROS_SYNC_BRIDGE_KEYS = frozenset({
    "remote_ip", "remote_port", "control_timeout", "step_timeout_per_tick",
})

_SyncApp = None  # ManagedRosSync.SyncApp, set on first _load_sync_app()


def ros_sync_bridge_kwargs(ros_sync_config: dict) -> dict:
    """
    RosSyncBridge keyword arguments from a 'ros_sync_config' dict (connection keys only).
    """

    return {key: value for key, value in ros_sync_config.items() if key in ROS_SYNC_BRIDGE_KEYS}


class RosSyncSample(NamedTuple):
    """
    One position message as ManagedRosSync's IShip reports it (see RosSyncModel for
    the conversion): simulation time [s] since the tank gave control, position [m],
    heading [deg], ship-fixed velocity [m/s], yaw rate [deg/s].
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
        RuntimeError: ROSSYNC_DLL is unset or not a file, pythonnet is not installed,
            or another .NET runtime (e.g. .NET Framework for SimSyncBridge) is already
            loaded in this process.
    """

    global _SyncApp
    if _SyncApp is not None:
        return

    dll_path = os.environ.get(ROSSYNC_DLL_ENV_VAR, "")
    if not dll_path or not os.path.isfile(dll_path):
        raise RuntimeError(
            f"{ROSSYNC_DLL_ENV_VAR} must be the full path of ManagedRosSync.dll, got {dll_path!r}."
        )

    try:
        import pythonnet
    except ImportError as exc:
        raise RuntimeError("RosSyncBridge needs pythonnet (pip install pythonnet) and the .NET 6 runtime.") from exc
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
    from ManagedRosSync import SyncApp  # noqa: PLC0415
    _SyncApp = SyncApp


class _RosSyncMathModelProxy:
    """
    Stand-in for the FH MathModel: simulateSeconds(dt) blocks until the tank has
    advanced dt seconds past the previous target time, with the controls set
    before the call in effect. Targets accumulate, so step boundaries stay on a
    fixed grid of tank time and Python overhead between calls is not added to
    every step. Realtime: the tank runs at 1x wall-clock.
    """

    # Maximum wait [s] for a message during the first wait after a handover: the
    # server disconnects the client when the first reply is late (TIMEOUT waiting
    # for ControlAction) and the client reconnects after 250 ms or more.
    FIRST_WAIT_TIMEOUT = 3.0

    # Minimum interval [s] between two "behind the tank" warnings.
    BEHIND_WARNING_INTERVAL = 30.0

    def __init__(self, bridge: "RosSyncBridge", timeout_per_tick: float):
        """
        Args:
            bridge: The RosSyncBridge.
            timeout_per_tick: Maximum wait [s] for a single position message.
        """

        self._bridge = bridge
        self._timeout = timeout_per_tick
        self._target: Optional[float] = None
        self._first_wait = True
        self._behind_count = 0
        self._behind_warned_at: Optional[float] = None
        self._logger = logging.getLogger(__name__)

    def resync(self) -> None:
        """
        Restart the target grid at the next call (episode start).
        """

        self._target = None
        self._first_wait = True

    def simulateSeconds(self, dt: float) -> None:
        """
        Block until the tank time reaches the previous target + dt, or until the
        tank takes control back (see RosSyncBridge.control_ended).

        When the caller has fallen more than dt behind the tank (target + dt
        already passed), the grid restarts at the current tank time. Restarts are
        logged at debug level, and as a warning with their count at most every
        BEHIND_WARNING_INTERVAL seconds: time spent outside simulateSeconds (policy,
        rendering) then exceeds the sub-step.

        Raises:
            RuntimeError: No position message within the per-tick timeout, no
                progress within the wall-clock deadline, time going backwards,
                or another failure of the message handler.
        """

        if dt <= 0.0 or self._bridge.control_ended:
            return

        now = self._bridge.current_time()
        if self._target is not None and self._target + dt < now:
            self._note_behind(now - self._target, now)
            self._target = None
        start = now if self._target is None else self._target
        self._target = start + dt
        timeout = max(self._timeout, self.FIRST_WAIT_TIMEOUT) if self._first_wait else self._timeout
        self._first_wait = False
        self._bridge.wait_until(self._target, timeout)

    def _note_behind(self, lag: float, now: float) -> None:
        """
        Log a grid restart: debug every time, a warning with the count at most every
        BEHIND_WARNING_INTERVAL seconds of wall-clock time.
        """

        self._behind_count += 1
        self._logger.debug("RosSync: %.3f s behind the tank; restarting the step grid at t=%.3f s.", lag, now)
        wall = time.monotonic()
        if self._behind_warned_at is None or wall - self._behind_warned_at >= self.BEHIND_WARNING_INTERVAL:
            self._logger.warning(
                "RosSync: the step grid restarted %d time(s) since the last warning (last lag %.3f s): "
                "time spent between steps (policy, rendering) exceeds the sub-step.", self._behind_count, lag)
            self._behind_count = 0
            self._behind_warned_at = wall

    def SimulateRewindTo(self, time_point: float) -> None:
        """
        Not supported: the towing tank cannot rewind.

        Raises:
            RuntimeError: Always.
        """

        raise RuntimeError("Rewind is not supported by the towing tank (RosSync).")


class RosSyncBridge:
    """
    Connection to the towing tank (or the FastTime server) through ManagedRosSync,
    a TCP client of the tank's RosSync server autopilot.

    Thin on purpose: it keeps the latest position message as a RosSyncSample (raw
    IShip conventions), exposes the own-ship interface for commands, and a
    math_model proxy that waits for tank time; RosSyncModel converts to framework
    conventions. Same duck-typed surface as FhSimBridge (ship_model,
    ship_interface, math_model, initial_vessel_state, reset, dispose), so the
    environments' FH-bridge plumbing applies.

    Control periods: the tank's ACS positions the ship and then gives control to
    RosSync (onInitialized); only then are position messages sent. The period
    ends when this client asks for it (release(), ISimulation.stop()) or when the
    tank takes control back, e.g. on a crash course (onEnded, the period's last
    message). One episode is one control period: reset() waits for a new period
    (connecting on the first call), control_ended tells that the tank ended the
    current one.

    Time base: ISimulation.getSimulationTime(), seconds since the tank gave
    control, restarting at 0 every period. Within a period, time going backwards
    or below zero is an error. Every message wakes waiters (SyncApp.onRefresh):
    onUpdate only fires when the message also carries another ship.
    """

    # Slack [s] when comparing a sample time with a target time.
    TIME_TOLERANCE = 1e-4

    # Tank times beyond this [s] are invalid too (a control period lasts minutes).
    MAX_VALID_TIME = 1.0e6

    # Wall-clock deadline of a wait: this factor times the tank time to wait, plus
    # the per-tick timeout.
    MAX_SLOWDOWN = 2.0

    # Maximum wait [s] for the tank to confirm the end of a period after release().
    RELEASE_TIMEOUT = 10.0
    NEUTRAL_HOLD_S = 0.1          # s, rudder/propeller 0 before a forced hand-back (dispose)

    # Interval [s] at which release requests are repeated until the tank confirms:
    # a reply that misses the server's timeout is dropped with its stop request.
    RELEASE_RETRY_INTERVAL = 0.5

    # Interval [s] of progress messages while reset() waits for control.
    PROGRESS_INTERVAL = 30.0

    def __init__(self,
                 ship_model: ShipModel,
                 remote_ip: str = "127.0.0.1",
                 remote_port: int = DEFAULT_ROSSYNC_PORT,
                 control_timeout: float = DEFAULT_CONTROL_TIMEOUT,
                 step_timeout_per_tick: float = 1.0):
        """
        Args:
            ship_model: Ship running in the tank; checked by the environment, does not
                configure the tank.
            remote_ip: Host of the RosSync server (non-empty).
            remote_port: TCP port of the RosSync server.
            control_timeout: Maximum wait [s] in reset() for the tank to give control.
            step_timeout_per_tick: Maximum wait [s] per position message while advancing.

        Raises:
            ValueError: Empty host, non-positive timeouts or a port outside 1..65535.
        """

        if not str(remote_ip).strip():
            raise ValueError("remote_ip must not be empty.")
        if not (control_timeout > 0.0 and step_timeout_per_tick > 0.0):
            raise ValueError(f"Timeouts must be positive, got control_timeout={control_timeout}, "
                             f"step_timeout_per_tick={step_timeout_per_tick}.")
        if (isinstance(remote_port, bool) or not isinstance(remote_port, numbers.Integral)
                or not 0 < remote_port <= 65535):
            raise ValueError(f"remote_port must be an integer in 1..65535, got {remote_port!r}.")

        self._ship_model = ship_model
        self._remote = (str(remote_ip), int(remote_port))
        self._control_timeout = float(control_timeout)

        # Created lazily in _connect(), after the DLL is loaded.
        self._app = None

        # Shared between the .NET handler thread and the agent thread (guarded by _cond).
        self._cond = threading.Condition()
        self._clear_connection_state()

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
        Store the value (ignored: the tank positions the ship itself).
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
            RuntimeError: If no message has been received in this period yet.
        """

        with self._cond:
            if self._latest_state is None:
                raise RuntimeError("No RosSync position message received yet. Call reset() first.")
            return self._latest_state.OwnShipItf

    @property
    def has_control(self) -> bool:
        """
        True while the period claimed by the last reset() lasts.
        """

        with self._cond:
            return self._in_control and self._claimed_period == self._period > 0

    @property
    def control_ended(self) -> bool:
        """
        True once the period claimed by the last reset() has ended (onEnded).
        """

        with self._cond:
            return self._claimed_period > 0 and not (self._in_control and self._claimed_period == self._period)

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
        Start an episode: connect on the first call, end a period this client still
        holds (release()), then block until the tank gives control again and the
        period's first message has arrived. Never rewinds. At the handover the
        commands are set to the measured rudder angles and propeller rates, so
        nothing changes on the ship until the caller sets new ones. Waits in short
        slices with a progress message every PROGRESS_INTERVAL seconds.

        Args:
            time_point: Ignored (no rewind).

        Raises:
            RuntimeError: Loading fails, the tank does not confirm the end of a
                period still held, does not give control within control_timeout,
                the own ship has no rudder or propeller control, or the handler failed.
        """

        if not self._connected:
            self._connect()
        if self.has_control:
            self.release()
            if not self.wait_for_release(self.RELEASE_TIMEOUT):
                raise RuntimeError(
                    f"The tank did not confirm the end of control period {self._claimed_period} within "
                    f"{self.RELEASE_TIMEOUT}s: this client still steers the ship. Stop the run in the tank."
                )

        def given():
            """
            A new period with its first message, or a handler failure (call with _cond held).
            """

            return self._handler_error is not None or (
                self._in_control and self._period > self._claimed_period and self._latest_sample is not None)

        start = time.monotonic()
        next_progress = start + self.PROGRESS_INTERVAL
        with self._cond:
            while not given():
                now = time.monotonic()
                if now - start >= self._control_timeout:
                    break
                if now >= next_progress:
                    self._logger.info("RosSync: still waiting for the tank to give control (%.0f s).", now - start)
                    next_progress += self.PROGRESS_INTERVAL
                self._cond.wait(timeout=min(1.0, self._control_timeout - (now - start)))
            self._raise_handler_error()
            if not given():
                raise RuntimeError(
                    f"The tank did not give control to RosSync within {self._control_timeout}s "
                    f"({self._remote[0]}:{self._remote[1]}). Is the server running, with a run "
                    f"left that uses the rossyncserver autopilot?"
                )
            self._claimed_period = self._period

        ship = self.ship_interface
        n_rudders = ship.getRudderControls().Count
        n_propellers = ship.getPropellerControls().Count
        if n_rudders == 0 or n_propellers == 0:
            raise RuntimeError(
                f"RosSync own ship has {n_rudders} rudder and {n_propellers} propeller controls: "
                f"the sensor names do not match the server's sensor suffixes."
            )
        self._math_model.resync()
        self._logger.info("RosSync: control period %d started (%d rudder(s), %d propeller(s)).",
                          self._claimed_period, n_rudders, n_propellers)

    def engage(self) -> None:
        """
        Make this client's commands active (the default after connecting).
        """

        self.ship_interface.setEngage(True)

    def release(self) -> None:
        """
        Ask the tank to end the claimed period and take control back
        (ISimulation.stop(), sent with the next reply). No-op without control.

        Checked and requested under the lock that onEnded also takes: a request
        can never outlive the period's last message and end the next period.
        """

        with self._cond:
            if self._in_control and self._claimed_period == self._period > 0:
                self._latest_state.SimItf.stop()

    def wait_for_release(self, timeout: float) -> bool:
        """
        Wait up to timeout [s] for the end of the claimed period, repeating the
        release request every RELEASE_RETRY_INTERVAL seconds (a reply that misses
        the server's timeout is dropped with its request).

        Returns:
            True if the period has ended, False on timeout (logged).
        """

        def ended():
            """
            Claimed period over (call with _cond held).
            """

            return not (self._in_control and self._claimed_period == self._period)

        now = time.monotonic()
        deadline = now + timeout
        next_retry = now + self.RELEASE_RETRY_INTERVAL
        with self._cond:
            while not ended():
                now = time.monotonic()
                if now >= deadline:
                    break
                if now >= next_retry:
                    self._latest_state.SimItf.stop()
                    next_retry = now + self.RELEASE_RETRY_INTERVAL
                self._cond.wait(timeout=min(next_retry, deadline) - now)
            done = ended()
        if not done:
            self._logger.warning("RosSync: the tank did not confirm the end of control period %d within %.1fs.",
                                 self._claimed_period, timeout)
        return done

    def _command_neutral(self) -> None:
        """
        Best effort before a forced hand-back (dispose, e.g. after an error): rudder
        0 and propeller 0, held NEUTRAL_HOLD_S of wall-clock time so they reach the
        tank in replies before the stop request. Failures are logged.
        """

        try:
            ship = self.ship_interface
            for rudder in ship.getRudderControls():
                rudder.setDesiredAngle(0.0)
            for propeller in ship.getPropellerControls():
                propeller.setDesiredRPS(0.0)
        except Exception as exc:  # .NET exceptions; the hand-back must go on
            self._logger.warning("RosSyncBridge: commanding rudder/propeller 0 failed: %s", exc)
            return
        time.sleep(self.NEUTRAL_HOLD_S)

    def dispose(self) -> None:
        """
        End a period this client still holds, disconnect and unsubscribe (idempotent).
        """

        if self._connected:
            try:
                if self.has_control:
                    try:
                        self._command_neutral()
                    finally:   # also after a second Ctrl+C during the neutral hold
                        self.release()
                        self.wait_for_release(self.RELEASE_TIMEOUT)
            except Exception as exc:  # .NET exceptions; disposal must go on
                self._logger.warning("RosSyncBridge: releasing control failed: %s", exc)

        app, self._app = self._app, None
        self._connected = False
        self.math_model_initialized = False
        if app is not None:
            for name, handler in (("onInitialized", self._on_initialized), ("onRefresh", self._on_refresh),
                                  ("onEnded", self._on_ended)):
                try:
                    event = getattr(app, name)
                    event -= handler
                except Exception as exc:  # .NET exceptions; disposal must go on
                    self._logger.warning("RosSyncBridge: unsubscribing %s failed: %s", name, exc)
            try:
                app.Dispose()   # stops the TCP client
            except Exception as exc:  # .NET exceptions; disposal must go on
                self._logger.warning("RosSyncBridge: disposing ManagedRosSync failed: %s", exc)
        with self._cond:
            self._clear_connection_state()

    def __repr__(self):
        """
        Return "RosSync".
        """

        return "RosSync"

    # ---- Time base used by the math-model proxy ------------------------------

    def current_time(self) -> float:
        """
        Simulation time [s] of the latest position message, since the tank gave control.

        Raises:
            RuntimeError: If no message has been received yet, or the handler failed.
        """

        return self.latest_sample().time

    def wait_until(self, target_time: float, timeout_per_tick: float) -> None:
        """
        Block until a message with time >= target_time (within TIME_TOLERANCE), or
        until the claimed period ends (returns early; see control_ended).

        Raises:
            RuntimeError: No message within timeout_per_tick, the tank time not
                reaching target_time within the wall-clock deadline (frozen or slow
                time), or a handler failure.
        """

        def period_over():
            """
            Claimed period ended (call with _cond held).
            """

            return not (self._in_control and self._claimed_period == self._period)

        with self._cond:
            self._raise_handler_error()
            if self._latest_sample is None:
                raise RuntimeError("No RosSync position message received yet. Call reset() first.")
            start_time = self._latest_sample.time
            deadline = time.monotonic() + self.MAX_SLOWDOWN * max(0.0, target_time - start_time) + timeout_per_tick
            while not period_over() and self._latest_sample.time < target_time - self.TIME_TOLERANCE:
                seen = self._message_count
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise RuntimeError(
                        f"RosSync tank time reached {self._latest_sample.time:.3f}s, not {target_time:.3f}s, "
                        f"within the wall-clock deadline: simulation time frozen or the server too slow."
                    )
                arrived = self._cond.wait_for(
                    lambda: self._message_count != seen or self._handler_error is not None or period_over(),
                    timeout=min(timeout_per_tick, remaining))
                self._raise_handler_error()
                if not arrived and remaining > timeout_per_tick:
                    raise RuntimeError(
                        f"No RosSync position message within {timeout_per_tick}s while waiting for "
                        f"t={target_time:.3f}s (at {self._latest_sample.time:.3f}s). The server is "
                        f"paused, disconnected or below the expected rate."
                    )

    # ---- Internals ------------------------------------------------------------

    def _clear_connection_state(self) -> None:
        """
        Forget all per-connection state (call with _cond held, or in __init__).
        """

        self._period = 0             # control periods seen on this connection
        self._claimed_period = 0     # period of the current episode (0: none yet)
        self._in_control = False     # between onInitialized and onEnded
        self._handler_error: Optional[BaseException] = None
        self._clear_period_state()

    def _clear_period_state(self) -> None:
        """
        Forget the messages of the previous period (call with _cond held).
        """

        self._latest_state = None
        self._latest_sample: Optional[RosSyncSample] = None
        self._message_count = 0
        # Wall-clock time base of this period, once the tank's simulation time is invalid.
        self._wall_time_base: Optional[float] = None

    def _raise_handler_error(self) -> None:
        """
        Re-raise a failure of the .NET-thread handler on the caller's thread (call with _cond held).
        """

        if self._handler_error is not None:
            raise RuntimeError("RosSync message handler failed.") from self._handler_error

    @staticmethod
    def _sample_from_state(state) -> RosSyncSample:
        """
        RosSyncSample from a RosState through the public IShip and ISimulation interfaces.
        """

        ship = state.OwnShipItf
        t = float(state.SimItf.getSimulationTime())
        position = ship.getShipPosition()
        velocity = ship.getShipVelocityOverGround()
        return RosSyncSample(t, float(position.X), float(position.Y), float(ship.getShipHeading()),
                             float(velocity.X), float(velocity.Y), float(ship.getShipYawRate()))

    def _connect(self) -> None:
        """
        Load ManagedRosSync, subscribe and start the TCP client. Does not wait:
        messages only come once the tank gives control. Before starting, the
        message-handling path runs once on the client's own (empty) state, so its
        one-off start-up cost does not delay the reply to the first message (the
        server waits 100 ms for it).

        Raises:
            RuntimeError: If loading or starting fails.
        """

        _load_sync_app()
        with self._cond:
            self._clear_connection_state()
        try:
            app = _SyncApp()
            self._app = app
            self._sample_from_state(app.State)
            app.State.OwnShipItf.getRudderControls()
            app.State.OwnShipItf.getPropellerControls()
            app.onInitialized += self._on_initialized
            app.onRefresh += self._on_refresh
            app.onEnded += self._on_ended
            # ManagedRosSync is a TCP client: the local host/port arguments are not used.
            app.Connect(self._remote[0], self._remote[1], "", 0, True)
            app.Start()
        except BaseException:
            self.dispose()
            raise

        self._connected = True
        self.math_model_initialized = True
        self.initialize_math_model = False
        self._logger.info("RosSync client started for %s:%d; waiting for the tank to give control.",
                          self._remote[0], self._remote[1])

    # ---- Event handlers (fire on a .NET thread, in this order per message) ----

    def _on_initialized(self, sender, state) -> None:
        """
        First message of a control period (before onRefresh and before the reply):
        start a new period and set the commands to the measured actuator values,
        so the first replies neither repeat the previous episode's last commands
        nor send none. The simulation time is not valid yet here.
        """

        try:
            ship = state.OwnShipItf
            for rudder in ship.getRudderControls():
                rudder.setDesiredAngle(float(rudder.getActualAngle()))
            for propeller in ship.getPropellerControls():
                propeller.setDesiredRPS(float(propeller.getActualRPS()))
        except BaseException as exc:
            self._store_error(exc)
        with self._cond:
            self._period += 1
            self._in_control = True
            self._clear_period_state()
            self._cond.notify_all()

    def _on_refresh(self, sender, state) -> None:
        """
        Store a snapshot of the message and wake waiters. Never raises into .NET:
        a failure (also time going backwards or negative) is kept and re-raised on
        the agent thread.
        """

        try:
            sample = self._sample_from_state(state)
            t = sample.time
        except BaseException as exc:
            self._store_error(exc)
            return

        with self._cond:
            if self._wall_time_base is None and (not math.isfinite(t) or t < -self.TIME_TOLERANCE
                                                 or t > self.MAX_VALID_TIME):
                # The tank's simulation time is invalid: messages without another ship do
                # not update it (real towing tank, 16 Dec 2026). The tank runs in real
                # time, so time the period with the wall clock since its first message
                # (continuing from the last valid tank time, if any).
                previous = 0.0 if self._latest_sample is None else self._latest_sample.time
                self._wall_time_base = time.monotonic() - previous
                self._logger.warning("RosSync: the tank's simulation time is invalid (%.3f s); timing control "
                                     "period %d with the wall clock instead (real-time tank).", t, self._period)
            if self._wall_time_base is not None:
                t = time.monotonic() - self._wall_time_base
                sample = sample._replace(time=t)
            if not math.isfinite(t) or t < -self.TIME_TOLERANCE:
                error = RuntimeError(f"RosSync simulation time {t:.3f}s is invalid.")
            elif self._latest_sample is not None and t < self._latest_sample.time - self.TIME_TOLERANCE:
                error = RuntimeError(f"RosSync time went backwards by {self._latest_sample.time - t:.3f}s "
                                     f"within control period {self._period}.")
            else:
                error = None
            if error is not None:
                if self._handler_error is None:
                    self._handler_error = error
                    self._logger.error("RosSync message handler failed: %s (last time %s, message %d).", error,
                                       None if self._latest_sample is None else f"{self._latest_sample.time:.3f}s",
                                       self._message_count)
                self._cond.notify_all()
                return
            self._latest_state = state
            self._latest_sample = sample
            self._message_count += 1
            self._cond.notify_all()

    def _on_ended(self, sender, state) -> None:
        """
        Last message of a control period (after onRefresh): the tank has taken control back.
        """

        with self._cond:
            self._in_control = False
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
