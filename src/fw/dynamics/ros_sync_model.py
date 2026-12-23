import math
import numbers
import logging
import numpy as np

from typing import Optional, Tuple
from fw.ships.vessel_state import VesselState
from fw.ships.ship_specs import ShipSpecifications
from fw.dynamics.dynamics_model import DynamicsBase
from fw.simulators.ros_sync_bridge import ROS_SYNC_BRIDGE_KEYS

logger = logging.getLogger(__name__)


# Required model keys of the 'ros_sync_config' dict (no defaults: both are properties
# of the tank setup that a wrong guess would silently get wrong).
ROS_SYNC_MODEL_KEYS = frozenset({"rudder_sign", "tank_max_rpm"})
# Optional ros_sync_config keys of RosSyncModel (default when absent or None).
ROS_SYNC_MODEL_OPTIONAL_KEYS = frozenset({"max_propeller_value"})


def ros_sync_model_kwargs(ros_sync_config: dict) -> dict:
    """
    RosSyncModel keyword arguments (rudder_sign, tank_max_rpm and optionally
    max_propeller_value) from a 'ros_sync_config' dict.

    Raises:
        ValueError: A required key is missing or None, or a key is unknown.
    """

    known = ROS_SYNC_MODEL_KEYS | ROS_SYNC_MODEL_OPTIONAL_KEYS | ROS_SYNC_BRIDGE_KEYS
    unknown = set(ros_sync_config) - known
    if unknown:
        raise ValueError(f"Unknown ros_sync_config keys {sorted(unknown)}; known: {sorted(known)}.")
    missing = sorted(k for k in ROS_SYNC_MODEL_KEYS if ros_sync_config.get(k) is None)
    if missing:
        raise ValueError(f"ros_sync_config needs {missing} for Model.ROS_SYNC (see RosSyncModel).")
    kwargs = {key: ros_sync_config[key] for key in ROS_SYNC_MODEL_KEYS}
    kwargs.update({key: ros_sync_config[key] for key in ROS_SYNC_MODEL_OPTIONAL_KEYS
                   if ros_sync_config.get(key) is not None})
    return kwargs


def _wrap_pi(angle: float) -> float:
    """
    Angle [rad] wrapped to [-pi, pi).
    """

    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def ros_to_env_pose(x: float, y: float, psi_deg: float) -> Tuple[float, float, float]:
    """
    RosSync pose to the framework frame. ManagedRosSync's IShip uses the FH IShip
    convention (y to port, z up, heading counter-clockwise from +x), which is the
    framework's: the RosSync server autopilot converts the tank frame (y to
    starboard, clockwise) with rossyncserver_signs_xyz = 1 -1 -1 (FastTimeOstend
    release of 2026-12-04).

    Returns:
        (x [m], y [m], heading [rad] in [-pi, pi)).
    """

    return float(x), float(y), _wrap_pi(math.radians(float(psi_deg)))


def ros_to_env_velocity(u: float, v: float, yaw_rate_deg: float) -> Tuple[float, float, float]:
    """
    RosSync ship-fixed velocities to the framework's body frame.

    ManagedRosSync's ship-fixed velocity is x forward, y port, and the yaw rate is
    the heading's rate (counter-clockwise), as in the framework (see
    fw.ships.vessel_state and ros_to_env_pose); only the units change.

    Returns:
        (u [m/s], v [m/s], r [rad/s]).
    """

    return float(u), float(v), math.radians(float(yaw_rate_deg))


class RosSyncModel(DynamicsBase):
    """
    Dynamics of the towing-tank model, driven through RosSyncBridge.

    step() sends the rudder angle and propeller rate, waits dt seconds of tank time
    and reads one message back: its body-fixed velocities are returned and its
    position and heading are kept for ShipSimulator (last_step_pose()), so pose and
    velocities of a step come from the same message. RosSync reports in the IShip
    convention, the framework's frame, at model scale (see ros_to_env_pose /
    ros_to_env_velocity).
    When the tank takes control back during a step, step() returns at once with
    the last state (see RosSyncBridge.control_ended).

    Commands:
      - Rudder: setDesiredAngle(rudder_sign * angle [deg]); rudder_sign = +1 if a
        positive RosSync rudder angle turns the ship to port. In the IShip
        convention a positive angle turns to starboard, so rudder_sign = -1.
      - Propeller: the RosSync value is a fraction of the tank's maximum propeller
        rate, so thrust (n / n_max_rpm, as for UGentB01Surrogate) is sent as
        thrust * n_max_rpm / tank_max_rpm, clipped to +-max_propeller_value (default 1; logged once).
    The rudder and propeller sensors (same RosSync conventions) map back the same
    way (measured_actuators), so an episode can start from the tank's actuators.

    The tank has no wind, current or UKC for the framework: PySimTowingTankEnv
    refuses wind and current, get_ukc() raises and no steady thrust is derived.
    """

    models_own_wind_current: bool = False
    supports_environment_model: bool = False

    def __init__(self, ship_spec: ShipSpecifications, ros_engine, rudder_sign: float,
                 n_max_rpm: float, tank_max_rpm: float, max_propeller_value: float = 1.0):
        """
        Args:
            ship_spec: Vessel specifications.
            ros_engine: RosSyncBridge (ship_interface, math_model).
            rudder_sign: +1.0 or -1.0, see the class docstring.
            n_max_rpm: Propeller rate [rpm] at thrust 1.0 in the policy's training model.
            tank_max_rpm: Maximum propeller rate [rpm] of the tank model (RosSync value 1.0).
            max_propeller_value: Largest |RosSync propeller value| that this model
                commands, in (0, 1] (e.g. a limit agreed with the tank operator); 1.0 =
                the tank's maximum. Only the command sent is capped: the env's thrust
                is not, and RosSyncBridge's handover echo of the measured propeller
                is clipped to [-1, 1] only.

        Raises:
            ValueError: rudder_sign not +-1, a non-positive / non-finite rpm, or
                max_propeller_value outside (0, 1].
        """

        if isinstance(rudder_sign, bool) or rudder_sign not in (1.0, -1.0):
            raise ValueError(f"rudder_sign must be +1.0 or -1.0, got {rudder_sign!r}.")
        for name, value in (("n_max_rpm", n_max_rpm), ("tank_max_rpm", tank_max_rpm)):
            if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                    or not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"{name} must be a positive finite number, got {value!r}.")
        if (isinstance(max_propeller_value, bool) or not isinstance(max_propeller_value, numbers.Real)
                or not math.isfinite(max_propeller_value) or not 0.0 < max_propeller_value <= 1.0):
            raise ValueError(f"max_propeller_value must be in (0, 1], got {max_propeller_value!r}.")

        self.ship_spec: ShipSpecifications = ship_spec
        self._engine = ros_engine
        self.rudder_sign = float(rudder_sign)
        self.n_max_rpm = float(n_max_rpm)
        self.tank_max_rpm = float(tank_max_rpm)
        self.max_propeller_value = float(max_propeller_value)
        self._warned_propeller_clip = False
        # (x, y, heading) of the message step() last read (last_step_pose()).
        self._last_step_pose: Optional[Tuple[float, float, float]] = None

    def propeller_command(self, thrust: float) -> float:
        """
        RosSync propeller value (fraction of the tank's maximum rate) for a thrust
        command, clipped to [-max_propeller_value, max_propeller_value]; the first
        clip is logged.
        """

        value = float(thrust) * self.n_max_rpm / self.tank_max_rpm
        cap = self.max_propeller_value
        clipped = min(max(value, -cap), cap)
        if clipped != value and not self._warned_propeller_clip:
            logger.warning("RosSyncModel: propeller value %.4f (thrust %.4f x %.0f / %.0f rpm) clipped to %.3f, "
                           "the maximum sent (max_propeller_value). Further clips are not logged.",
                           value, thrust, self.n_max_rpm, self.tank_max_rpm, clipped)
            self._warned_propeller_clip = True
        return clipped

    def rudder_command_deg(self, rudder_angle: float) -> float:
        """
        RosSync rudder angle [deg] for a framework rudder angle [rad] (positive = port turn).
        """

        return self.rudder_sign * math.degrees(float(rudder_angle))

    def step(
        self,
        state: VesselState,
        rudder_angle: float,
        thrust: float,
        dt: float,
        enable_rudder_angle_scaling: Optional[bool] = False,
    ) -> Tuple[float, float, float]:
        """
        Send the commands, wait dt seconds of tank time and return (u, v, r).

        Args:
            state: Unused (the tank keeps its own state).
            rudder_angle: Rudder angle [rad], positive = turn to port.
            thrust: Propeller-rate command n / n_max_rpm.
            dt: Step [s], waited for in tank time.
            enable_rudder_angle_scaling: Unused: the angle is sent in degrees.

        Returns:
            (u [m/s], v [m/s], r [rad/s]) measured after the step; the same message's
            pose is kept for last_step_pose().
        """

        self.send_commands(rudder_angle, thrust)
        self._engine.math_model.simulateSeconds(dt)
        x, y, heading, u, v, r = self.read_state()
        self._last_step_pose = (x, y, heading)
        return u, v, r

    def last_step_pose(self) -> Tuple[float, float, float]:
        """
        (x [m], y [m], heading [rad]) of the message the last step() read, so it
        matches the velocities step() returned; the latest message's pose
        (read_pose()) before the first step.
        """

        if self._last_step_pose is None:
            return self.read_pose()
        return self._last_step_pose

    def send_commands(self, rudder_angle: float, thrust: float) -> None:
        """
        Set the desired rudder angle [rad, positive = port turn] on every rudder and
        the propeller-rate command (n / n_max_rpm) on every propeller.

        Raises:
            ValueError: A non-finite command (e.g. a NaN policy output); nothing is sent.
        """

        if not (math.isfinite(float(rudder_angle)) and math.isfinite(float(thrust))):
            raise ValueError(f"Refusing to send a non-finite command to the tank: rudder {rudder_angle!r} rad, "
                             f"thrust {thrust!r}.")
        ship = self._engine.ship_interface
        rudder_deg = self.rudder_command_deg(rudder_angle)
        for rudder in ship.getRudderControls():
            rudder.setDesiredAngle(rudder_deg)
        propeller_value = self.propeller_command(thrust)
        for propeller in ship.getPropellerControls():
            propeller.setDesiredRPS(propeller_value)

    def measured_actuators(self) -> Tuple[float, float]:
        """
        The tank's actual (rudder angle [rad, positive = port turn], thrust n / n_max_rpm),
        averaged over the rudders and propellers, unclipped.

        Raises:
            ValueError: A sensor reports a non-finite value.
        """

        ship = self._engine.ship_interface
        rudders_deg = [float(r.getActualAngle()) for r in ship.getRudderControls()]
        fractions = [float(p.getActualRPS()) for p in ship.getPropellerControls()]
        if not all(math.isfinite(value) for value in rudders_deg + fractions):
            raise ValueError(f"The tank reports non-finite actuator values: rudders {rudders_deg} deg, "
                             f"propellers {fractions}.")
        rudder = self.rudder_sign * math.radians(sum(rudders_deg) / len(rudders_deg))
        thrust = (sum(fractions) / len(fractions)) * self.tank_max_rpm / self.n_max_rpm
        return rudder, thrust

    def read_pose(self) -> Tuple[float, float, float]:
        """
        (x [m], y [m], heading [rad]) of the latest message, framework conventions.
        """

        x, y, heading, _, _, _ = self.read_state()
        return x, y, heading

    def read_state(self) -> Tuple[float, float, float, float, float, float]:
        """
        (x, y, heading, u, v, r) of the latest message (one snapshot), framework conventions.
        """

        sample = self._engine.latest_sample()
        x, y, heading = ros_to_env_pose(sample.x, sample.y, sample.psi_deg)
        u, v, r = ros_to_env_velocity(sample.u, sample.v, sample.yaw_rate_deg)
        return x, y, heading, u, v, r

    def get_ukc(self, pos: Optional[np.ndarray]):
        """
        Not available from the tank.

        Raises:
            NotImplementedError: Always.
        """

        raise NotImplementedError("The towing tank (RosSync) provides no under-keel clearance.")
