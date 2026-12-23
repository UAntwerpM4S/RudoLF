import numpy as np

from typing import Optional
from abc import ABC, abstractmethod
from fw.ships.vessel_state import VesselState
from fw.ships.actuator_model import ActuatorModel
from fw.ships.ship_specs import ShipSpecifications


class BaseSimulator(ABC):
    """
    Abstract base class defining a unified simulator interface for vessels.

    Used by control loops and RL environments; standardizes vessel state
    (VesselState), actuator dynamics (ActuatorModel) and fixed-dt stepping.
    Subclasses implement `step`.
    """

    def __init__(self, specs: ShipSpecifications, dt: float):
        """
        Initialize the simulator with vessel specifications and time step.

        Args:
            specs: ShipSpecifications object defining vessel dimensions,
                actuator limits, and kinematic constraints.
            dt: Simulation time step [s]. Must be positive.

        Raises:
            ValueError: If dt <= 0.
        """

        if dt <= 0:
            raise ValueError(f"Time step must be positive, got {dt}")

        self.dt = dt
        self._specs = specs
        self._actuators = ActuatorModel(specs)
        # Initial state
        self._state = VesselState(
            terminated=False,
            truncated=False,
            x=0.0,
            y=0.0,
            heading=0.0,
            u=0.0, v=0.0, r=0.0)

    @property
    def state(self) -> VesselState:
        """
        Get the current vessel state.

        Returns:
            VesselState: Current vessel positions (x, y, heading) in
            earth-fixed frame and body-fixed velocities (u, v, r).
        """

        return self._state

    @property
    def actuators(self) -> ActuatorModel:
        """
        Get the actuator model.

        Returns:
            ActuatorModel: Current actuator dynamics instance, used
            to apply rate limiting, smoothing, and saturation.
        """

        return self._actuators

    def reset(self, state: VesselState, initial_thrust: Optional[float] = None,
              initial_rudder: float = 0.0) -> None:
        """
        Reset the simulator to a specific vessel state.

        This also resets the actuator model: rudder at initial_rudder,
        thrust at initial_thrust (see ActuatorModel.reset).

        Args:
            state: VesselState object defining the initial state
                (position, heading, velocities).
            initial_thrust: Start thrust within [min_thrust, max_thrust];
                None = min_thrust.
            initial_rudder: Start rudder angle [rad] within
                [-max_rudder_angle, max_rudder_angle], positive = turn to
                port; 0.0 = amidships. Not clipped: a value outside the
                limits raises a ValueError.
        """

        self._state = state
        self._actuators.reset(initial_thrust, initial_rudder)

    @abstractmethod
    def step(self, action: np.ndarray, enable_smoothing: bool = False, enable_rudder_angle_scaling: bool = False) -> None:
        """
        Advance the simulation by one time step using a normalized action.

        Args:
            action: Normalized action array [rudder, thrust] in the
                range [-1, 1].
            enable_smoothing: Enable actuator rate limiting and smoothing
                to prevent unrealistic instantaneous changes.
            enable_rudder_angle_scaling: How the rudder is normalized when the
                target simulator has another maximum rudder angle; see
                BaseEnv.enable_rudder_angle_scaling.
        """

        pass
