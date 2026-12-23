import numpy as np
import gymnasium as gym

from typing import Optional


class BaseEnv(gym.Env):
    """
    Common Gymnasium base for all framework environments: shared settings, identity and hooks.
    """

    def __init__(self, render_mode=None):
        """
        Args:
            render_mode (str, optional): Rendering mode.
        """

        super().__init__()

        self._initial_speed = 0.0
        self._initial_thrust = None
        self._render_mode = render_mode
        self._smoothing_enabled = False
        self._rudder_angle_scaling_enabled = False
        self._env_name = self.type_name
        self._sub_environments = {}
        self._training_name = None


    @property
    def env_name(self):
        """
        str: Name of the environment instance.
        """

        return self._env_name


    @env_name.setter
    def env_name(self, value):
        """
        Set the environment name.
        """

        self._env_name = value


    @property
    def initial_speed(self):
        """
        float: Initial vessel speed at reset.
        """

        return self._initial_speed


    @initial_speed.setter
    def initial_speed(self, value):
        """
        Set the initial surge speed [m/s], applied on the next reset().

        Raises:
            ValueError: If value is not a finite, non-negative speed, or the env
                refuses it (_check_initial_speed).
        """

        # "not (a <= x < b)" also rejects NaN
        if not 0.0 <= value < float("inf"):
            raise ValueError(f"initial_speed must be a finite, non-negative speed, got {value}.")
        self._check_initial_speed(float(value))
        self._initial_speed = float(value)


    @property
    def initial_thrust(self):
        """
        float | None: Thrust the actuators start an episode with, in thrust
        units ([min_thrust, max_thrust], checked by the PySim envs when set and at
        reset). None (the default):
        the thrust that holds initial_speed, else min_thrust. Only the PySim
        environments use it; AirSimEnv ignores it.
        """

        return self._initial_thrust


    @initial_thrust.setter
    def initial_thrust(self, value):
        """
        Set the start thrust (thrust units) or None, applied on the next reset().

        Raises:
            ValueError: If value is not None and not a finite number, or the env
                refuses it (_check_initial_thrust).
        """

        if value is not None and not np.isfinite(value):
            raise ValueError(f"initial_thrust must be a finite thrust or None, got {value}.")
        if value is not None:
            self._check_initial_thrust(float(value))
        self._initial_thrust = None if value is None else float(value)


    def _check_initial_speed(self, value: float) -> None:
        """
        Env-specific check of a new initial_speed [m/s]; accepts every value by default.
        """


    def _check_initial_thrust(self, value: float) -> None:
        """
        Env-specific check of a new initial_thrust; accepts every value by default.
        """


    @property
    def render_mode(self):
        """
        str | None: Active render mode.
        """

        return self._render_mode


    @render_mode.setter
    def render_mode(self, value):
        """
        Set the render mode.
        """

        self._render_mode = value


    @property
    def enable_smoothing(self):
        """
        bool: Whether action smoothing is enabled.
        """

        return self._smoothing_enabled


    @enable_smoothing.setter
    def enable_smoothing(self, value):
        """
        Enable or disable action smoothing.
        """

        self._smoothing_enabled = value


    @property
    def enable_rudder_angle_scaling(self):
        """
        bool: What FH does with a rudder command when its rudder has another
        maximum angle than the framework's max_rudder_angle.

        Example: framework maximum 46.5 deg, FH maximum 75 deg, policy action 1
        (full rudder):
          - False: FH turns its rudder to 46.5 deg (same angle).
          - True: FH turns its rudder to 75 deg (same fraction of the maximum).

        If FH's maximum is the smaller one, False clips the command to FH's
        maximum (logged once).

        Meant for running an agent trained in another simulator (e.g. Fossen) in
        FH: True rescales its rudder action to FH's maximum. No effect if both
        maxima are equal (Myzako 37: 75 deg in both, unless a profile overrides
        max_rudder_angle_deg). Used by FhTabularModel only, and only for rudders,
        not for the Tripoli's azipods. The deprecated FhSimWrapper has the two
        cases swapped.
        """

        return self._rudder_angle_scaling_enabled


    @enable_rudder_angle_scaling.setter
    def enable_rudder_angle_scaling(self, value):
        """
        Enable or disable rudder angle scaling.
        """

        self._rudder_angle_scaling_enabled = value


    @property
    def sub_environments(self):
        """
        Sub-environments (multi-environments only).
        """

        return self._sub_environments


    def neutral_action(self):
        """
        Return a neutral (no-op) action, e.g. zero thrust action and centered rudder.

        Used to keep stepping environments whose episode has already ended.

        Returns:
            np.ndarray: Action matching the action space.

        Raises:
            NotImplementedError: If the subclass does not implement it.
        """

        raise NotImplementedError


    def get_neutral_action(self, env_id: int, action_template):
        """
        Return neutral_action(), or zeros_like(action_template) if not implemented.

        Args:
            env_id (int): Sub-environment index (ignored for single envs).
            action_template: Reference array for the fallback's shape and dtype.

        Returns:
            np.ndarray: Neutral action.
        """

        try:
            return self.neutral_action()
        except NotImplementedError:
            return np.zeros_like(action_template)


    def get_agent_state(self):
        """
        Return this agent's current state (format defined by the subclass).

        Raises:
            NotImplementedError: If the subclass does not implement it.
        """

        raise NotImplementedError


    def set_other_agents_states(self, agent_states):
        """
        Store the states of all other agents.

        Args:
            agent_states (dict): Agent identifier to state.

        Raises:
            NotImplementedError: If the subclass does not implement it.
        """

        raise NotImplementedError


    @property
    def type_name(self):
        """
        str: Class name of the gym implementation (e.g. "PySimEnv").

        Several logical environments can share one class, so do not use this as
        an identity for policy files, metrics keys or config lookups; use
        training_name.
        """

        return type(self).__name__


    @property
    def training_name(self):
        """
        str: Logical identity of this environment.

        The registered wrapper name (e.g. "FhSimEnv", "PySimColavEnv") set by the
        BaseEnvironment wrapper; unique even when wrappers share a gym class. Use
        it for policy file names, metrics keys and similar. Falls back to
        type_name when not set (env built directly, e.g. in tests).
        """

        return self._training_name if self._training_name is not None else self.type_name


    @training_name.setter
    def training_name(self, value):
        """
        Set the logical training identity (registered wrapper name).
        """

        self._training_name = value


    def randomize(self, randomization_scale: Optional[float] = None):
        """
        Apply domain randomization (no-op by default; override in subclasses).

        Args:
            randomization_scale (Optional[float]): Randomization strength.
        """

        pass


    def env_specific_reset(self):
        """
        Hook for subclass-specific reset logic (no-op by default).
        """

        pass
