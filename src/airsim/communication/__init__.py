"""
Communication layer between the RL framework and CosysAirSim.

Modules:
    airsim_bridge: Robust connection manager and pass-through control
        adapter with UE5 auto-detection, retry, and health-checks.
    control_mapping: Policy actions and actuator states to UE5 CarControls.
    coord_transform: Bidirectional coordinate mapping between framework-local
        2D coordinates and AirSim (NED) frames.
"""
