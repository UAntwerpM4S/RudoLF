"""
Shared default framework positions used by local replay environments.
"""

DEFAULT_FRAMEWORK_SHIP_POS = (2245.0, -47.0)
DEFAULT_FRAMEWORK_TARGET_POS = (-1559.0, 11990.0)

# Towing-tank routes (framework frame: y positive to port). Each entry: trajectory
# CSV, start, target; the start and target are the CSV's first and last rows.
# bell, straight and step start at the FastTime handover of B01_unified.config
# (run start (35, +5) in the tank frame, y to starboard, is (35, -5) here) and stay
# inside the tank's control limits. "training" is Marco's training route (x 0..140,
# S-bends between y -5 and +5, ending at (140, -3)): simulation only, since it runs
# past the tank's control limits (x 119); PySimTowingTankEnv refuses it with
# Model.ROS_SYNC.
TOWING_TANK_ROUTES = {
    "bell": ("trajectory_checkpoints_towing_tank.csv", (35.0, -5.0), (85.0, -5.0)),
    "straight": ("trajectory_checkpoints_towing_tank_straight.csv", (35.0, -5.0), (85.0, -5.0)),
    "step": ("trajectory_checkpoints_towing_tank_step.csv", (35.0, -5.0), (85.0, -3.0)),
    "training": ("trajectory_checkpoints_towing_tank_training.csv", (0.0, -5.0), (140.0, -3.0)),
}
# Routes that can be sailed in the towing tank (Model.ROS_SYNC).
TOWING_TANK_TANK_ROUTES = ("bell", "straight", "step")
TOWING_TANK_DEFAULT_ROUTE = "bell"

TOWING_TANK_SHIP_POS = TOWING_TANK_ROUTES[TOWING_TANK_DEFAULT_ROUTE][1]
TOWING_TANK_TARGET_POS = TOWING_TANK_ROUTES[TOWING_TANK_DEFAULT_ROUTE][2]
