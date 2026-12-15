"""
Shared default framework positions used by local replay environments.
"""

DEFAULT_FRAMEWORK_SHIP_POS = (2245.0, -47.0)
DEFAULT_FRAMEWORK_TARGET_POS = (-1559.0, 11990.0)

# Towing-tank routes (framework frame: y positive to port), all starting at the
# FastTime handover of B01_unified.config (run start (35, +5) in the tank frame,
# y to starboard, is (35, -5) here). Each entry: trajectory CSV, start, target; the
# start and target are the CSV's first and last rows.
TOWING_TANK_ROUTES = {
    "bell": ("trajectory_checkpoints_towing_tank.csv", (35.0, -5.0), (85.0, -5.0)),
    "straight": ("trajectory_checkpoints_towing_tank_straight.csv", (35.0, -5.0), (85.0, -5.0)),
    "step": ("trajectory_checkpoints_towing_tank_step.csv", (35.0, -5.0), (85.0, -3.0)),
}
TOWING_TANK_DEFAULT_ROUTE = "bell"

TOWING_TANK_SHIP_POS = TOWING_TANK_ROUTES[TOWING_TANK_DEFAULT_ROUTE][1]
TOWING_TANK_TARGET_POS = TOWING_TANK_ROUTES[TOWING_TANK_DEFAULT_ROUTE][2]
