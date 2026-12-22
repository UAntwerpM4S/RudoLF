"""
fw.environments.core.world: each env class reads its world's numbers from WORLD.
"""

import dataclasses
import numpy as np
import pytest

from fw.dynamics.dynamics_model import Model
from fw.ships.ship_factory import ShipModel
from fw.environments.core.world import TOWING_TANK, WESTERN_SCHELDT, WESTERN_SCHELDT_LEGACY_COLAV


def test_env_classes_name_their_world():
    """
    The path-following bases set WORLD; the COLAV envs inherit it.
    """

    from fw.environments.py_sim_env import PySimEnv
    from fw.environments.py_sim_colav_env import PySimColavLegacyPolarEnv, PySimColavPolarEnv
    from fw.environments.py_sim_towing_tank import PySimTowingTankEnv
    from fw.environments.py_sim_towing_tank_multiagent import PySimTowingTankMultiAgentEnv

    assert PySimEnv.WORLD is PySimColavPolarEnv.WORLD is WESTERN_SCHELDT
    assert PySimColavLegacyPolarEnv.WORLD is WESTERN_SCHELDT_LEGACY_COLAV
    assert PySimTowingTankEnv.WORLD is PySimTowingTankMultiAgentEnv.WORLD is TOWING_TANK


def test_legacy_colav_world_differs_only_in_its_distance_range():
    """
    The legacy COLAV world is the Western Scheldt with a 10 km distance observation range.
    """

    assert WESTERN_SCHELDT_LEGACY_COLAV.max_checkpoints_distance == 10000
    assert (dataclasses.replace(WESTERN_SCHELDT_LEGACY_COLAV, name=WESTERN_SCHELDT.name,
                                max_checkpoints_distance=WESTERN_SCHELDT.max_checkpoints_distance)
            == WESTERN_SCHELDT)


def test_module_names_follow_the_world():
    """
    The module-level names kept for importers equal their world's values.
    """

    from fw.environments import py_sim_env, py_sim_towing_tank as tank

    assert py_sim_env.CHECKPOINTS_DISTANCE == WESTERN_SCHELDT.checkpoints_distance
    assert py_sim_env.MAP_CUTOFF_LINES == WESTERN_SCHELDT.map_cutoff_lines
    assert tank.CHECKPOINTS_DISTANCE == TOWING_TANK.checkpoints_distance
    assert tank.CROSS_TRACK_HALF_VALUE == TOWING_TANK.cross_track_half_value
    assert tank.TOWING_TANK_DEFAULT_REWARD_WEIGHTS == TOWING_TANK.default_reward_weights
    assert tank.ROS_START_POSITION_TOLERANCE == TOWING_TANK.checkpoint_area_size


def test_a_subclass_with_another_world_uses_its_numbers():
    """
    A subclass that sets another WORLD gets that world's checkpoint lines and target
    circle, without touching module constants.
    """

    from fw.environments.py_sim_towing_tank import PySimTowingTankEnv
    from fw.common.default_positions import TOWING_TANK_ROUTES

    class WideLineTankEnv(PySimTowingTankEnv):
        """
        The towing tank with longer checkpoint lines and a larger target circle.
        """

        WORLD = dataclasses.replace(TOWING_TANK, perpendicular_line_length=4.0, target_area_size=2.0)

    trajectory, start, target = TOWING_TANK_ROUTES["straight"]
    kwargs = dict(start_pos=np.array(start), target_pos=np.array(target), trajectory=trajectory,
                  overall_contour="env_towing_tank.csv", depth_contour="env_towing_tank_depth.csv",
                  dynamics_model=Model.UGENT_B01_SURROGATE, ship_model=ShipModel.B01,
                  ugent_b01_surrogate_config={"ukc_percent": 379})
    tank, wide = PySimTowingTankEnv(**kwargs), WideLineTankEnv(**kwargs)

    def line_length(env):
        """
        Length of the first checkpoint's perpendicular line.
        """

        start_point, end_point = env.checkpoints[0]["perpendicular_line"]
        return float(np.linalg.norm(end_point - start_point))

    assert line_length(tank) == pytest.approx(TOWING_TANK.perpendicular_line_length)
    assert line_length(wide) == pytest.approx(4.0)
    assert tank.checkpoints[-1]["radius"] == pytest.approx(TOWING_TANK.target_area_size)
    assert wide.checkpoints[-1]["radius"] == pytest.approx(2.0)


@pytest.mark.parametrize("variable_size, radius_max", [(False, 20.0), (True, 40.0)])
def test_western_scheldt_colav_settings(variable_size, radius_max):
    """
    PySimColavBaseEnv takes its COLAV numbers from WESTERN_SCHELDT_COLAV; the radius
    range widens only with enable_variable_ship_size.
    """

    from fw.environments.py_sim_colav_env import PySimColavPolarEnv
    from fw.collision_avoidance.scenario_classifier import ScenarioClassifier

    env = PySimColavPolarEnv(enable_variable_ship_size=variable_size)
    assert (env.static_ship_radius_min, env.static_ship_radius_max) == (20.0, radius_max)
    assert (env.os_nominal_speed, env.headon_ts_v_min, env.headon_ts_v_max) == (2.0, 2.0, 2.0)
    assert (env.dynamic_spawn_skip_first_segments, env.dynamic_spawn_skip_last_segments) == (2, 5)
    assert env.headon_lateral_jitter == 0.0 and env.static_ship_lateral_max == 100.0
    assert type(env.scenario_classifier) is ScenarioClassifier


@pytest.mark.parametrize("variable_size", [False, True])
def test_towing_tank_colav_settings(variable_size):
    """
    PySimTowingTankColavBaseEnv takes its COLAV numbers from TOWING_TANK_COLAV; the
    radius range is 2 .. 3 m either way, and it uses the towing-tank classifier.
    """

    from fw.environments.py_sim_towing_tank_multiagent import PySimTowingTankMultiAgentEnv
    from fw.collision_avoidance.towing_tank_scenario_classifier import ScenarioClassifier
    from fw.common.default_positions import TOWING_TANK_ROUTES

    trajectory, start, target = TOWING_TANK_ROUTES["bell"]
    env = PySimTowingTankMultiAgentEnv(render_mode=None, ship_pos=np.array(start), target_pos=np.array(target),
                                       trajectory=trajectory, overall_contour="env_towing_tank.csv",
                                       depth_contour="env_towing_tank_depth.csv",
                                       enable_variable_ship_size=variable_size,
                                       ugent_b01_surrogate_config={"ukc_percent": 379})
    assert (env.static_ship_radius_min, env.static_ship_radius_max) == (2.0, 3.0)
    assert env.headon_ts_v_min == pytest.approx(0.6) and env.headon_ts_v_max == pytest.approx(1.0)
    assert env.overtaking_ts_v_min == 0.3 and env.overtaking_ts_v_max == pytest.approx(0.5)
    assert (env.dynamic_spawn_skip_first_segments, env.dynamic_spawn_skip_last_segments) == (10, 0)
    assert env.headon_lateral_jitter == 2.0 and env.static_ship_lateral_max == 1.0
    assert type(env.scenario_classifier) is ScenarioClassifier


def _tank_colav_env(**kwargs):
    """
    PySimTowingTankMultiAgentEnv on the bell route, B01 surrogate.
    """

    from fw.environments.py_sim_towing_tank_multiagent import PySimTowingTankMultiAgentEnv
    from fw.common.default_positions import TOWING_TANK_ROUTES

    trajectory, start, target = TOWING_TANK_ROUTES["bell"]
    return PySimTowingTankMultiAgentEnv(ship_pos=np.array(start), target_pos=np.array(target), trajectory=trajectory,
                                        overall_contour="env_towing_tank.csv",
                                        depth_contour="env_towing_tank_depth.csv",
                                        ugent_b01_surrogate_config={"ukc_percent": 379}, **kwargs)


def test_polar_settings_per_world():
    """
    The polar envs take range, closeness scale, penalty ramp and evaluation speeds
    from their POLAR_CONFIG; only the tank exposes the frozen path-following slice.
    """

    from fw.environments.py_sim_colav_env import PySimColavPolarEnv

    ws = PySimColavPolarEnv()
    assert (ws.polar_max_range, ws.encounter_range, ws.polar_obs_max) == (750.0, 750.0, pytest.approx(0.3))
    assert (ws.distance_penalty_start, ws.distance_penalty_peak, ws.distance_penalty_max) == (100, 40, 5.0)
    assert not hasattr(ws, "path_following_obs_dim")
    ws.set_evaluation_parameters()
    assert (ws.overtaking_ts_v_min, ws.overtaking_ts_v_max, ws.headon_ts_v_min, ws.headon_ts_v_max) == (1, 1, 2, 2)

    tank = _tank_colav_env(render_mode=None)
    assert (tank.polar_max_range, tank.encounter_range, tank.polar_obs_max) == (100.0, 100.0, pytest.approx(5.0))
    assert (tank.distance_penalty_start, tank.distance_penalty_peak) == (50.0, 5.0)
    one_hot = 4 if tank.include_scenario_one_hot else 0
    assert tank.path_following_obs_dim == tank.observation_space.shape[0] - tank.polar_n_sectors - 1 - one_hot
    tank.set_evaluation_parameters()
    assert (tank.overtaking_ts_v_min, tank.overtaking_ts_v_max) == (0.4, 0.6)
    assert (tank.headon_ts_v_min, tank.headon_ts_v_max) == (0.6, 1.0)


def test_polar_plot_axes_per_world():
    """
    Western Scheldt plots in km; the tank in m, y labelled in the tank frame.
    """

    import matplotlib
    matplotlib.use("Agg")
    from fw.environments.py_sim_colav_env import PySimColavPolarEnv

    ws = PySimColavPolarEnv(render_mode="human")
    ws._initialize_rendering()
    assert ws.ax.get_xlabel() == "X position [km]"
    assert ws.ax.xaxis.get_major_formatter()(2500.0, 0) == "2.5"
    assert not ws.ax.yaxis_inverted()

    tank = _tank_colav_env(render_mode="human")
    tank._initialize_rendering()
    assert tank.ax.get_xlabel() == "X position"
    assert tank.ax.xaxis.get_major_formatter()(2.5, 0) == "2.5"
    assert tank.ax.get_ylabel() == "Y position (tank frame, starboard +)"
    assert tank.ax.yaxis.get_major_formatter()(2.0, 0) == "-2"


def test_navigation_envs_share_the_core():
    """
    PySimEnv and PySimTowingTankEnv inherit the shared methods of ShipNavEnv
    instead of keeping their own copies.
    """

    from fw.environments.nav_env import ShipNavEnv
    from fw.environments.py_sim_env import PySimEnv
    from fw.environments.py_sim_towing_tank import PySimTowingTankEnv

    for cls in (PySimEnv, PySimTowingTankEnv):
        for name in ("bank_segments", "ray_cast_distances_batch", "los_guidance_heading", "render", "__deepcopy__",
                     "reset", "step"):
            assert getattr(cls, name) is getattr(ShipNavEnv, name), (cls.__name__, name)
    assert (PySimEnv.RENDERS_IN_STEP, PySimTowingTankEnv.RENDERS_IN_STEP) == (False, True)


def test_world_values_are_those_of_the_environments_before_the_shared_core():
    """
    Pins the constants the environment modules had before WorldConfig.
    """

    fields = ("checkpoints_distance", "max_checkpoints_distance", "min_grid_pos", "max_grid_pos", "success_reward",
              "checkpoint_area_size", "target_area_size", "target_surge_velocity_ms", "heading_change_threshold",
              "cross_track_termination_multiplier", "cross_track_half_value")
    expected = (
        (WESTERN_SCHELDT, (350, 2000, -11700, 14500, 50.0, 5.0, 7.0, 4.0, np.pi / 2.0, 2.0, 50.0)),
        (WESTERN_SCHELDT_LEGACY_COLAV, (350, 10000, -11700, 14500, 50.0, 5.0, 7.0, 4.0, np.pi / 2.0, 2.0, 50.0)),
        (TOWING_TANK, (14, 20, -10, 150, 50.0, 1.0, 1.0, 0.8, np.pi / 2.0, 2.0, 2.0)),
    )
    for world, values in expected:
        assert tuple(getattr(world, name) for name in fields) == values
