"""
Towing-tank settings stay with the towing-tank envs: reward defaults, the frozen
path-following warm start and its observation width, and the cross-track plot
range. Other envs (Western Scheldt) keep their own. The multi-policy
hyperparameters are shared by all envs (Marco's values).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from fw.collision_avoidance import colav_statistics
from fw.common.default_positions import TOWING_TANK_ROUTES
from fw.configuration.config import DEFAULT_HYPERPARAMETERS, MULTI_POLICY_SINGLE_NAME, get_hyperparameters
from fw.dynamics.dynamics_model import Model
from fw.environments import py_sim_towing_tank as tank
from fw.environments.py_sim_towing_tank import PySimTowingTankEnv
from fw.policies.multi_policy_single_agent import MultiPolicySingleAgent
from fw.reward.reward import Reward
from fw.scheduling.agent_manager import _is_towing_tank_multiagent
from fw.ships.ship_factory import ShipModel


def _tank_env(**kwargs) -> PySimTowingTankEnv:
    """
    Towing-tank env on the default route (B01 surrogate, 379 % UKC).
    """

    trajectory, start, target = TOWING_TANK_ROUTES["bell"]
    return PySimTowingTankEnv(dynamics_model=Model.UGENT_B01_SURROGATE, ship_model=ShipModel.B01,
                              ugent_b01_surrogate_config={"ukc_percent": 379},
                              start_pos=np.array(start), target_pos=np.array(target),
                              overall_contour="env_towing_tank.csv", depth_contour="env_towing_tank_depth.csv",
                              trajectory=trajectory, **kwargs)


def test_reward_defaults_are_the_western_scheldt_ones():
    """
    Reward.DEFAULT_WEIGHTS (used by the Western Scheldt envs) are not the towing tank's.
    """

    assert Reward.DEFAULT_WEIGHTS["forward"] == pytest.approx(-1.25)
    assert Reward.DEFAULT_WEIGHTS["cross_track"] == pytest.approx(-0.05)


def test_towing_tank_env_uses_its_own_reward_defaults_with_overrides():
    """
    The towing-tank env starts from TOWING_TANK_DEFAULT_REWARD_WEIGHTS; reward_weights
    overrides single components.
    """

    assert tank.TOWING_TANK_DEFAULT_REWARD_WEIGHTS == {   # Marco's values (15 Dec 2026)
        "forward": -1.75, "heading_alignment": -0.5, "cross_track": -1.5,
        "rudder_change": 0.0, "rudder_angle": -0.05, "thrust_change": 0.0}
    assert _tank_env().reward_calculator.reward_weights == tank.TOWING_TANK_DEFAULT_REWARD_WEIGHTS
    weights = _tank_env(reward_weights={"cross_track": -1.0}).reward_calculator.reward_weights
    assert weights == {**tank.TOWING_TANK_DEFAULT_REWARD_WEIGHTS, "cross_track": -1.0}


def test_towing_tank_multi_policy_hyperparameters_are_tank_only():
    """
    The towing-tank COLAV env gets Marco's multi-policy hyperparameters (learning
    rate 1e-4) on top of the defaults; the Western Scheldt MultiPolicyColavEnv keeps
    main's defaults.
    """

    from fw.configuration.config import TOWING_TANK_HYPERPARAMETER_OVERRIDES

    defaults = DEFAULT_HYPERPARAMETERS[MULTI_POLICY_SINGLE_NAME]
    assert get_hyperparameters(MULTI_POLICY_SINGLE_NAME) == defaults
    assert get_hyperparameters(MULTI_POLICY_SINGLE_NAME, env_name="MultiPolicyColavEnv") == defaults
    tank = get_hyperparameters(MULTI_POLICY_SINGLE_NAME, env_name="PySimTowingTankMultiAgentEnv")
    assert tank == {**defaults, **TOWING_TANK_HYPERPARAMETER_OVERRIDES[MULTI_POLICY_SINGLE_NAME]}
    assert tank["learning_rate"] == pytest.approx(1e-4)


def test_frozen_path_policy_warm_start_is_for_the_towing_tank_only():
    """
    Only a PySimTowingTankMultiAgentEnv (also wrapped) gets the frozen towing-tank
    path-following policy.
    """

    from fw.environments.py_sim_towing_tank_multiagent import PySimTowingTankMultiAgentEnv

    trajectory, start, target = TOWING_TANK_ROUTES["bell"]
    colav = PySimTowingTankMultiAgentEnv(dynamics_model=Model.UGENT_B01_SURROGATE, ship_model=ShipModel.B01,
                                         ugent_b01_surrogate_config={"ukc_percent": 379},
                                         start_pos=np.array(start), target_pos=np.array(target),
                                         overall_contour="env_towing_tank.csv",
                                         depth_contour="env_towing_tank_depth.csv",
                                         trajectory=trajectory, render_mode=None)
    assert _is_towing_tank_multiagent(colav)
    assert _is_towing_tank_multiagent(SimpleNamespace(gym_env=colav))
    # Its observation starts with the path-following part, which a frozen policy gets.
    assert colav.path_following_obs_dim == _tank_env().observation_space.shape[0]
    assert colav.observation_space.shape[0] > colav.path_following_obs_dim
    assert not _is_towing_tank_multiagent(object())
    assert not _is_towing_tank_multiagent(SimpleNamespace(gym_env=_tank_env()))


def _agent_stub(input_dims, frozen, base_dim):
    """
    Minimal stand-in for MultiPolicySingleAgent._policy_observation.
    """

    return SimpleNamespace(
        policies=[SimpleNamespace(input_dim=d) for d in input_dims],
        frozen_pids=set(frozen),
        policy_labels=[f"p{i}" for i in range(len(input_dims))],
        env=SimpleNamespace(path_following_obs_dim=base_dim),
    )


def test_frozen_path_policy_gets_exactly_the_path_following_part():
    """
    A frozen policy whose width is the env's path_following_obs_dim gets that prefix;
    a policy with the full width gets the full observation.
    """

    agent = _agent_stub(input_dims=(11, 30), frozen={0}, base_dim=11)
    obs = np.arange(30, dtype=np.float32)
    np.testing.assert_array_equal(MultiPolicySingleAgent._policy_observation(agent, obs, 0), obs[:11])
    np.testing.assert_array_equal(MultiPolicySingleAgent._policy_observation(agent, obs, 1), obs)


@pytest.mark.parametrize("input_dims, frozen, base_dim", [
    ((12, 30), {0}, 11),   # policy trained on the old 12-feature observation
    ((11, 30), set(), 11), # not frozen
    ((11, 30), {0}, None), # env without a path-following part
])
def test_other_width_mismatches_are_refused(input_dims, frozen, base_dim):
    """
    A frozen policy of another width, a trainable one, or an env without a known
    path-following part is not fed a cut observation.
    """

    agent = _agent_stub(input_dims=input_dims, frozen=frozen, base_dim=base_dim)
    with pytest.raises(ValueError, match="observation features"):
        MultiPolicySingleAgent._policy_observation(agent, np.zeros(30, dtype=np.float32), 0)


def test_cross_track_plot_range_is_set_by_the_env():
    """
    The towing-tank env narrows the cross-track plot; other envs keep 0..45 m.
    """

    assert PySimTowingTankEnv.CROSS_TRACK_PLOT_YLIM == (0.0, 2.0)
    assert getattr(object(), "CROSS_TRACK_PLOT_YLIM", (0, 45)) == (0, 45)


@pytest.mark.parametrize("distances", [np.array([3.0]), np.array([2.5, 2.5, 2.5]), np.array([1.0, 2.0, 4.0])])
def test_min_distance_pdf_handles_degenerate_distance_sets(tmp_path, distances):
    """
    The minimum-distance PDF plot works for one encounter or identical distances
    (no KDE then) as well as for a normal set (with KDE).
    """

    out = tmp_path / "pdf.png"
    colav_statistics._plot_min_distance_pdf(distances, os_r=0.5, ts_r_min=0.5, ts_r_max=1.0, variable_ts=False,
                                            collision_dist_min=1.0, collision_dist_max=1.5, save_path=str(out))
    assert out.is_file()


def test_visualize_refuses_a_missing_or_unfitting_policy(tmp_path):
    """
    With require_policy (visualize), a missing policy file or one of another
    observation width raises instead of falling back to an untrained policy.
    """

    from fw.configuration.config import PPO_POLICY_NAME, PolicyStrategy
    from fw.configuration.config_profile import ProfileRegistry
    from fw.policies.ppo_policy import PPOPolicy
    from fw.scheduling.agent_manager import AgentManager

    params = {**get_hyperparameters(PPO_POLICY_NAME), "model_dir": str(tmp_path), "num_envs": 1}
    manager = AgentManager(PPO_POLICY_NAME, ProfileRegistry.get("ugent_b01_surrogate_profile"), params)
    env = _tank_env()

    with pytest.raises(FileNotFoundError):
        manager.set_environment(env, PolicyStrategy.REUSE_OTHER_POLICY, "Missing", require_policy=True)

    width = env.observation_space.shape[0]
    PPOPolicy(width + 1, 2).save(str(tmp_path / f"Wide_{PPO_POLICY_NAME}_policy"))
    with pytest.raises(ValueError, match="observation/action size"):
        manager.set_environment(env, PolicyStrategy.REUSE_OTHER_POLICY, "Wide", require_policy=True)

    PPOPolicy(width, 2).save(str(tmp_path / f"Fits_{PPO_POLICY_NAME}_policy"))
    manager.set_environment(env, PolicyStrategy.REUSE_OTHER_POLICY, "Fits", require_policy=True)

    # Without require_policy (training) the fallback stays.
    manager.set_environment(env, PolicyStrategy.REUSE_OTHER_POLICY, "Missing")


def _trajectory_axis(env):
    """
    Axis of MatplotlibRenderer._plot_trajectory for one short episode with env.
    """

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from types import SimpleNamespace
    from fw.postprocessing.matplotlib_renderer import MatplotlibRenderer

    episode = SimpleNamespace(path=np.array([[35.0, 5.0], [60.0, -5.0]]), reward=0.0, collision=False,
                              collision_type=None)
    metrics = SimpleNamespace(mTEI=0.0, MTE=0.0, avg_reward=0.0)
    fig, ax = plt.subplots()
    MatplotlibRenderer._plot_trajectory(ax, [episode], ["tab:blue"], env, "ship_0", metrics)
    fig.canvas.draw()
    return fig, ax


def test_towing_tank_trajectory_plot_is_drawn_as_seen_in_the_tank():
    """
    Towing tank: y (positive to port) points up, labelled in the tank frame
    (y_tank = -y): RudoLF's (35, +5) is drawn at the top and labelled -5.
    """

    import matplotlib.pyplot as plt

    fig, ax = _trajectory_axis(_tank_env())
    try:
        assert not ax.yaxis_inverted()
        assert "tank frame" in ax.get_ylabel()
        formatter = ax.yaxis.get_major_formatter()
        assert formatter(5.0, 0) == "-5" and formatter(-5.0, 0) == "5" and formatter(0.0, 0) == "0"
    finally:
        plt.close(fig)


def test_other_trajectory_plots_keep_main_s_y_axis():
    """
    Envs without PLOT_IN_TANK_FRAME (Western Scheldt) keep main's trajectory axis:
    not inverted, plain "Y position" label.
    """

    from types import SimpleNamespace
    import matplotlib.pyplot as plt

    for env in (None, SimpleNamespace()):
        fig, ax = _trajectory_axis(env)
        try:
            assert not ax.yaxis_inverted()
            assert ax.get_ylabel() == "Y position"
        finally:
            plt.close(fig)


def test_towing_tank_multi_agent_live_view_is_drawn_as_seen_in_the_tank():
    """
    PySimTowingTankMultiAgentEnv's live view follows the trajectory plots: y up,
    labelled in the tank frame.
    """

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from fw.common.default_positions import TOWING_TANK_ROUTES
    from fw.environments.py_sim_towing_tank_multiagent import PySimTowingTankMultiAgentEnv

    trajectory, start, target = TOWING_TANK_ROUTES["bell"]
    env = PySimTowingTankMultiAgentEnv(dynamics_model=Model.UGENT_B01_SURROGATE, ship_model=ShipModel.B01,
                                       ugent_b01_surrogate_config={"ukc_percent": 379}, trajectory=trajectory,
                                       ship_pos=np.array(start), target_pos=np.array(target),
                                       overall_contour="env_towing_tank.csv",
                                       depth_contour="env_towing_tank_depth.csv")
    env.reset(seed=0)
    env._initialize_rendering()
    try:
        assert not env.ax.yaxis_inverted()
        assert "tank frame" in env.ax.get_ylabel()
        assert env.ax.yaxis.get_major_formatter()(5.0, 0) == "-5"
    finally:
        plt.close(env.ax.figure)


def test_towing_tank_single_agent_live_view_is_drawn_as_seen_in_the_tank():
    """
    PySimTowingTankEnv's live view follows the trajectory plots: y up, labelled in the
    tank frame (y_tank = -y, no "-0").
    """

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = _tank_env()
    env.reset(seed=0)
    env._initialize_rendering()
    try:
        assert not env.ax.yaxis_inverted()
        assert env.ax.get_ylabel() == "Y position (tank frame, starboard +)"
        formatter = env.ax.yaxis.get_major_formatter()
        assert (formatter(5.0, 0), formatter(0.0, 0), formatter(-5.0, 0)) == ("-5", "0", "5")
    finally:
        plt.close(env.ax.figure)
