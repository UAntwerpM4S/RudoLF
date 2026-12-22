"""
The towing tank's COLAV-to-path-following handover inputs: only a pass on the correct
(port) side counts, and the classifier gets the TCPA of the target it tracks.
"""

import math
import pytest
import numpy as np

from fw.environments.py_sim_towing_tank_multiagent import PySimTowingTankMultiAgentEnv
from fw.common.default_positions import TOWING_TANK_SHIP_POS, TOWING_TANK_TARGET_POS
from tests.fw.test_ros_sync import _TANK_FILES


def _env():
    """
    Tank COLAV env (UGent B01) starting at 0.6 m/s.
    """

    env = PySimTowingTankMultiAgentEnv(
        render_mode=None, time_step=1.0, max_steps=500, ship_pos=np.array(TOWING_TANK_SHIP_POS),
        target_pos=np.array(TOWING_TANK_TARGET_POS), ugent_b01_surrogate_config={"ukc_percent": 379}, **_TANK_FILES)
    env.initial_speed = 0.6
    return env


def _follow_path(env):
    """
    One step steering along the path; returns whether the episode ended.
    """

    error = math.remainder(env.los_guidance_heading() - env.phys_sim.state.heading, 2 * math.pi)
    _, _, terminated, truncated, _ = env.step(np.array([np.clip(1.5 * error, -1, 1), 0.6], dtype=np.float32))
    return terminated or truncated


@pytest.mark.parametrize("side, correct", [("port", True), ("starboard", False)])
def test_only_a_port_side_pass_counts_for_the_handover(monkeypatch, side, correct):
    """
    In a real encounter with the reported side forced: a starboard pass is a pass and a
    COLREG violation, but not a correct one.
    """

    env = _env()
    env.reset(seed=3)
    for target in env.collision_entities:
        monkeypatch.setattr(target, "ts_side_from_os_perspective", lambda *args, **kwargs: side)
    for _ in range(100):
        ended = _follow_path(env)
        if env._colreg_correct + env._colreg_violations:
            break
        assert not ended
    assert (env._colreg_correct, env._colreg_violations) == ((1, 0) if correct else (0, 1))
    assert env._current_encounter_passed and env._current_encounter_passed_correctly is correct


def test_classifier_gets_the_tcpa_of_the_tracked_target():
    """
    While a target is tracked, the classifier is called with a finite TCPA; without one, with None.
    """

    env = _env()
    env.reset(seed=3)
    classifier, calls = env.scenario_classifier, []
    classify = classifier.classify_path_projected

    def spy(*args, **kwargs):
        """
        Record the encounter state before the call and the TCPA passed.
        """

        calls.append((bool(classifier.encounter_active) and classifier.tracked_ts is not None, kwargs["tcpa"]))
        return classify(*args, **kwargs)

    classifier.classify_path_projected = spy
    for _ in range(60):
        if _follow_path(env):
            break
    tracked = [tcpa for active, tcpa in calls if active]
    assert tracked and all(tcpa is not None and math.isfinite(tcpa) for tcpa in tracked)
    assert all(tcpa is None for active, tcpa in calls if not active)
