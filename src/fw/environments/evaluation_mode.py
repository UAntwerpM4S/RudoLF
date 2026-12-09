"""
Evaluation mode of the PySim environments during visualization.

In evaluation mode a PySimEnv starts episodes at its fixed initial_speed and
uses the evaluation target speed (eval_target_speed or target_speed_stretches)
instead of the per-episode training draws (PySimEnv.configure_speed).
"""

from contextlib import contextmanager
from typing import Iterable, Iterator


@contextmanager
def evaluation_mode(envs: Iterable) -> Iterator[None]:
    """
    Put the envs that have an `evaluation_mode` attribute into evaluation mode,
    restoring their previous mode on exit. None entries and other envs are
    skipped. Applies from each env's next reset().
    """

    previous = []
    try:
        for env in envs:
            if env is None or not hasattr(env, "evaluation_mode"):
                continue
            previous.append((env, env.evaluation_mode))
            env.evaluation_mode = True
        yield
    finally:
        for env, mode in reversed(previous):   # an env listed twice gets its first mode back
            env.evaluation_mode = mode
