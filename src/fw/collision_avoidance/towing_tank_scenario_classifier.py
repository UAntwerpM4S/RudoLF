"""COLREG encounter classification and hybrid-policy handover logic.

The classifier has four policy-facing states:
    0  path-following
    1  head-on
    2  overtaking
    3  crossing-right

A COLAV policy is kept active for the whole encounter.  In particular, losing
sight of the target ship is *not* considered evidence that collision avoidance
has finished.  Handover to path-following is permitted only after:

1. the target has passed on the expected (port) side and the observed CPA is
   above the configured safety margin;
2. the own ship has made a measurable starboard avoidance manoeuvre;
3. the own ship is moving forward, has made route progress, and has stably
   rejoined the planned route with its heading aligned to the route; and
4. no U-turn / excessive turning / significant route backtracking was observed.

The thresholds are constructor arguments so they can be tuned for the vessel
scale and environment.  The defaults are conservative starting values, not
universal nautical limits.
"""

from __future__ import annotations

import math
import numpy as np

from typing import Optional, Sequence, Tuple

SCENARIO_LABELS = ["path-following", "head-on", "overtaking", "crossing-right"]
NUM_SCENARIOS = len(SCENARIO_LABELS)
SCENARIO_INDEX = {label: i for i, label in enumerate(SCENARIO_LABELS)}

# Extended labels are retained for metrics / confusion matrices.  A crossing
# from the own ship's port side is a stand-on situation and uses path-following.
EXTENDED_SCENARIO_LABELS = [
    "path-following", "head-on", "overtaking", "crossing-right", "crossing-left"
]
EXTENDED_SCENARIO_INDEX = {label: i for i, label in enumerate(EXTENDED_SCENARIO_LABELS)}

_BUILDER_TO_CLASSIFIER = {
    "path-following": "path-following",
    "static": "path-following",
    "head-on": "head-on",
    "overtaking": "overtaking",
    "crossing-right": "crossing-right",
    "crossing-left": "path-following",
}

_BUILDER_TO_EXTENDED = {
    "path-following": "path-following",
    "static": "path-following",
    "head-on": "head-on",
    "overtaking": "overtaking",
    "crossing-right": "crossing-right",
    "crossing-left": "crossing-left",
}


def _normalize_angle(angle: float) -> float:
    """Normalize an angle to [-pi, pi)."""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _relative_bearing(
    os_pos: np.ndarray, os_heading: float, ts_pos: np.ndarray
) -> float:
    """Target bearing relative to own-ship heading (CCW / port positive)."""
    delta = np.asarray(ts_pos, dtype=np.float64) - np.asarray(os_pos, dtype=np.float64)
    return _normalize_angle(math.atan2(float(delta[1]), float(delta[0])) - os_heading)


def _safe_float(value, default: float = 0.0) -> float:
    """
    value as a finite float; default if it is not convertible or not finite.
    """

    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return out if math.isfinite(out) else float(default)


class ScenarioClassifier:
    """Classify COLREG encounters and decide when COLAV may hand back control.

    Parameters
    ----------
    classify_range:
        Maximum range at which a *new* target can trigger a COLAV policy.
    forget_range:
        Distance at which a just-completed target is no longer protected from
        immediate reacquisition.  An active encounter is retained regardless
        of bearing and distance until it is completed.
    min_starboard_deviation:
        Minimum starboard-side cross-track excursion (metres) that counts as a
        measurable starboard manoeuvre.  Negative signed cross-track error is
        starboard for the coordinate convention used by this project.
    min_starboard_turn_deg:
        Alternative starboard manoeuvre evidence: minimum clockwise heading
        excursion from the route tangent at encounter start.
    min_cpa_distance:
        Absolute minimum observed separation.  The effective threshold is the
        maximum of this value and the radius-based threshold below.
    cpa_safety_factor, cpa_clearance:
        Effective CPA threshold is at least
        ``factor * (own_ship_radius + target_radius) + clearance``.
    pass_behind_angle_deg:
        Minimum absolute bearing of the target from the bow for the geometric
        pass detection (which also needs it on the port side and receding).
    receding_distance:
        Increase over the minimum observed separation (metres) from which the
        target counts as receding.
    receding_confirm_steps:
        Without a TCPA: number of receding steps (or steps since the pass) that
        confirm the CPA is behind.
    min_post_cpa_time:
        With a TCPA: time after the CPA (seconds) that confirms it is behind.
    recovery_cte:
        Maximum absolute cross-track error for route recovery (metres).
    recovery_heading_tolerance_deg:
        Maximum heading mismatch from the local route tangent at handover.
    recovery_confirm_steps:
        Number of consecutive calls for which all handover conditions must hold.
    min_forward_speed:
        Minimum forward speed projected onto the local route tangent.
    min_forward_progress:
        Minimum route-coordinate progress relative to encounter start.
    max_heading_excursion_deg:
        An excursion beyond this angle from the encounter-start route heading
        marks the encounter as an invalid U-turn / reversal.
    max_cumulative_turn_deg:
        Maximum accumulated absolute yaw change during an encounter.  This
        catches circling even if the final heading happens to point forward.
    max_route_backtrack:
        Maximum backward movement of the route projection before the encounter
        is marked invalid.
    """

    def __init__(
        self,
        classify_range: float = 750.0,
        forget_range: float = 770.0,
        *,
        min_starboard_deviation: float = 0.5,
        min_starboard_turn_deg: float = 3.0,
        min_cpa_distance: float = 1.0,
        cpa_safety_factor: float = 1.5,
        cpa_clearance: float = 1.0,
        pass_behind_angle_deg: float = 95.0,
        receding_distance: float = 1.0,
        receding_confirm_steps: int = 3,
        min_post_cpa_time: float = 1.0,
        recovery_cte: float = 3.0,
        recovery_heading_tolerance_deg: float = 20.0,
        recovery_confirm_steps: int = 5,
        min_forward_speed: float = 0.05,
        min_forward_progress: float = 2.0,
        max_heading_excursion_deg: float = 110.0,
        max_cumulative_turn_deg: float = 170.0,
        max_route_backtrack: float = 8.0,
    ) -> None:
        """
        Store the encounter, hand-back and validity thresholds (see the class docstring)
        and reset the encounter state.
        """

        self.classify_range = float(classify_range)
        self.forget_range = float(forget_range)

        self.min_starboard_deviation = float(min_starboard_deviation)
        self.min_starboard_turn_deg = float(min_starboard_turn_deg)
        self.min_cpa_distance = float(min_cpa_distance)
        self.cpa_safety_factor = float(cpa_safety_factor)
        self.cpa_clearance = float(cpa_clearance)
        self.pass_behind_angle_deg = float(pass_behind_angle_deg)
        self.receding_distance = float(receding_distance)
        self.receding_confirm_steps = max(1, int(receding_confirm_steps))
        self.min_post_cpa_time = max(0.0, float(min_post_cpa_time))
        self.recovery_cte = float(recovery_cte)
        self.recovery_heading_tolerance_deg = float(recovery_heading_tolerance_deg)
        self.recovery_confirm_steps = max(1, int(recovery_confirm_steps))
        self.min_forward_speed = float(min_forward_speed)
        self.min_forward_progress = float(min_forward_progress)
        self.max_heading_excursion_deg = float(max_heading_excursion_deg)
        self.max_cumulative_turn_deg = float(max_cumulative_turn_deg)
        self.max_route_backtrack = float(max_route_backtrack)

        self._seg_starts: Optional[np.ndarray] = None
        self._seg_tangents: Optional[np.ndarray] = None
        self._seg_lengths: Optional[np.ndarray] = None
        self._seg_cumulative: Optional[np.ndarray] = None

        self._last_entities: Optional[list] = None
        self._tracked_ts: Optional[int] = None
        self._tracked_ts_ref = None
        self._completed_target_ids: set[int] = set()

        self._scenario: int = SCENARIO_INDEX["path-following"]
        self._episode_scenario_label: Optional[str] = None
        self._last_geometric_scenario: int = SCENARIO_INDEX["path-following"]
        self._last_geometric_extended: int = EXTENDED_SCENARIO_INDEX["path-following"]

        self._encounter_active = False
        self._encounter_id = 0
        self._encounter_label: Optional[str] = None
        self._encounter_phase = "idle"
        self._encounter_start_pos: Optional[np.ndarray] = None
        self._encounter_start_heading: Optional[float] = None
        self._encounter_start_path_heading: Optional[float] = None
        self._encounter_start_path_s: Optional[float] = None
        self._max_path_s: Optional[float] = None
        self._last_heading: Optional[float] = None
        self._cumulative_abs_turn_deg = 0.0
        self._max_heading_excursion_deg = 0.0
        self._max_starboard_cte = 0.0
        self._max_starboard_turn_deg = 0.0
        self._min_distance = math.inf
        self._required_cpa = self.min_cpa_distance
        self._last_relative_position: Optional[np.ndarray] = None
        self._receding_steps = 0
        self._pass_detected = False
        self._steps_since_pass = 0
        self._recovery_steps = 0
        self._invalid_reason: Optional[str] = None
        self._last_completion_info: Optional[dict] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_path_segments(
        self,
        seg_starts: np.ndarray,
        seg_tangents: np.ndarray,
        seg_lengths: np.ndarray,
    ) -> None:
        """Register the planned route polyline (N starts, unit tangents, lengths)."""
        starts = np.asarray(seg_starts, dtype=np.float64)
        tangents = np.asarray(seg_tangents, dtype=np.float64)
        lengths = np.asarray(seg_lengths, dtype=np.float64).reshape(-1)

        if starts.ndim != 2 or starts.shape[1] != 2:
            raise ValueError("seg_starts must have shape (N, 2)")
        if tangents.shape != starts.shape or len(lengths) != len(starts):
            raise ValueError("Path segment arrays must have matching shapes")
        if np.any(lengths < 0.0):
            raise ValueError("seg_lengths cannot contain negative values")

        norms = np.linalg.norm(tangents, axis=1)
        if np.any(norms <= 1e-9):
            raise ValueError("Every path tangent must have non-zero length")

        self._seg_starts = starts
        self._seg_tangents = tangents / norms[:, None]
        self._seg_lengths = lengths
        self._seg_cumulative = np.concatenate(([0.0], np.cumsum(lengths[:-1])))

    def reset(self) -> None:
        """Reset all encounter and target-tracking state for a new episode."""
        self._tracked_ts = None
        self._tracked_ts_ref = None
        self._completed_target_ids.clear()
        self._scenario = SCENARIO_INDEX["path-following"]
        self._episode_scenario_label = None
        self._last_geometric_scenario = SCENARIO_INDEX["path-following"]
        self._last_geometric_extended = EXTENDED_SCENARIO_INDEX["path-following"]
        self._last_entities = None
        self._last_completion_info = None
        self._reset_encounter_state(keep_id=True)

    def set_episode_scenario(self, scenario_label: Optional[str]) -> None:
        """Use a scenario-builder label instead of geometric classification."""
        if scenario_label is None:
            self._episode_scenario_label = None
            return

        mapped = _BUILDER_TO_CLASSIFIER.get(scenario_label)
        if mapped is None:
            raise ValueError(
                f"Unknown scenario label {scenario_label!r}. Expected one of "
                f"{list(_BUILDER_TO_CLASSIFIER)}."
            )
        self._episode_scenario_label = mapped

    def classify_path_projected(
        self,
        os_pos: np.ndarray,
        os_heading: float,
        collision_entities: list,
        approach_offset: float = 20.0,
        *,
        os_speed: Optional[float] = None,
        target_passed: bool = False,
        own_ship_radius: float = 0.0,
        tcpa: Optional[float] = None,
    ) -> int:
        """Update encounter classification and return the active policy index.

        ``target_passed`` must mean a *correct-side* pass.  The environment
        integration below supplies this from its passing detector.  Geometric
        pass detection is also retained as a fallback.

        When an encounter is active, this method deliberately does not search
        for a replacement target and does not drop the target due to its bearing
        leaving the 270-degree sensor field of view.
        """
        os_pos = np.asarray(os_pos, dtype=np.float64).reshape(2)
        os_heading = float(os_heading)
        entities = collision_entities if collision_entities is not None else []
        self._last_entities = entities

        if self._encounter_active:
            self._tracked_ts = self._find_active_target_index(entities)
            target = entities[self._tracked_ts] if self._tracked_ts is not None else None
            self._update_active_encounter(
                os_pos=os_pos,
                os_heading=os_heading,
                target=target,
                os_speed=os_speed,
                target_passed=bool(target_passed),
                own_ship_radius=own_ship_radius,
                tcpa=tcpa,
            )
            if self._encounter_active:
                return self._scenario
            return SCENARIO_INDEX["path-following"]

        ts_idx = self._select_new_target(os_pos, os_heading, entities)
        self._tracked_ts = ts_idx
        if ts_idx is None:
            self._scenario = SCENARIO_INDEX["path-following"]
            self._last_geometric_scenario = self._scenario
            self._last_geometric_extended = EXTENDED_SCENARIO_INDEX["path-following"]
            return self._scenario

        ts = entities[ts_idx]
        ts_pos = np.asarray(ts.get_position(), dtype=np.float64)
        ts_heading = _safe_float(ts.get_heading(), os_heading)

        # Always keep the geometric result for diagnostics / confusion
        # matrices, even when the scenario builder provides a GT policy label.
        seg_idx, foot, _ = self._nearest_route_projection(ts_pos)
        if seg_idx is None:
            ext_idx = self._classify_geometry_extended(
                os_pos, os_heading, ts_pos, ts_heading
            )
        else:
            tangent = self._seg_tangents[seg_idx]
            virtual_heading = math.atan2(float(tangent[1]), float(tangent[0]))
            virtual_os_pos = foot - tangent * float(approach_offset)
            ext_idx = self._classify_geometry_extended(
                virtual_os_pos, virtual_heading, ts_pos, ts_heading
            )
        ext_label = EXTENDED_SCENARIO_LABELS[ext_idx]
        geometric_policy_label = _BUILDER_TO_CLASSIFIER[ext_label]
        self._last_geometric_extended = ext_idx
        self._last_geometric_scenario = SCENARIO_INDEX[geometric_policy_label]

        selected_label = (
            self._episode_scenario_label
            if self._episode_scenario_label is not None
            else geometric_policy_label
        )

        # Crossing-left / static / path-following encounters do not activate a
        # give-way policy.  The three requested give-way cases do.
        if selected_label == "path-following":
            self._scenario = SCENARIO_INDEX["path-following"]
            return self._scenario

        self._start_encounter(
            label=selected_label,
            target=ts,
            os_pos=os_pos,
            os_heading=os_heading,
        )
        return self._scenario

    # ------------------------------------------------------------------
    # Encounter lifecycle / switching gate
    # ------------------------------------------------------------------
    def _start_encounter(
        self,
        label: str,
        target,
        os_pos: np.ndarray,
        os_heading: float,
    ) -> None:
        """
        Start a new encounter (next encounter id) of scenario `label` with `target`:
        record the own ship's start position, the route state there and its heading;
        the encounter phase becomes 'avoidance'.
        """

        self._reset_encounter_state(keep_id=True)
        self._encounter_id += 1
        self._encounter_active = True
        self._encounter_label = label
        self._scenario = SCENARIO_INDEX[label]
        self._tracked_ts_ref = target
        self._encounter_start_pos = np.asarray(os_pos, dtype=np.float64).copy()

        route_state = self._get_route_state(os_pos, os_heading, allow_fallback=True)
        self._encounter_start_path_heading = route_state["heading"]
        self._encounter_start_heading = route_state["heading"]
        self._encounter_start_path_s = route_state["s"]
        self._max_path_s = route_state["s"]
        self._last_heading = float(os_heading)
        self._encounter_phase = "avoidance"

    def _update_active_encounter(
        self,
        os_pos: np.ndarray,
        os_heading: float,
        target,
        os_speed: Optional[float],
        target_passed: bool,
        own_ship_radius: float,
        tcpa: Optional[float],
    ) -> None:
        """
        Update the active encounter with this step: starboard excursion and turning
        from the route, route progress (backtracking), observed CPA and the pass /
        receding state of the target; set _invalid_reason when a validity limit is
        exceeded and the encounter phase. The encounter completes (back to
        path-following) once the target is passed clear, a starboard manoeuvre was
        made and the route is recovered for recovery_confirm_steps steps.
        """

        if self._encounter_start_pos is None:
            self._start_encounter(
                self._encounter_label or "head-on", target, os_pos, os_heading
            )

        route = self._get_route_state(os_pos, os_heading, allow_fallback=True)
        path_heading = route["heading"]
        cte = route["cte"]
        path_s = route["s"]

        # Record the desired starboard excursion.  In the project's x/y
        # convention, positive cross product is port and negative is starboard.
        self._max_starboard_cte = max(self._max_starboard_cte, max(0.0, -cte))
        if self._encounter_start_path_heading is not None:
            turn_from_route = _normalize_angle(
                os_heading - self._encounter_start_path_heading
            )
            self._max_starboard_turn_deg = max(
                self._max_starboard_turn_deg,
                max(0.0, -math.degrees(turn_from_route)),
            )
            self._max_heading_excursion_deg = max(
                self._max_heading_excursion_deg,
                abs(math.degrees(turn_from_route)),
            )

        # Track the actual yaw travelled, not only the final heading.  This
        # catches a U-turn followed by a second turn back toward the route.
        if self._last_heading is not None:
            delta_heading = _normalize_angle(os_heading - self._last_heading)
            self._cumulative_abs_turn_deg += abs(math.degrees(delta_heading))
        self._last_heading = float(os_heading)

        if self._max_heading_excursion_deg > self.max_heading_excursion_deg:
            self._invalid_reason = "excessive-heading-reversal"
        if self._cumulative_abs_turn_deg > self.max_cumulative_turn_deg:
            self._invalid_reason = self._invalid_reason or "excessive-cumulative-turning"

        if self._max_path_s is None:
            self._max_path_s = path_s
        elif path_s < self._max_path_s - self.max_route_backtrack:
            self._invalid_reason = self._invalid_reason or "route-backtracking"
        else:
            self._max_path_s = max(self._max_path_s, path_s)

        # Actual range history gives an observed CPA estimate.  It is more
        # appropriate for this switching gate than a single instantaneous
        # predicted DCPA value that can change as the policy manoeuvres.
        if target is not None:
            target_pos = np.asarray(target.get_position(), dtype=np.float64)
            relative_position = target_pos - os_pos
            distance = float(np.linalg.norm(relative_position))
            self._min_distance = min(self._min_distance, distance)

            # Estimate the closest point between consecutive simulation states
            # by linearly interpolating the relative-motion segment.  This avoids
            # overestimating CPA when the true closest approach occurs between
            # two discrete environment steps.
            if self._last_relative_position is not None:
                relative_delta = relative_position - self._last_relative_position
                delta_norm_sq = float(np.dot(relative_delta, relative_delta))
                if delta_norm_sq > 1e-12:
                    alpha = float(np.clip(
                        -np.dot(self._last_relative_position, relative_delta)
                        / delta_norm_sq,
                        0.0,
                        1.0,
                    ))
                    interpolated_relative = (
                        self._last_relative_position + alpha * relative_delta
                    )
                    interpolated_distance = float(np.linalg.norm(interpolated_relative))
                    self._min_distance = min(self._min_distance, interpolated_distance)
            self._last_relative_position = relative_position.copy()

            if distance >= self._min_distance + self.receding_distance:
                self._receding_steps += 1
            else:
                self._receding_steps = 0

            target_radius = max(0.0, _safe_float(getattr(target, "radius", 0.0)))
            own_radius = max(0.0, _safe_float(own_ship_radius))
            required_cpa = max(
                self.min_cpa_distance,
                self.cpa_safety_factor * (own_radius + target_radius)
                + self.cpa_clearance,
            )
            self._required_cpa = max(self._required_cpa, required_cpa)

            bearing = _relative_bearing(os_pos, os_heading, target_pos)
            behind = abs(math.degrees(bearing)) >= self.pass_behind_angle_deg
            correct_side = self._target_is_on_port(target, os_pos, os_heading, target_pos)
            geometric_pass = (
                behind and correct_side and self._receding_steps >= 1
            )
        else:
            geometric_pass = False

        required_cpa = self._required_cpa
        if target_passed:
            self._pass_detected = True
        if geometric_pass:
            self._pass_detected = True
        if self._pass_detected:
            self._steps_since_pass += 1

        safe_cpa = self._min_distance >= required_cpa
        # With an external sign-change pass detector, the pass itself supplies
        # the longitudinal crossing evidence.  Otherwise require the target to
        # be behind and demonstrably receding for several updates.
        tcpa_value = None if tcpa is None else _safe_float(tcpa, math.inf)
        if tcpa_value is not None:
            # When the simulator provides TCPA, trust its sign convention:
            # positive = still approaching, negative = already past CPA.
            post_cpa_confirmed = tcpa_value <= -self.min_post_cpa_time
        else:
            # If the target has despawned or TCPA is unavailable, fall back to
            # observed range growth / a short post-pass confirmation interval.
            post_cpa_confirmed = (
                self._receding_steps >= self.receding_confirm_steps
                or (
                    target_passed
                    and self._steps_since_pass >= self.receding_confirm_steps
                )
            )
        pass_is_clear = self._pass_detected and safe_cpa and post_cpa_confirmed

        # Route-recovery test: the own ship must be back inside the route
        # corridor, point along the local route tangent, and make forward
        # progress.  A heading-only check would allow a U-turn to look valid.
        heading_error_deg = abs(math.degrees(_normalize_angle(os_heading - path_heading)))
        route_recovered = (
            abs(cte) <= self.recovery_cte
            and heading_error_deg <= self.recovery_heading_tolerance_deg
        )

        speed = _safe_float(os_speed, 0.0)
        forward_speed = speed * math.cos(_normalize_angle(os_heading - path_heading))
        progress = (
            path_s - self._encounter_start_path_s
            if self._encounter_start_path_s is not None
            else 0.0
        )
        forward_progress = (
            forward_speed >= self.min_forward_speed
            and progress >= self.min_forward_progress
        )

        starboard_manoeuvre = (
            self._max_starboard_cte >= self.min_starboard_deviation
            or self._max_starboard_turn_deg >= self.min_starboard_turn_deg
        )

        all_ready = (
            pass_is_clear
            and starboard_manoeuvre
            and route_recovered
            and forward_progress
            and self._invalid_reason is None
        )

        if all_ready:
            self._recovery_steps += 1
            self._encounter_phase = "route-recovery-confirmation"
        else:
            self._recovery_steps = 0
            if self._invalid_reason is not None:
                self._encounter_phase = "invalid-manoeuvre"
            elif self._pass_detected:
                self._encounter_phase = "passed-awaiting-safe-route-recovery"
            elif self._max_starboard_cte > 0.0 or self._max_starboard_turn_deg > 0.0:
                self._encounter_phase = "starboard-avoidance"
            else:
                self._encounter_phase = "avoidance"

        if self._recovery_steps >= self.recovery_confirm_steps:
            self._complete_encounter(
                cte=cte,
                heading_error_deg=heading_error_deg,
                progress=progress,
                required_cpa=required_cpa,
            )

    def _complete_encounter(
        self,
        *,
        cte: float,
        heading_error_deg: float,
        progress: float,
        required_cpa: float,
    ) -> None:
        """Release the COLAV policy only after every completion condition holds."""
        if self._tracked_ts_ref is not None:
            self._completed_target_ids.add(id(self._tracked_ts_ref))

        self._last_completion_info = {
            "encounter_id": self._encounter_id,
            "scenario": self._encounter_label,
            "min_observed_cpa": (
                None if not math.isfinite(self._min_distance) else self._min_distance
            ),
            "required_cpa": float(required_cpa),
            "starboard_deviation": float(self._max_starboard_cte),
            "starboard_turn_deg": float(self._max_starboard_turn_deg),
            "route_cte": float(cte),
            "route_heading_error_deg": float(heading_error_deg),
            "route_progress": float(progress),
            "cumulative_turn_deg": float(self._cumulative_abs_turn_deg),
        }

        self._encounter_active = False
        self._encounter_phase = "completed"
        self._scenario = SCENARIO_INDEX["path-following"]
        self._tracked_ts = None
        self._tracked_ts_ref = None
        self._encounter_label = None

    def _reset_encounter_state(self, *, keep_id: bool) -> None:
        """Clear active-encounter measurements without changing route geometry."""
        encounter_id = self._encounter_id if keep_id else 0
        self._encounter_active = False
        self._encounter_id = encounter_id
        self._encounter_label = None
        self._encounter_phase = "idle"
        self._encounter_start_pos = None
        self._encounter_start_heading = None
        self._encounter_start_path_heading = None
        self._encounter_start_path_s = None
        self._max_path_s = None
        self._last_heading = None
        self._cumulative_abs_turn_deg = 0.0
        self._max_heading_excursion_deg = 0.0
        self._max_starboard_cte = 0.0
        self._max_starboard_turn_deg = 0.0
        self._min_distance = math.inf
        self._required_cpa = self.min_cpa_distance
        self._last_relative_position = None
        self._receding_steps = 0
        self._pass_detected = False
        self._steps_since_pass = 0
        self._recovery_steps = 0
        self._invalid_reason = None

    # ------------------------------------------------------------------
    # Route geometry
    # ------------------------------------------------------------------
    def _nearest_route_projection(
        self, pos: np.ndarray
    ) -> Tuple[Optional[int], Optional[np.ndarray], Optional[float]]:
        """
        Nearest point of the registered route to `pos`.

        Returns:
            (segment index, foot point, arc length [m] along the route), or
            (None, None, None) if no route segments are registered.
        """

        if (
            self._seg_starts is None
            or self._seg_tangents is None
            or self._seg_lengths is None
            or len(self._seg_starts) == 0
        ):
            return None, None, None

        rel = np.asarray(pos, dtype=np.float64) - self._seg_starts
        along = np.sum(rel * self._seg_tangents, axis=1)
        along_clamped = np.clip(along, 0.0, self._seg_lengths)
        feet = self._seg_starts + self._seg_tangents * along_clamped[:, None]
        distances = np.linalg.norm(np.asarray(pos) - feet, axis=1)
        best = int(np.argmin(distances))
        route_s = float(self._seg_cumulative[best] + along_clamped[best])
        return best, feet[best], route_s

    def _get_route_state(
        self,
        os_pos: np.ndarray,
        os_heading: float,
        *,
        allow_fallback: bool,
    ) -> dict:
        """
        Route state of the own ship: arc length 's' [m], signed cross-track error
        'cte' [m] (positive to port) and route 'heading' [rad].

        Without registered route segments the route is approximated by the heading
        ray from the encounter start (or the ship) if allow_fallback is True.

        Raises:
            RuntimeError: No route segments registered and allow_fallback is False.
        """

        seg_idx, foot, route_s = self._nearest_route_projection(os_pos)
        if seg_idx is not None:
            tangent = self._seg_tangents[seg_idx]
            offset = np.asarray(os_pos, dtype=np.float64) - foot
            # Positive is port / left of the route; negative is starboard / right.
            signed_cte = float(tangent[0] * offset[1] - tangent[1] * offset[0])
            route_heading = math.atan2(float(tangent[1]), float(tangent[0]))
            return {"s": float(route_s), "cte": signed_cte, "heading": route_heading}

        if not allow_fallback:
            raise RuntimeError("Path segments have not been registered")

        # Fallback for users of ScenarioClassifier without registered route
        # geometry: approximate the local route as the initial heading ray.
        if self._encounter_start_pos is None:
            origin = np.asarray(os_pos, dtype=np.float64)
            route_heading = float(os_heading)
        else:
            origin = self._encounter_start_pos
            route_heading = (
                self._encounter_start_path_heading
                if self._encounter_start_path_heading is not None
                else float(os_heading)
            )

        tangent = np.array([math.cos(route_heading), math.sin(route_heading)])
        offset = np.asarray(os_pos, dtype=np.float64) - origin
        along = float(np.dot(offset, tangent))
        signed_cte = float(tangent[0] * offset[1] - tangent[1] * offset[0])
        return {"s": along, "cte": signed_cte, "heading": route_heading}

    # ------------------------------------------------------------------
    # Target selection / classification
    # ------------------------------------------------------------------
    def _select_new_target(
        self,
        os_pos: np.ndarray,
        os_heading: float,
        collision_entities: Sequence,
    ) -> Optional[int]:
        """Select the nearest new dynamic target in the forward 180-degree sector."""
        best_idx = None
        best_dist = self.classify_range
        for index, entity in enumerate(collision_entities):
            if not getattr(entity, "is_dynamic", False):
                continue

            try:
                target_pos = np.asarray(entity.get_position(), dtype=np.float64)
            except (AttributeError, TypeError, ValueError):
                continue
            distance = float(np.linalg.norm(target_pos - os_pos))

            # Do not immediately reacquire a just-completed target.  Release
            # its ignore marker only after it has moved beyond the tracking
            # range, so a target still close astern cannot retrigger COLAV.
            target_id = id(entity)
            if target_id in self._completed_target_ids:
                if distance > self.forget_range:
                    self._completed_target_ids.discard(target_id)
                else:
                    continue

            if distance > best_dist:
                continue
            bearing = _relative_bearing(os_pos, os_heading, target_pos)
            if abs(bearing) <= math.pi / 2.0 + 1e-6:
                best_dist = distance
                best_idx = index
        return best_idx

    def _find_active_target_index(self, collision_entities: Sequence) -> Optional[int]:
        """Find the same entity object even after it moves outside the scan FOV."""
        if self._tracked_ts_ref is None:
            return None
        for index, entity in enumerate(collision_entities):
            if entity is self._tracked_ts_ref:
                return index
        return None

    @staticmethod
    def _target_is_on_port(target, os_pos, os_heading, target_pos) -> bool:
        """Return whether the target lies on the own ship's port side."""
        side_fn = getattr(target, "ts_side_from_os_perspective", None)
        if callable(side_fn):
            try:
                return side_fn(os_pos, os_heading) == "port"
            except Exception:
                pass
        relative = np.asarray(target_pos, dtype=np.float64) - np.asarray(
            os_pos, dtype=np.float64
        )
        forward = np.array([math.cos(os_heading), math.sin(os_heading)])
        cross = float(forward[0] * relative[1] - forward[1] * relative[0])
        return cross > 0.0

    @staticmethod
    def _classify_geometry_extended(
        os_pos: np.ndarray,
        os_heading: float,
        ts_pos: np.ndarray,
        ts_heading: float,
    ) -> int:
        """Classify by relative course angle and target side (five-way metrics)."""
        delta_heading = abs(_normalize_angle(ts_heading - os_heading))
        reciprocal_distance = abs(delta_heading - math.pi)
        aligned_distance = delta_heading
        perpendicular_distance = abs(delta_heading - math.pi / 2.0)
        closest = min(reciprocal_distance, aligned_distance, perpendicular_distance)

        if closest == reciprocal_distance:
            return EXTENDED_SCENARIO_INDEX["head-on"]
        if closest == aligned_distance:
            return EXTENDED_SCENARIO_INDEX["overtaking"]

        relative_bearing = _relative_bearing(os_pos, os_heading, ts_pos)
        if relative_bearing < 0.0:
            return EXTENDED_SCENARIO_INDEX["crossing-right"]
        return EXTENDED_SCENARIO_INDEX["crossing-left"]

    # ------------------------------------------------------------------
    # Read-only diagnostics
    # ------------------------------------------------------------------
    def get_one_hot(self) -> np.ndarray:
        """Return a one-hot vector for path-following / the active COLAV policy."""
        vec = np.zeros(NUM_SCENARIOS, dtype=np.float32)
        vec[self._scenario] = 1.0
        return vec

    @property
    def label(self) -> str:
        """
        Label of the current scenario (SCENARIO_LABELS).
        """

        return SCENARIO_LABELS[self._scenario]

    @property
    def tracked_ts(self) -> Optional[int]:
        """
        Index of the tracked target ship in the last entity list, or None.
        """

        return self._tracked_ts

    @property
    def geometric_extended_label(self) -> str:
        """
        Extended scenario label from the geometry of the last classification.
        """

        return EXTENDED_SCENARIO_LABELS[self._last_geometric_extended]

    @property
    def ground_truth_extended_label(self) -> Optional[str]:
        """
        Extended scenario label the tracked target was spawned with, or None if unknown.
        """

        if self._tracked_ts is None or self._last_entities is None:
            return None
        if self._tracked_ts >= len(self._last_entities):
            return None
        raw = getattr(self._last_entities[self._tracked_ts], "spawn_scenario_label", None)
        if raw is None:
            return None
        return _BUILDER_TO_EXTENDED.get(raw)

    @property
    def encounter_active(self) -> bool:
        """
        True while an encounter is active (COLAV in control).
        """

        return self._encounter_active

    @property
    def encounter_id(self) -> int:
        """
        Id of the current or last encounter (incremented per new encounter).
        """

        return self._encounter_id

    @property
    def encounter_phase(self) -> str:
        """
        Phase of the current encounter (e.g. 'avoidance').
        """

        return self._encounter_phase

    @property
    def completion_block_reason(self) -> Optional[str]:
        """
        Reason the encounter may not complete (validity limit exceeded), or None.
        """

        return self._invalid_reason

    @property
    def last_completion_info(self) -> Optional[dict]:
        """
        Copy of the diagnostics of the last completed encounter, or None.
        """

        return None if self._last_completion_info is None else dict(self._last_completion_info)

    @property
    def completion_diagnostics(self) -> dict:
        """Current gate measurements, useful for logging/debugging training runs."""
        return {
            "active": self._encounter_active,
            "encounter_id": self._encounter_id,
            "scenario": self._encounter_label,
            "phase": self._encounter_phase,
            "min_observed_cpa": (
                None if not math.isfinite(self._min_distance) else self._min_distance
            ),
            "required_cpa": self._required_cpa,
            "starboard_deviation": self._max_starboard_cte,
            "starboard_turn_deg": self._max_starboard_turn_deg,
            "max_heading_excursion_deg": self._max_heading_excursion_deg,
            "cumulative_turn_deg": self._cumulative_abs_turn_deg,
            "receding_steps": self._receding_steps,
            "recovery_steps": self._recovery_steps,
            "invalid_reason": self._invalid_reason,
        }
