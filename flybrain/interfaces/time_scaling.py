"""Time-scaling factor s (docs/05 sections 1.2 and 1.3; docs/04 E1 "Time scaling").

One model millisecond stands for s ms of robot time, so the core sees angular speeds times s and l/|v|
divided by s. The rule picks s in {1, 3, 10} minimising sum_q |ln(s rho_q)|, with rho_q the design value
over the published optimum (inverted for l/|v|); since ln(s rho_q) = ln s - ln s_q with s_q the factor
that maps term q exactly onto its optimum, the rule is the candidate nearest, in summed log distance, to
the s_q. A candidate is admissible only if s (L_fe + L_core) <= t_stop - L_rest(s).

Units: metres, seconds and radians in the geometry; milliseconds in the latency terms.
"""

from __future__ import annotations

import numpy as np

CANDIDATES = (1, 3, 10)


def annulus_points(rng: np.random.Generator, n: int, r_min: float, r_max: float) -> np.ndarray:
    """n points uniform in area on the annulus r_min..r_max around the eye, shape (n, 2)."""
    r = np.sqrt(rng.uniform(r_min**2, r_max**2, n))
    phi = rng.uniform(-np.pi, np.pi, n)
    return np.column_stack([r * np.cos(phi), r * np.sin(phi)])


def angular_speed(pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """Angular speed (rad/s) on the eye of points at ``pos`` moving at ``vel`` relative to the eye."""
    cross = pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]
    return np.abs(cross) / np.sum(pos**2, axis=1)


def required_s(design: float, optimum: float, loom: bool) -> float:
    """s mapping the design value onto the optimum: optimum/design (speed), design/optimum (l/|v|)."""
    return design / optimum if loom else optimum / design


def rule_cost(s: float, s_q: dict[str, float]) -> float:
    """sum_q |ln(s rho_q)| = sum_q |ln s - ln s_q|."""
    return float(sum(abs(np.log(s) - np.log(v)) for v in s_q.values()))


def rule_s(s_q: dict[str, float]) -> int:
    """The candidate with the least summed log distance to the s_q (ties to the lower s)."""
    return min(CANDIDATES, key=lambda s: (rule_cost(s, s_q), s))


def stopping_time_ms(speed_cap: float, decel: float) -> float:
    """Stopping time (ms) from the speed cap (m/s) at constant deceleration (m/s^2)."""
    return 1000.0 * speed_cap / decel


def core_budget_ms(s: int, t_stop_ms: float, robot_ms: float, hold_ms: float) -> float:
    """Largest L_fe + L_core (model ms) the ceiling allows at s.

    ``robot_ms`` sums the unscaled terms of L_rest (capture, link, sync, readout filter, command
    smoothing, transport, steering); ``hold_ms`` is the front-end hold in model time, scaled by s.
    """
    return (t_stop_ms - robot_ms - s * hold_ms) / s


def register(chosen: int, admissible: list[int]) -> int | None:
    """The chosen s if admissible, else the next lower admissible candidate (None if there is none)."""
    lower = [s for s in admissible if s <= chosen]
    return max(lower) if lower else None
