"""Closed-loop navigation metrics on one episode (docs/04 section 1.8, E3 and E7).

pSPL = pi * min(1, l_pi / p): pi the completed fraction of the global path (the route the carrot follows),
l_pi the route length completed, p the executed length. Events per km count onsets of a boolean stream
(contact, L0 protective or warning) over the executed length. Success: within GOAL_M of the goal with no
contact and no protective event. The goal is the room's (streams key ``goal``, the planner routes of
sim/scenes/route.py); streams without one (the scripted-drive runs, whose route passes its own end) take the
route's end, counted only past half the route. Under the stand-in field set a protective event marks the
failure time and does not end the episode, so pSPL is given over the whole episode and up to the first
failure (docs/04: a failure ends the episode).
``score`` takes the route and the carrot's progress as l and pi by default; under PI decision 21 the caller
passes the free-space reference and its progress (flybrain/metrics/free_space.py) in their place.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

GOAL_M = 0.5  # docs/04 1.8 success radius
ARRIVAL = "arrival"  # ended_by of an episode that reached the goal region (both runners, the scorer)
NEAR_M = 0.5  # docs/04 1.8 human clearance share below
STREAMS = ("t", "odom_pose", "route", "progress", "contact", "l0_protective", "l0_warning",
           "clearance_static", "clearance_people", "u_goal", "readout")  # fmt: skip


def path_length(xy: np.ndarray) -> float:
    """Length of a polyline (N x 2) in its units."""
    return float(np.hypot(*np.diff(np.asarray(xy, dtype=np.float64)[:, :2], axis=0).T).sum())


def pspl(progress_m: float, route_m: float, executed_m: float) -> float:
    """pi * min(1, l_pi / p) with pi = progress / route (at most 1) and l_pi = the progress; nan for a route
    of no length (a start inside the goal region)."""
    if route_m <= 0:
        return float("nan")
    pi = min(1.0, progress_m / route_m)
    return pi * min(1.0, progress_m / executed_m) if executed_m > 0 else 0.0


def onsets(flags: np.ndarray) -> int:
    """Number of False -> True transitions, a True first sample counting as one."""
    f = np.asarray(flags, dtype=bool)
    return int(np.count_nonzero(f & ~np.concatenate([[False], f[:-1]])))


def per_km(count: int, length_m: float) -> float:
    """Events per km of executed path (nan for no path)."""
    return count / (length_m / 1000.0) if length_m > 0 else float("nan")


def readout_share(goal: np.ndarray, ro: np.ndarray) -> np.ndarray:
    """Per output, mean |W'x + b| over mean |u_goal| + mean |W'x + b| (0 when both are zero)."""
    a, b = np.abs(goal).mean(0), np.abs(ro).mean(0)
    return np.where(a + b > 0, b / np.maximum(a + b, 1e-12), 0.0)


def goal_time(t: np.ndarray, xy: np.ndarray, progress: np.ndarray, route, goal=None) -> float | None:
    """First time within GOAL_M of ``goal``; without a goal, of the route's end past half the route (the
    scripted-drive runs); None if never."""
    if goal is None:
        at = (np.hypot(*(xy[:, :2] - route[-1]).T) <= GOAL_M) & (progress >= path_length(route) / 2)
    else:
        at = np.hypot(*(xy[:, :2] - np.asarray(goal)[:2]).T) <= GOAL_M
    return float(t[np.argmax(at)]) if at.any() else None


def score(z: dict, ref: tuple[float, np.ndarray] | None = None) -> dict:
    """Every metric of one episode from its streams (the keys of STREAMS). ``ref``: (reference length,
    per-step progress) for pSPL in place of the route and the carrot's progress (PI decision 21; the goal
    time still reads the carrot's progress), adding ``reference_m``."""
    t, xy, route = z["t"], z["odom_pose"][:, :2], z["route"]
    fail = np.flatnonzero(z["contact"] | z["l0_protective"])
    end = fail[0] + 1 if len(fail) else len(t)
    route_m, executed = path_length(route), path_length(xy)
    ref_m, prog = (route_m, z["progress"]) if ref is None else ref
    progress = float(prog[-1])
    goal_t = goal_time(t, xy, z["progress"], route, z.get("goal"))
    people = z["clearance_people"]
    share = readout_share(z["u_goal"], z["readout"])
    collisions, protective, warnings = (onsets(z[k]) for k in ("contact", "l0_protective", "l0_warning"))
    out = {
        "steps": len(t),
        "duration_s": float(t[-1] + (t[1] - t[0])) if len(t) > 1 else 0.0,
        "route_m": route_m,
        "progress_m": progress,
        "progress_frac": min(1.0, progress / ref_m) if ref_m > 0 else float("nan"),
        "path_m": executed,
        "pspl": pspl(progress, ref_m, executed),
        "pspl_to_failure": pspl(float(prog[end - 1]), ref_m, path_length(xy[:end])),
        "failure_t": float(t[fail[0]]) if len(fail) else None,
        "goal_t": goal_t,
        "success": goal_t is not None and not len(fail),
        "collisions": collisions,
        "collisions_per_km": per_km(collisions, executed),
        "protective_events": protective,
        "protective_per_km": per_km(protective, executed),
        "warning_events": warnings,
        "warning_per_km": per_km(warnings, executed),
        "clearance_static_min_m": float(z["clearance_static"].min()),
        "clearance_people_min_m": float(people.min()),
        "clearance_people_p5_m": float(np.percentile(people, 5)),
        "people_near_share": float(np.mean(people < NEAR_M)),
        "readout_share_vx": float(share[0]),
        "readout_share_omega": float(share[1]),
    }
    return out if ref is None else out | {"reference_m": ref_m}


def load(episode: Path) -> tuple[dict, dict]:
    """(manifest, the STREAMS arrays and the room's goal when stored) of an episode directory."""
    manifest = yaml.safe_load((episode / "manifest.yaml").read_text())
    with np.load(episode / "streams.npz") as f:
        return manifest, {k: f[k] for k in STREAMS} | ({"goal": f["goal"]} if "goal" in f.files else {})
