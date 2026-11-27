"""Offline teacher labels of a recorded episode (docs/04 sections 1.5 and 1.6, docs/05 section 6.4).

Two chains of the same teacher run along the logged trajectory with the logged pose, twist and carrot:
y sees the floor plan plus the scan hits (each kept grid.MEMORY_S after it was last seen, as the driving
teacher kept them) and the people (a person slower than mppi.V_STILL by the recorded
velocities also as a disc in its cost-to-go field, as the driving teacher saw them; PI decisions 30 and 32);
y_free sees the floor plan only. Each keeps its own warm start, previous command and track of the logged
poses (so a back-off is reproduced; PI decision 34), and both draw step k's noise from (seed, k). The
output is y, y_free, e = y - y_free and the goal features f_c; g_hat and e_perp come from
flybrain.readout.goal.

Episode contract (streams.npz of sim/tasks/t1_episode.py and t1_batch.py): t, odom_pose (x, y, yaw),
twist_fk (v_x, v_y, omega; the twist the chains read at step k, unless the episode carries twist_obs: the
T1 batch's twist at the observation, which its teacher read, its twist_fk the twist after the step), scan
(T, S, R) and lidar_azimuth (S, R) in base_link, lidar_origin (S, 2) in base_link, floor_rects (W, 4) as
(cx, cy, sx, sy) and floor_bounds (x0, y0, x1, y1) of the floor plan, route (N, 2) whose last point is the
goal; optional people_pose (T, N, >= 2) with x, y first in the map frame (NaN where absent), with
people_vel (T, N, 2), the velocities the driving teacher read (T1 batch; step 0's from the position one
period before the episode), else velocities by backward differences (step k sees positions up to k, step 0
copies step 1's), and carrot (T, 2) in the map frame (else the floor-plan planner gives it from the goal).

Quality bar: the R^2 of e between two seed streams is at least NOISE_CEILING per output; a teacher
setting that fails it is not frozen.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np
import yaml

from flybrain.config import canonical_json, sha256_hex
from flybrain.connectome.sources import sha256_file
from flybrain.readout.goal import goal_features
from flybrain.readout.ridge import r2
from flybrain.teacher import grid as G
from flybrain.teacher import mppi, planner

NOISE_CEILING = 0.9  # minimum R^2 of e across two seed streams, per output [design]
RULE_VERSION = 2  # bump it when a teacher rule changes on the same constants, so the label hash changes
PARAMS = {
    "rule_version": RULE_VERSION,
    "res": G.RES, "scan_range": G.SCAN_RANGE, "memory_s": G.MEMORY_S, "lookahead": planner.LOOKAHEAD,
    **{k.lower(): getattr(mppi, k) for k in (
        "DT", "H", "K", "HOLD", "TEMP", "TAU_CMD", "V_CAP", "OMEGA_MAX", "KAPPA_C", "R_BODY", "R_DISC",
        "X_DISC", "MARGIN", "R_PERSON", "SOCIAL", "PASS_M", "V_STILL", "STAND_M", "W_GOAL", "W_CLEAR",
        "W_SOCIAL", "W_HIT", "W_HIT_OCC", "W_SMOOTH", "W_INFL", "W_BLOCK", "W_SPIN", "V_SLOW", "STALL_S",
        "STALL_M", "SLOW_S", "SLOW_V", "WIDEN", "V_REV", "BACK_AFTER_S", "BACK_EVERY_S", "BACK_M",
        "BACK_LOOK", "GOAL_M")},
    "sigma": mppi.SIGMA.tolist(),
}  # fmt: skip


def carrot_polar(pose: np.ndarray, carrot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bearing phi_c and distance d_c of map-frame carrots (T, 2) in base_link at poses (T, 3)."""
    d = carrot - pose[:, :2]
    phi = np.arctan2(d[:, 1], d[:, 0]) - pose[:, 2]
    return np.arctan2(np.sin(phi), np.cos(phi)), np.hypot(d[:, 0], d[:, 1])


def scene(z) -> tuple[G.Grid, np.ndarray, np.ndarray]:
    """The episode's floor plan, scanner origins (S, 2) and goal (the route's last point)."""
    missing = {"floor_rects", "floor_bounds", "lidar_origin", "route"} - set(z)
    if missing:
        raise KeyError(f"episode lacks {sorted(missing)}: recorded before the scene streams (rerun the twin)")
    return G.floor_plan(z["floor_rects"], z["floor_bounds"]), np.asarray(z["lidar_origin"]), z["route"][-1]


def people_states(xy: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(T, N, 4) rows (x, y, v_x, v_y) from positions (T, N, 2): backward differences, step 0 as step 1."""
    v = np.diff(xy, axis=0) / np.diff(t)[:, None, None]
    return np.concatenate([xy, np.concatenate([v[:1], v])], -1)


def noise_ceiling(e: np.ndarray, e1: np.ndarray) -> np.ndarray:
    """R^2 of e (seed stream a) by e (seed stream b), per output; NaN where e is constant."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return r2(e, e1)


def label(z, seed: int) -> dict[str, np.ndarray]:
    """y, y_free, e (T, 2) in (v_x, omega), the carrot (T, 2), phi_c, d_c and f_c (T, 3)."""
    floor, origins, goal = scene(z)
    pose, twist = z["odom_pose"], z["twist_obs" if "twist_obs" in z else "twist_fk"][:, [0, 2]]
    floor_clear = G.clearance(floor)
    if "carrot" in z:
        carrot = z["carrot"]
    else:
        ctg = planner.cost_to_go(floor, floor_clear > mppi.R_BODY, goal)
        carrot = np.array([planner.carrot(floor, ctg, p[:2], goal) for p in pose])
    none = np.empty((0, 4))
    if "people_vel" in z:
        people_all = np.concatenate([z["people_pose"][..., :2], z["people_vel"]], -1)
    elif "people_pose" in z:
        people_all = people_states(z["people_pose"][..., :2], z["t"])
    else:
        people_all = [none] * len(pose)
    chains, memory = [mppi.start(), mppi.start()], G.Memory(floor, floor_clear, mppi.DT)
    y, y_free = np.empty((len(pose), 2)), np.empty((len(pose), 2))
    for k, p in enumerate(pose):
        people = people_all[k][np.isfinite(people_all[k]).all(1)]
        pts = G.to_map(G.scan_points(z["scan"][k], z["lidar_azimuth"], origins), p)
        g = memory.grid(pts[G.off_people(pts, people, mppi.R_PERSON)], k)
        y[k], chains[0] = mppi.step(chains[0], p, twist[k], carrot[k], g, G.clearance(g), people, seed, k)
        y_free[k], chains[1] = mppi.step(chains[1], p, twist[k], carrot[k], floor, floor_clear, none, seed, k)
    phi, d = carrot_polar(pose, carrot)
    return {"t": z["t"], "y": y, "y_free": y_free, "e": y - y_free, "carrot": carrot, "phi_c": phi, "d_c": d,
            "f_c": goal_features(phi, d)}  # fmt: skip


def write(episode: Path, out_root: Path, seed: int) -> Path:
    """Label ``episode`` (its streams.npz, checked against its manifest) into out_root/<hash>/labels.npz
    with a manifest.yaml of sources, parameters and file hashes; the episode directory is only read."""
    episode = Path(episode)
    src = sha256_file(episode / "streams.npz")
    pinned = yaml.safe_load((episode / "manifest.yaml").read_text())["files"]["streams.npz"]
    if src != pinned:
        raise ValueError(f"{episode}/streams.npz: SHA-256 {src} does not match the manifest {pinned}")
    spec = {"episode": episode.name, "streams_sha256": src, "seed": seed, "teacher": PARAMS}
    digest = sha256_hex(canonical_json(spec))[:16]
    out = Path(out_root) / digest
    out.mkdir(parents=True, exist_ok=True)
    with np.load(episode / "streams.npz") as z:
        lab = label(dict(z), seed)
    np.savez(out / "labels.npz", **lab)
    doc = {
        "hash": digest, "built_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "built_by": "flybrain/teacher/labels.py", **spec,
        "files": {"labels.npz": sha256_file(out / "labels.npz")},
    }  # fmt: skip
    (out / "manifest.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return out
