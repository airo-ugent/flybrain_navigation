"""The teacher drives T1 episodes (PI decision 24; docs/04 sections 1.4 and 1.5). A smoke until the
registration note is filed.

One ``Driver`` per environment. Each 20 ms control step it reads the floor plan (walls, doors, fixed
furniture) plus both scans' hits as lidar-plane occupancy, each kept grid.MEMORY_S after it was last seen
(flybrain.teacher.grid.Memory; hits within R_PERSON of a person's current position left to the social cost,
grid.off_people), the people's ground-truth states and the carrot the caller gives (the room route's, 2.5 m
ahead or the goal; sim/scenes/route.py),
and returns the clean MPPI command y (the label, flybrain.teacher.mppi) and the command that drives:
y itself, or under DART y plus Gaussian noise of 20% of the command range [@laskey2017dart]. The twin passes
the driving command through HM-c, the shared saturation and smoothing (flybrain.readout.hmc), as the
scripted drive did. The chain keeps its own previous command, never the noised one, as labels.label does, so
labelling the logged streams offline at the same seed, carrot and twist gives y again: the driver reads the
twist at the observation, which sim/tasks/t1_batch.py records as twist_obs and labels.label reads before
twist_fk (the twist after step k's physics, kept for the tracking metric).

Noise schedule [design]: odd environment ids are noised, so half of every batch of an even size. End rule:
an episode ends at its first contact, else at its first step within navigation.GOAL_M (0.5 m, docs/04
1.8) of the goal (ended_by navigation.ARRIVAL, the closed-loop runner's word), else at the time limit (90 s,
docs/04 1.4).
"""

from __future__ import annotations

import numpy as np

from flybrain.metrics.navigation import ARRIVAL, GOAL_M
from flybrain.teacher import grid as G
from flybrain.teacher import mppi

EPISODE_S = 90.0  # docs/04 section 1.4


def noised(env_id: int) -> bool:
    """Whether environment env_id drives with DART noise: the odd ids, half of an even-sized batch."""
    return env_id % 2 == 1


def people_states(now: np.ndarray, before: np.ndarray) -> np.ndarray:
    """Rows (x, y, v_x, v_y) from positions (N, 2) at this step and one control period earlier."""
    now = np.asarray(now, float).reshape(-1, 2)
    return np.hstack([now, (now - np.asarray(before, float).reshape(-1, 2)) / mppi.DT])


def end(pose, goal, clearance: float) -> str | None:
    """'contact' (clearance 0), ARRIVAL (within GOAL_M of the goal) or None (the episode goes on)."""
    if clearance <= 0.0:
        return "contact"
    if np.hypot(*(np.asarray(pose[:2], float) - goal)) <= GOAL_M:
        return ARRIVAL
    return None


class Driver:
    """One environment's teacher: the floor plan, the MPPI chain, its seed and whether DART noise drives."""

    def __init__(self, floor_rects, floor_bounds, lidar_origin, seed: int, noise: bool):
        self.floor = G.floor_plan(floor_rects, floor_bounds)
        self.floor_clear = G.clearance(self.floor)
        self.origins = np.asarray(lidar_origin, float)
        self.seed, self.noise = seed, noise
        self.chain = mppi.start()
        self.memory = G.Memory(self.floor, self.floor_clear, mppi.DT)

    def step(self, k: int, pose, twist, carrot, scan, azimuth, people) -> tuple[np.ndarray, np.ndarray]:
        """(driving command, label y) at step k: pose (x, y, yaw), twist (v_x, omega) and carrot (x, y) in
        the map frame, scan and azimuth (S, R) in base_link, people rows (x, y, v_x, v_y) in the map frame."""
        pose = np.asarray(pose, float)
        pts = G.to_map(G.scan_points(scan, azimuth, self.origins), pose)
        pts = pts[G.off_people(pts, people, mppi.R_PERSON)]
        g = self.memory.grid(pts, k)
        y, self.chain = mppi.step(self.chain, pose, twist, carrot, g, G.clearance(g), people, self.seed, k)
        return (mppi.dart(y, self.seed, k) if self.noise else y), y
