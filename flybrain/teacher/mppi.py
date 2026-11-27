"""MPPI teacher in the HM-c action space, and DART-noise driving (docs/04 section 1.5, docs/05 6.3 to 6.7).

Commands are (v_x, omega) with v_y = kappa_c omega; HM-c constants and the speed cap are
flybrain.readout.hmc's, shared with the twin. Rollouts start from the pose and twist, pass each sampled
command through the docs/05 6.7 smoothing and integrate the planar body. Costs:
- progress: the rollout's mean cost-to-go to the carrot (flybrain.teacher.planner.field), a Dijkstra on the
  teacher's own grid (the occupancy it is given) within its 5 m view, occupied cells blocked, cells closer
  than R_DISC (plus one cell, ``gap``) to occupancy W_BLOCK times dearer per metre and those within a further
  MARGIN dearer by up to W_INFL; recomputed every step. A person slower than V_STILL enters the field as
  occupancy, a disc of R_PERSON + STAND_M at their position whose dear band is blocked outright (``field``),
  so the rollouts go round a standing person (PI decision 32); a walking person stays out of the field, left
  to the social cost;
- clearance from the occupancy, of two discs covering the footprint (R_DISC at +-X_DISC along the
  heading; the circumscribed circle, R_BODY, leaves a 1.2 m passage 0.12 m a side and sampling does not
  thread it); social clearance from people (the circumscribed circle against discs at constant velocity
  from their current states; a rollout entering a predicted disc anywhere in the horizon pays W_HIT). The
  clearance wanted beyond a person's disc is SOCIAL for a walking person and PASS_M, the quality bar's
  human clearance, for one slower than V_STILL, whatever the reason;
- near a person ahead (within R_BODY + R_PERSON + SOCIAL, in the front half-plane), turning while slow
  (|omega| weighted by how far |v_x| is below V_SLOW): HM-c turning moves the body sideways, so the teacher
  stops rather than spins;
- smoothness against the chain's previous command.
K - 2 noisy samples about the warm start, plus two fixed candidates: the warm start itself (under this
step's v_x bound) and stopping.
Stall recovery: the chain keeps its last STALL_S of poses and speeds; under STALL_M of net displacement in
STALL_S, or a mean |v_x| under SLOW_V over SLOW_S, with the carrot farther than the goal radius, it samples
with WIDEN times SIGMA and lets v_x go down to -V_REV (HM-c's saturation allows reversing) until neither
holds. Backing off (PI decision 34): when the stall recovery has run BACK_AFTER_S and the cells of the
cost-to-go field lighter than W_BLOCK (where the footprint fits) give no way from the base to the carrot
within the view (``planner.Field.sealed``), the chain reverses along its own track (its positions over the
last BACK_M of path, kept RES apart): v_x = -V_REV, omega steering the rear at the track by pure pursuit
(``reverse``), until the field finds a way, the track is used up or that command held over the horizon
would bring a footprint disc onto occupancy or the body into a person's disc (the hard tests of ``cost``);
then the sampler resumes. At most one back-off starts in BACK_EVERY_S. The chain reads only its own poses,
the field and the people's observed states, so the labeller, stepping it along the logged poses, reproduces
it. The noise of step k is drawn from (seed, k) alone, so a counterfactual chain with the same seed shares
the draws. K = 1,024 samples make the command a function of the state rather than of the draws: on
episode 20261008T154509Z the R^2 of e between seeds 0 and 1 is 0.99 for both outputs (0.99 and -0.75 at
256; measured before the cost-to-go). Every number below is [design] unless noted; a smoke until the
registration note is filed.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from flybrain.metrics.navigation import GOAL_M
from flybrain.readout.hmc import KAPPA_C, TAU_CMD, V_CAP
from flybrain.readout.hmc import saturate as cap
from flybrain.teacher import planner
from flybrain.teacher.grid import RES, Grid, lookup

DT = 0.02  # s, the sync period (docs/05 1.2)
H = 100  # rollout steps: the 2 s horizon of docs/04 1.5
K = 1024  # samples (the noise-ceiling bar of labels.py; 256 failed it for omega)
HOLD = 10  # rollout steps per noise knot (0.2 s): piecewise-constant draws explore detours
SIGMA = np.array([0.1, 0.4])  # sampling SD of (v_x, omega)
TEMP = 0.05  # MPPI temperature
OMEGA_MAX = 1.0  # rad/s [placeholder: unregistered]
R_BODY = 0.48  # m, circumscribed radius of the 0.727 x 0.632 m footprint (people)
R_DISC, X_DISC = 0.365, 0.182  # m: two discs at +-X_DISC along the heading cover the footprint (occupancy)
MARGIN = 0.15  # m wanted beyond a footprint disc from occupancy (a 1.2 m passage leaves 0.235 m a side)
R_PERSON, SOCIAL = 0.3, 0.8  # m, person disc and wanted clearance beyond it and the body
PASS_M, V_STILL = 0.5, 0.1  # m, m/s: the wanted clearance of a person slower than V_STILL (the bar's 0.5 m)
STAND_M = PASS_M  # m beyond R_PERSON: a standing person's occupied disc in the cost-to-go field
W_GOAL, W_CLEAR, W_SOCIAL, W_HIT, W_SMOOTH = 1.0, 20.0, 20.0, 100.0, 1.0
W_HIT_OCC = 1000.0  # a footprint disc overlapping occupancy (gap < 0): ten times W_HIT, so the teacher
# does not flee a person's predicted disc into a wall
W_INFL = 2.0  # cost-to-go weight added where a footprint disc touches occupancy, falling to 0 at MARGIN
W_BLOCK = 50.0  # cost-to-go weight where a footprint disc would overlap occupancy
W_SPIN, V_SLOW = 10.0, 0.1  # turning while slower than V_SLOW (m/s) near a person ahead
STALL_S, STALL_M = 10.0, 0.5  # s, m: a stall is less net displacement than STALL_M in STALL_S
SLOW_S, SLOW_V = 5.0, 0.05  # s, m/s: or a mean |v_x| under SLOW_V over SLOW_S
WIDEN, V_REV = 2.0, 0.2  # in a stall: SIGMA times WIDEN, v_x down to -V_REV (m/s)
BACK_AFTER_S, BACK_EVERY_S = 5.0, 20.0  # s: back off after this long in the stall recovery, once per this
BACK_M, BACK_LOOK = 2.0, 0.5  # m: the track reversed along, and how far along it the rear is steered at
DART_SD = 0.2 * np.array([V_CAP, 2 * OMEGA_MAX])  # 20% of the command range (docs/04 1.4)


class Chain(NamedTuple):
    plan: np.ndarray  # (H, 2) warm start
    prev: np.ndarray  # (2,) previous (smoothed) command
    trail: np.ndarray  # (<= STALL_S / DT, 3) the last poses' (x, y) and |v_x|, oldest first
    track: np.ndarray  # (M, 2) positions RES or more apart over the last BACK_M of path, oldest first
    back: np.ndarray  # (M, 2) the track still to reverse along in a back-off, newest first (empty: none)
    stuck: int  # steps the stall recovery has run
    last: float  # step of the last back-off's start


def start() -> Chain:
    none = np.zeros((0, 2))
    return Chain(np.zeros((H, 2)), np.zeros(2), np.zeros((0, 3)), none, none, 0, -np.inf)


def noise(seed: int, k: int) -> np.ndarray:
    """Standard normal draws (K, H, 2) of step k, held over HOLD steps; a function of (seed, k) only."""
    return np.repeat(np.random.default_rng([seed, k]).standard_normal((K, H // HOLD, 2)), HOLD, 1)


def saturate(u: np.ndarray, v_min: float = 0.0) -> np.ndarray:
    """The teacher's bounds v_min <= v_x and |omega| <= omega_max, then the shared HM-c speed cap."""
    return cap(np.stack([np.maximum(u[..., 0], v_min), np.clip(u[..., 1], -OMEGA_MAX, OMEGA_MAX)], -1))


def stalled(trail: np.ndarray) -> bool:
    """Under STALL_M of net displacement over the last STALL_S, or a mean |v_x| under SLOW_V over SLOW_S."""
    n, m = round(STALL_S / DT), round(SLOW_S / DT)
    far = len(trail) >= n and np.hypot(*(trail[-1, :2] - trail[-n, :2])) < STALL_M
    return bool(far or (len(trail) >= m and trail[-m:, 2].mean() < SLOW_V))


def follow(track: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """The track with xy appended when it lies RES or more from the newest point, cut to the last BACK_M."""
    if len(track) and np.hypot(*(xy - track[-1])) < RES:
        return track
    track = np.vstack([track, xy])
    arc = np.cumsum(np.hypot(*np.diff(track, axis=0).T)[::-1])  # path length back from the newest point
    return track[len(track) - 1 - np.searchsorted(arc, BACK_M, side="right") :]


def reverse(back: np.ndarray, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The back-off command (-V_REV, omega) at pose and the track left (newest first): its leading points
    abeam of or ahead of the base are passed; omega steers the rear at the first point at least BACK_LOOK off
    (else the last) by pure pursuit."""
    rear = -np.array([np.cos(pose[2]), np.sin(pose[2])])
    back = back[np.argmax(np.append((back - pose[:2]) @ rear > 0, True)) :]
    if not len(back):
        return np.zeros(2), back
    d = back - pose[:2]
    far = np.hypot(*d.T) >= BACK_LOOK
    g = d[np.argmax(far) if far.any() else -1]
    a = np.arctan2(g[1], g[0]) - pose[2] - np.pi
    omega = 2 * V_REV * np.sin(np.arctan2(np.sin(a), np.cos(a))) / np.hypot(*g)
    return saturate(np.array([-V_REV, omega]), -V_REV), back


def gap(clear, res: float):
    """Clearance beyond a footprint disc: the cell-centre clearance less R_DISC and one cell, the most a
    cell-centre distance can overstate the distance to an occupied cell's edge from a point in a cell."""
    return clear - R_DISC - res


def discs(traj: np.ndarray) -> np.ndarray:
    """Centres (..., 2, 2) of the two footprint discs at poses (..., 3)."""
    off = X_DISC * np.stack([np.cos(traj[..., 2]), np.sin(traj[..., 2])], -1)
    return np.stack([traj[..., :2] + off, traj[..., :2] - off], -2)


def weight(clear: np.ndarray, res: float) -> np.ndarray:
    """Cost-to-go cell weights of the base position: inf on occupancy; W_BLOCK where a footprint disc there
    would overlap it (dear but passable, so a neck the base stands in or may still fit through never cuts
    it off from the carrot); 1 + W_INFL down to 1 over the MARGIN beyond."""
    d = gap(clear, res)
    w = np.where(d > 0, 1.0 + W_INFL * np.maximum(0.0, 1.0 - d / MARGIN) ** 2, W_BLOCK)
    return np.where(clear > 0, w, np.inf)


def field(grid: Grid, clear: np.ndarray, people: np.ndarray, carrot, xy) -> planner.Field:
    """The progress term's cost-to-go to the carrot within the view round xy, every person slower than
    V_STILL (people rows x, y, v_x, v_y) an occupied disc of R_PERSON + STAND_M. Base positions where a
    footprint disc would overlap that disc are blocked, not dear as by other occupancy: a dear band is
    crossed whenever no way round lies in view, and its slope (W_BLOCK per metre) would outweigh the
    social cost."""
    ny, nx = clear.shape
    cx = grid.origin[0] + (np.arange(nx) + 0.5) * grid.res
    cy = grid.origin[1] + (np.arange(ny) + 0.5) * grid.res
    near = np.full(clear.shape, np.inf)  # clearance from the standing people's discs
    for x, y in people[np.hypot(*people[:, 2:].T) < V_STILL, :2]:
        near = np.minimum(near, np.hypot(cx[None] - x, cy[:, None] - y) - R_PERSON - STAND_M)
    w = np.where(gap(near, grid.res) > 0, weight(np.minimum(clear, near), grid.res), np.inf)
    return planner.field(grid, w, carrot, xy, W_BLOCK)


def rollout(pose: np.ndarray, twist: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Poses (K, H, 3) under commands u (K, H, 2) from pose (x, y, yaw) and twist (v_x, omega)."""
    a = DT / TAU_CMD
    c = np.broadcast_to(np.asarray(twist, float), (len(u), 2)).copy()
    p = np.broadcast_to(np.asarray(pose, float), (len(u), 3)).copy()
    out = np.empty((*u.shape[:2], 3))
    for h in range(u.shape[1]):
        c += a * (u[:, h] - c)
        vx, om = c.T
        vy = KAPPA_C * om
        cs, sn = np.cos(p[:, 2]), np.sin(p[:, 2])
        p += DT * np.stack([cs * vx - sn * vy, sn * vx + cs * vy, om], 1)
        out[:, h] = p
    return out


def occupancy_gap(traj: np.ndarray, grid: Grid, clear) -> np.ndarray:
    """Clearance (K, H) beyond the footprint's discs from occupancy along rollouts traj (K, H, 3)."""
    return gap(lookup(clear, grid, discs(traj)), grid.res).min(-1)


def person_gap(xy: np.ndarray, people: np.ndarray) -> np.ndarray:
    """Clearance (K, N, H) of the body's circle (positions xy (K, H, 2)) from each person's disc, the people
    (rows x, y, v_x, v_y) at constant velocity."""
    t = DT * np.arange(1, xy.shape[1] + 1)
    at = people[:, None, :2] + t[None, :, None] * people[:, None, 2:]  # (N, H, 2)
    return np.linalg.norm(xy[:, None] - at[None], axis=-1) - R_BODY - R_PERSON


def cost(traj, u, prev, pose, ctg: planner.Field, grid: Grid, clear, people: np.ndarray) -> np.ndarray:
    """Rollout costs (K,): people are rows (x, y, v_x, v_y) in the map frame."""
    xy = traj[..., :2]
    j = W_GOAL * planner.at(ctg, xy).mean(1)
    d = occupancy_gap(traj, grid, clear)
    j += W_CLEAR * (np.maximum(0.0, MARGIN - d) ** 2).mean(1) + W_HIT_OCC * (d < 0).mean(1)
    if len(people):
        dp = person_gap(xy, people)
        social = np.where(np.hypot(*people[:, 2:].T) < V_STILL, PASS_M, SOCIAL)[:, None]
        j += W_SOCIAL * (np.maximum(0.0, social - dp) ** 2).max(1).mean(1) + W_HIT * (dp < 0).any((1, 2))
        rel = people[:, :2] - pose[:2]
        ahead = rel @ [np.cos(pose[2]), np.sin(pose[2])] > 0
        if (ahead & (np.hypot(*rel.T) < R_BODY + R_PERSON + SOCIAL)).any():
            j += W_SPIN * (np.abs(u[..., 1]) * np.maximum(0.0, 1.0 - np.abs(u[..., 0]) / V_SLOW)).mean(1)
    return j + W_SMOOTH * ((u[:, 0] - prev) ** 2 / SIGMA**2).sum(1) / H


def step(chain: Chain, pose, twist, carrot, grid: Grid, clear, people, seed: int, k: int):
    """One teacher step: the smoothed command (v_x, omega) and the chain's next state."""
    pose = np.asarray(pose, float)
    trail = np.vstack([chain.trail, [[pose[0], pose[1], abs(twist[0])]]])[-round(STALL_S / DT) :]
    track = follow(chain.track, pose[:2])
    stuck = stalled(trail) and np.hypot(*(np.asarray(carrot) - pose[:2])) > GOAL_M
    since = chain.stuck + 1 if stuck else 0
    ctg = field(grid, clear, people, carrot, pose[:2])
    back, last = chain.back, chain.last
    due = since >= round(BACK_AFTER_S / DT) and k - last >= round(BACK_EVERY_S / DT)
    if not len(back) and due and ctg.sealed:
        back, last = track[::-1], k
    if len(back) and ctg.sealed:
        u, back = reverse(back, pose)
        traj = rollout(pose, twist, np.tile(u, (1, H, 1)))  # held over the horizon: clear of everything?
        if (
            len(back)
            and (occupancy_gap(traj, grid, clear) >= 0).all()
            and (person_gap(traj[..., :2], people) >= 0).all()
        ):
            cmd = chain.prev + DT / TAU_CMD * (u - chain.prev)
            return cmd, Chain(np.tile(u, (H, 1)), cmd, trail, track, back, since, last)
    v_min = -V_REV if stuck else 0.0
    u = saturate(chain.plan + (WIDEN if stuck else 1.0) * SIGMA * noise(seed, k), v_min)
    u[0], u[1] = saturate(chain.plan, v_min), 0.0  # the warm start under this step's bound, and stopping
    j = cost(rollout(pose, twist, u), u, chain.prev, pose, ctg, grid, clear, people)
    w = np.exp(-(j - j.min()) / TEMP)
    plan = saturate(np.tensordot(w / w.sum(), u, 1), v_min)
    cmd = chain.prev + DT / TAU_CMD * (plan[0] - chain.prev)
    return cmd, Chain(np.vstack([plan[1:], plan[-1:]]), cmd, trail, track, back[:0], since, last)


def dart(cmd: np.ndarray, seed: int, k: int) -> np.ndarray:
    """DART driving: the teacher's command plus Gaussian noise drawn from (seed, k), saturated; the label
    stays the clean command [@laskey2017dart]. The v_x bound is 0, or the command's own when it reverses."""
    return saturate(cmd + DART_SD * np.random.default_rng([seed, k, 1]).standard_normal(2), min(0.0, cmd[0]))
