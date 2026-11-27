"""The H4 design of docs/04 E7 as data: arms, seeds, trainable parameters, courses and their order.

Learner {DAgger, PPO} x architecture {frozen core with linear readout, GRU at matched trainable
parameters}, plus IL-N5 and IL-N6; the standard-size PPO-GRU is the robot reference (one seed), the -fv GRUs
run in the twin only. Five seeds are trained per arm and the first three in registered order go to the
robot, each once on ten courses (five in each of environments A and B, each with its twin). Every learned
policy is a residual on u_goal. GRU sizes are baselines/common.gru_size, the rule the GRU modules use (the
trainable count nearest to 2(N_DN + 1) at matched size, PPO's log-SD counted); inputs are
baselines/common.observation (at RE0 64 luminance sectors, the measured twist (v_x, v_y, omega) and f_c,
docs/05 6.6). The run order within a
course is a row of a Williams square over the policies, labels shuffled by a registered seed [design]; ten
courses cannot balance 19 policies, so the rows run are a seeded subset: every policy once per course,
positions and first-order carryover not balanced.
"""

from __future__ import annotations

import numpy as np

from baselines.common import N_DN, N_SECTORS, gru_size
from flybrain.readout.goal import n_params

SEEDS_TRAINED, SEEDS_ROBOT, COURSES_PER_ENV, ENVS = 5, 3, 5, ("A", "B")


def arms(n_dn: int = N_DN) -> list[dict]:
    """One row per arm: learner, architecture, inputs, trainable parameters, seeds trained and run (on the
    robot and its twins, or the twins only)."""
    head = n_params(n_dn)
    _, hi, gi = gru_size(N_SECTORS, "matched")  # 64 luminance sectors (RE0)
    _, hr, gr = gru_size(N_SECTORS, "matched", log_sd=True)
    _, hs, gs = gru_size(1442, "standard", log_sd=True)  # every column

    def row(arm, learner, arch, inputs, params, run=SEEDS_ROBOT, robot=True, role="H4 cell"):
        return {
            "arm": arm,
            "learner": learner,
            "architecture": arch,
            "inputs": inputs,
            "params": params,
            "seeds_trained": SEEDS_TRAINED,
            "seeds_run": run,
            "robot": robot,
            "role": role,
        }

    core = "frozen core, linear readout"
    return [
        row("core-IL", "DAgger", core, "DN pool", head),
        row("core-RL", "PPO", core, "DN pool", head),
        row("GRU-IL", "DAgger", f"GRU {hi} units", "luminance sectors, twist, f_c", gi),
        row("GRU-RL", "PPO", f"GRU {hr} units", "luminance sectors, twist, f_c", gr),
        row("IL-N5", "DAgger", "median N5 instance, linear readout", "DN pool", head, role="attribution"),
        row("IL-N6", "DAgger", "no core, linear readout", "N6 vector", head, role="attribution"),
        row(
            "PPO-GRU-std", "PPO", f"GRU {hs} units", "every column, twist, f_c", gs, 1, role="robot reference"
        ),
        row(
            "IL-GRU-fv",
            "DAgger",
            f"GRU {hi} units",
            "pooled flyvis sectors (projected to 64), twist, f_c",
            gi,
            robot=False,
            role="twin only",
        ),
        row(
            "PPO-GRU-fv",
            "PPO",
            f"GRU {hr} units",
            "pooled flyvis sectors (projected to 64), twist, f_c",
            gr,
            robot=False,
            role="twin only",
        ),
    ]


def williams(n: int) -> np.ndarray:
    """Williams Latin square: orders of 0..n-1, first-order carryover balanced over all its rows (2n rows
    when n is odd)."""
    first = [0] + [(k + 1) // 2 if k % 2 else n - k // 2 for k in range(1, n)]
    rows = [[(f + r) % n for f in first] for r in range(n)]
    return np.array(rows + ([r[::-1] for r in rows] if n % 2 else []))


def courses() -> list[dict]:
    """Course id and environment: five per environment, each with its twin."""
    return [{"course": f"{e}{i + 1}", "env": e} for e in ENVS for i in range(COURSES_PER_ENV)]


def schedule(table: list[dict], seed: int) -> list[dict]:
    """Run order per course: every (arm, seed) on the robot once, course i in row i of a Williams square
    over the policies, whose labels are shuffled by ``seed``; with fewer courses than the square's rows,
    positions and carryover are not balanced."""
    pol = [f"{a['arm']}/s{s}" for a in table if a["robot"] for s in range(a["seeds_run"])]
    pol = [pol[i] for i in np.random.default_rng(seed).permutation(len(pol))]
    sq = williams(len(pol))
    return [{**c, "order": [pol[j] for j in sq[i]]} for i, c in enumerate(courses())]


def totals(table: list[dict]) -> dict:
    """Real trials, twin episodes (one per course and policy run) and trained policies."""
    n = len(courses())
    return {
        "real_trials": n * sum(a["seeds_run"] for a in table if a["robot"]),
        "twin_episodes": n * sum(a["seeds_run"] for a in table),
        "trained_policies": sum(a["seeds_trained"] for a in table),
    }
