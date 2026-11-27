"""DAgger rounds on T1 rooms (docs/04 E7 and "Datasets"; docs/05 6.4, 6.6; docs/06 2.1): the learner drives,
the teacher labels the visited states offline (flybrain/teacher, project env). A smoke, not a result; not
yet run on a T1 batch (none exists before the data drive, PI decision 39).

The rollouts are the batched closed loop's (sim/tasks/closed_loop_batch.py on rooms of a T1 twin batch: its
t1_rooms, the planner routes, rl_env.build's scene, the lockstep loop). Every episode's streams carry what
flybrain/teacher/labels.label reads (closed_loop_batch.scene_streams and teacher_view), so
``flybrain.teacher.run_labels.stored_all`` labels it offline.

IL-GRU: a bundle whose config names the arm ``il_gru: [il_gru, <policy npz>]`` (named so that
scripts/score_closed_loop.py classes it as a reference arm; sim/tasks/controller.Gru: u_goal plus the
policy's residual, read from the previous frame's docs/05 6.6 observation; the bundle holds a copy of the
policy). Its streams carry the observation rows the policy read (``obs``, one per step, the command at step
k reading row k - 1); ``driven`` collects a round's episodes for baselines/il_gru/run.py's refit
(``--dagger <run> ...``). Until sprint 30a this module ran one loop room per process through
sim/tasks/closed_loop.py; its three runs of 2026-10-10 hold that form (docs/decisions/wp6-il-gru-smoke.md)
and are not read here.

The core and N6 arms (``next_round``, docs/04 "Datasets": a teacher-data fit, then ROUNDS rounds of
EPISODES_PER_ROUND episodes per instance, baselines/il_core): round k's episodes are driven by the bundle
with round k - 1's readouts (the run config's ``dagger_round``, 0 the bundle's own); each is labelled with
the pilot's teacher seed, its target y - u_goal (u_goal the bundle's law on the label's f_c, as
controller.prepare) against the DN state the readout read (``dn_hz``: the core's filtered rates, or N6's
projected currents); baselines/il_core.dagger aggregates the teacher round (the bundle's pilot states and
labels, rebuilt and checked against the bundle's own fit) with rounds 1..k, one scene block per episode, and
ridge.refit gives round k's readouts, written beside the bundle's (readout_<name>.dagger<k>.npz and
dagger<k>.yaml with the episodes, their conditions, their streams' and labels' SHA-256, the counts and the
lambdas), never over a round already written. An episode under a condition neither nominal nor in the run
config's declared seen set is refused (``seen``).

    uv run --frozen --extra frontend python -m sim.tasks.controller <bundle config naming the arm>
    scripts/polite_run.sh -c 6 -m 48G -g 0 -- env OMNI_KIT_ACCEPT_EULA=YES timeout 3600 \\
        ~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python sim/tasks/closed_loop_batch.py --envs 0 1 2 3 \\
        --config <run config: the T1 twin batch, dagger_round k - 1> --arm A --condition nominal --bundle B
    uv run --frozen --extra frontend python -m sim.tasks.dagger <bundle> --round <run> [<run> ...] \\
        [--round <run> ...]
"""

from __future__ import annotations

import argparse
import datetime as _dt
from pathlib import Path

import numpy as np
import yaml

from baselines import il_core
from flybrain.connectome.sources import sha256_file


def episodes_of(run: Path) -> list[tuple[Path, dict]]:
    """A batched run's episodes with their manifests, in episode order; each one's streams checked."""
    out = []
    for m in sorted(Path(run).glob("*/manifest.yaml")):
        doc = yaml.safe_load(m.read_text())
        if sha256_file(m.parent / "streams.npz") != doc["files"]["streams.npz"]:
            raise ValueError(f"{m.parent}: streams.npz differs from its manifest")
        out.append((m.parent, doc))
    return out


def round_episodes(runs: list[Path]) -> list[tuple[Path, dict]]:
    """The episodes of one round's batched runs, in run and episode order (``episodes_of``); an episode
    directory listed twice (a run named twice) is refused rather than aggregated twice."""
    out, dirs = [], set()
    for r in runs:
        for d, doc in episodes_of(r):
            if d.resolve() in dirs:
                raise ValueError(f"{d}: listed twice in this round")
            dirs.add(d.resolve())
            out.append((d, doc))
    return out


def seen(d: Path, doc: dict) -> None:
    """Refuses an episode run under a held-out condition: only nominal and the seen set enter DAgger data
    (docs/04 1.7: held-out perturbations never enter training or DAgger data; PI decision 45). The seen set
    is the run config's ``seen`` list, by name, as the episode's manifest records it (none when absent);
    every name in it must be of the T4.S family. The name prefix alone no longer admits a condition."""
    c, names = doc["condition"], doc["parameters"].get("seen", [])
    if bad := [n for n in names if not n.startswith("T4.S")]:
        raise ValueError(f"{d.name}: seen set {bad} outside the T4.S family")
    if c != "nominal" and c not in names:
        raise ValueError(f"{d.name}: condition {c} is held out; DAgger data take nominal and the seen set "
                         f"{names} only")  # fmt: skip


def driven(runs: list[Path], policy_sha256: str) -> list[Path]:
    """The episodes of batched runs ``runs`` that the policy with this SHA-256 drove (an IL-GRU arm's
    manifest names its policy's), in run and episode order; each one's streams checked against its
    manifest, its condition a seen one (``seen``) and none listed twice. Raises when none was."""
    eps = []
    for d, doc in round_episodes(runs):
        if doc["parameters"].get("policy_sha256") == policy_sha256:
            seen(d, doc)
            eps.append(d)
    if not eps:
        names = [Path(r).name for r in runs]
        raise ValueError(f"no episode of {names} was driven by policy {policy_sha256[:16]}")
    return eps


def teacher_round(bundle: Path, doc: dict) -> tuple[dict, np.ndarray, list[int], int]:
    """The bundle's teacher-data round as controller.prepare fitted it: per state name the pilot's stored
    states (their SHA-256 checked against the bundle's sources), the targets e (T, 2), the episodes' lengths
    and the pilot's teacher seed."""
    from flybrain.readout.goal import law_of, linear_law
    from flybrain.teacher import run_labels
    from sim.tasks import controller as ctl

    cfg = doc["config"]
    pilot = ctl.REPO / cfg["pilot"]
    eps, labs, _ = run_labels.pilot(pilot)
    if [d.name for d in eps] != doc["pilot_episodes"]:
        raise ValueError(f"{pilot.name}: the pilot's episodes are not the bundle's")
    files = ctl.state_files(pilot, cfg["arms"], eps)
    if {n: [sha256_file(f) for f in fs] for n, fs in files.items()} != doc["sources"]["states"]:
        raise ValueError(f"{pilot.name}: the stored states differ from the bundle's sources")
    f_c, y = (np.concatenate([lb[k] for lb in labs]) for k in ("f_c", "y"))
    seed = yaml.safe_load((pilot / "run_card.yaml").read_text())["config"]["teacher_seeds"][0]
    e = y - linear_law(law_of(bundle)[0], f_c)
    return ctl.stored_states(files, ctl.n6_seeds(cfg["arms"])), e, [len(lb["t"]) for lb in labs], seed


def learner_round(bundle: Path, runs: list[Path], k: int, names: set, seed: int) -> dict:
    """Round k's episodes (every episode of ``runs``, driven by ``bundle`` with round k - 1's readouts) per
    state name: lists of (x (T, n_dn) the streams' dn_hz, e (T, 2), episode dir, condition, streams and
    labels SHA-256), labelled offline at the teacher seed ``seed`` (run_labels.stored_all, a process pool)
    once every episode is checked; a held-out condition and an episode listed twice are refused."""
    from flybrain.readout.goal import law_of, linear_law
    from flybrain.teacher import run_labels

    law = law_of(bundle)[0]
    eps = round_episodes(runs)
    for d, doc in eps:
        n, prev = doc["parameters"]["readout"], doc["parameters"]["dagger_round"]
        if doc["sources"]["bundle"] != bundle.name or prev != k - 1 or n not in names:
            raise ValueError(f"{d.name}: arm {doc['arm']} of bundle {doc['sources']['bundle']} at DAgger "
                             f"round {prev}; round {k} takes the core and N6 arms of {bundle.name} at "
                             f"round {k - 1}")  # fmt: skip
        seen(d, doc)
    out = {n: [] for n in sorted(names)}
    for (d, doc), lab_dir in zip(eps, run_labels.stored_all([(d, seed) for d, _ in eps]), strict=True):
        n = doc["parameters"]["readout"]
        lab = run_labels.read(lab_dir)
        with np.load(d / "streams.npz") as z:
            x = z["dn_hz"].astype(np.float64)
        e = lab["y"] - linear_law(law, lab["f_c"])
        out[n].append((x, e, d, doc["condition"], doc["files"]["streams.npz"],
                       sha256_file(lab_dir / "labels.npz")))  # fmt: skip
    return out


def next_round(bundle: Path, rounds: list[list[Path]]) -> Path:
    """DAgger round k = len(rounds) of the bundle's core and N6 readouts: the teacher round and rounds 1..k
    (each a list of batched runs) aggregated by baselines/il_core.dagger, every round holding
    il_core.EPISODES_PER_ROUND episodes per readout; the fits of the earlier rounds must equal the stored
    ones (the bundle's own for round 0). Writes readout_<name>.dagger<k>.npz and dagger<k>.yaml beside the
    bundle's files, never over them; returns dagger<k>.yaml."""
    from flybrain.openloop.blocks import episode_blocks
    from sim.tasks import controller as ctl

    bundle, k = Path(bundle), len(rounds)
    if not 1 <= k <= il_core.ROUNDS:
        raise ValueError(f"DAgger round {k}: the schedule has rounds 1 to {il_core.ROUNDS}")
    doc = yaml.safe_load((bundle / "bundle.yaml").read_text())
    x0, e0, lengths, seed = teacher_round(bundle, doc)
    outs = [bundle / f"dagger{k}.yaml", *(bundle / ctl.readout_file(n, k) for n in x0)]
    if any(f.exists() for f in outs):
        raise FileExistsError(f"{bundle.name}: DAgger round {k} is already written")
    learner = [learner_round(bundle, runs, j + 1, set(x0), seed) for j, runs in enumerate(rounds)]
    fits, record = {}, {}
    for n in sorted(x0):  # every fit and check before anything is written
        counts = [len(r[n]) for r in learner]
        if counts != [il_core.EPISODES_PER_ROUND] * k:
            raise ValueError(f"{n}: {counts} episodes in rounds 1 to {k}, the schedule takes "
                             f"{il_core.EPISODES_PER_ROUND} per round")  # fmt: skip
        data, first = [(x0[n], e0, episode_blocks(lengths))], len(lengths)
        for r in learner:  # one scene block per episode, block ids distinct across rounds
            x, e = (np.concatenate([ep[i] for ep in r[n]]) for i in (0, 1))
            data.append((x, e, first + episode_blocks([len(ep[0]) for ep in r[n]])))
            first += len(r[n])
        *earlier, fits[n] = il_core.dagger(data)
        for j, fit in enumerate(earlier):
            with np.load(bundle / ctl.readout_file(n, j)) as z:
                if not all(np.array_equal(fit[key], z[key]) for key in fit):
                    raise ValueError(f"{n}: the refit of round {j} differs from {ctl.readout_file(n, j)}")
        eps = [[{"episode": f"{d.parent.name}/{d.name}", "condition": c, "streams_sha256": a,
                 "labels_sha256": b} for *_, d, c, a, b in r[n]] for r in learner]  # fmt: skip
        record[n] = {
            "lambda": float(fits[n]["lam"]),
            "samples": sum(len(x) for x, *_ in data),
            "episodes": eps,
        }
    files = {}
    for n, fit in fits.items():
        f = ctl.readout_file(n, k)
        np.savez(bundle / f, **fit)
        files[f] = sha256_file(bundle / f)
    out = {
        "built_by": "sim/tasks/dagger.py", "bundle": bundle.name, "bundle_files": doc["files"], "round": k,
        "built_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"), "teacher_seed": seed,
        "schedule": {"rounds": il_core.ROUNDS, "episodes_per_round": il_core.EPISODES_PER_ROUND},
        "labels": "y - u_goal, u_goal the bundle's law on the label's f_c; x the streams' dn_hz",
        "readouts": record, "files": files,
        "status": "DAgger smoke, not a result; stand-ins for the PI's open decisions throughout",
    }  # fmt: skip
    outs[0].write_text(yaml.safe_dump(out, sort_keys=False), encoding="utf-8")
    return outs[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="the next DAgger round of a bundle's core and N6 readouts")
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--round", dest="rounds", nargs="+", type=Path, action="append", required=True,
                    help="one round's batched runs, rounds in order")  # fmt: skip
    a = ap.parse_args()
    print(next_round(a.bundle, a.rounds))
