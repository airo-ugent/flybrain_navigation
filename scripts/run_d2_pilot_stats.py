"""D2 pilot statistics on the stored sprint 8 GPU pilot: SESOI, reliability, target variance, handicap
calibration and the outcome forecast. A smoke of the D2 shape on simulated replay only, not a result.

    scripts/polite_run.sh -c 6 -m 48G -t d2-stats -- \\
        uv run --frozen --extra frontend python -I scripts/run_d2_pilot_stats.py [--pilot HASH] [--leak HASH]

Input: openloop_pilot/5a875502d72c72ad (16 scene blocks of 30 s, the connectome and two pilot instances
each of N5, N1 and N3c, DN-pool states stored) and the sprint 10 closed-loop scores. The statistic is
I_deg = I - I_ego on T4.1, the only H1 condition with an ego render; I_nom the same on nominal (docs/04 E3
steps 1 and 2). Each instance's outer-fold predictions are recomputed from the stored states (checked
against the pilot's I) and reduced to per-block sums, so I on any multiset of blocks is exact: the two
halves (alternate blocks) and the block bootstrap. Delta from the rung medians (analysis/sesoi.py); the
replay length and split-half reliabilities (analysis/reliability.py); the target variance from the pilot's
teacher summary; the handicap curves of I_nom against level and the null calibration per rung
(analysis/handicap.py); the descriptive classes at K = 2 (a rung goal-confounded under leak check (b) of
the leak_checks run --leak is unresolved) and the forecast over z ~ U(0, 3) at K = 99. --pilot names
another openloop_pilot directory (e.g. the sensitivity run's); its roles are already in its state names.

Outputs: data/derived/D2_pilot_stats/<hash>/ (results.yaml, manifest.yaml with source hashes), figures
data/figures/D2_pilot/<run>/, MLflow experiment D2-pilot.

On a pilot without ego streams (ego: []) the statistic falls back to the uncorrected I (T4.1 and nominal,
the declared secondary); a pilot without N5 takes the N5 median from --n5-from (another pilot's stored
values of the same statistic). --subject NAME plays a random-instance sensitivity run on the stored states:
that instance takes the role "connectome" and the identity joins its rung as <rung>-<id6> (the (b)
verdicts are recomputed from the leak run's per-instance values under the swap). --figures names the figure
folder; --root (default data/) moves the outputs and figures (MLflow follows MLFLOW_TRACKING_URI).

Replay per rung (PI decision 5, not yet registered; docs/decisions/wp3-replay-per-rung.md): a pilot run with
``replay_s`` stores each rung's instances on that rung's first blocks and the connectome on the most. Every
paired quantity of a rung (halves, classes, bootstrap) is then taken on that rung's blocks, the connectome
rescored on them; the reliability rule's recommendation is reported beside the configured replay (the run
card's ``replay_s``) and the replay the noise was measured on. A pilot without it uses every block for all.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from analysis import directional as dr
from analysis import handicap as hc
from analysis import leak_checks as lc
from analysis import reliability as rl
from analysis import sesoi as se
from analysis.nominal_adjust import error_ratio
from analysis.rank_test import effect, holm, lower_p, rank_p
from flybrain.connectome.sources import sha256_file
from flybrain.provenance.run_card import REPO_ROOT, git_state, log
from flybrain.readout.features import standardiser
from flybrain.readout.goal import fit_g_hat
from flybrain.readout.ridge import nested_cv, r2
from flybrain.teacher import run_labels

DERIVED = REPO_ROOT / "data" / "derived"
PILOT, LEAK = "5a875502d72c72ad", "d6c34e5e924d6a4e"  # defaults: the sprint 8 GPU pilot, its leak checks
CLOSED = DERIVED / "closed_loop_scores" / "d0803a34ede7f01f"
EXPERIMENT, FIG_EXPERIMENT = "D2-pilot", "D2_pilot"
SMOKE = ("smoke of the D2 shape on simulated replay only (no real pilot session); K = 2 per rung; "
         "stand-ins for the PI's open decisions")  # fmt: skip
STAND_INS = [
    "Poisson background 2 Hz at gain 0.06875 mV", "band 0.5 to 5 Hz",
    "g_fe 0.05 from the pilot (30 Hz target)", "ties_fixed", "no synapse threshold", "histamine excitatory",
    "s = 1", "units off",
    "N3c as the type-level rung (change share 0.82)", "teacher at 1,024 samples with the 0.9 bar",
    "g_hat zeroed where its out-of-fold R² <= 0", "the GPU engine step with rate-level parity",
    "16-room batch 20261009T083448Z as the pilot material",
    "sprint 8 GPU pilot 5a875502d72c72ad as the pilot results",
]  # fmt: skip
RUNGS, CONFIRMATORY = ("N5", "N1", "N3c"), ("N1", "N3c")
STREAMS = ("nominal", "ego/nominal", "T4.1", "ego/T4.1")
LEVELS = {"gaussian": (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),  # feature SDs
          "subsample": (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)}  # share of DN columns dropped  # fmt: skip
BLOCK_S, PLANNED_S = 30.0, 1800.0  # replay per block; planned per held-out H1 condition (docs/04 A3)
N_BOOT, SEED = 1000, 0
STATISTIC = {  # by whether the pilot stored the ego streams
    True: "I_deg = I - I_ego on T4.1 (the only H1 condition with an ego render); I_nom on nominal",
    False: "I_deg = I on T4.1, uncorrected (the pilot stored no ego streams, so I - I_ego, the H1 statistic, "
    "cannot be formed; this is its declared secondary); I_nom = I on nominal",
}


def perpendicular_error(res: dict, manifest: dict) -> tuple[np.ndarray, np.ndarray]:
    """e_perp over the pooled blocks from the pilot's seed-0 label dirs, under the g_hat rule."""
    labs = [run_labels.read(run_labels.OUT / manifest["labels"][b][0]) for b in res["blocks"]]
    n_t = [len(lb["e"]) for lb in labs]
    blocks = np.repeat(np.arange(len(labs)), n_t)
    e, f_c = (np.concatenate([lb[k] for lb in labs]) for k in ("e", "f_c"))
    g_oof, _ = fit_g_hat(f_c, e, blocks)
    r2_g = r2(e, g_oof)
    if not np.allclose(r2_g, res["teacher"]["r2_e_on_f_c"], atol=1e-9):
        raise SystemExit(f"g_hat R² {r2_g} differs from the pilot's {res['teacher']['r2_e_on_f_c']}")
    return e - np.where(r2_g > 0, g_oof, 0.0), blocks


def streams(res: dict) -> list[str]:
    """The stream keys of STREAMS that the pilot stored (every block holds the same)."""
    return [k for k in STREAMS if k in res["streams"][res["blocks"][0]]]


def features(pilot: Path, name: str, res: dict, nb: int) -> dict[str, np.ndarray]:
    """DN-pool features per stream key over the first nb blocks, (T, n_dn) float64; name is the stored state
    name."""
    parts = {k: [] for k in streams(res)}
    for b in res["blocks"][:nb]:
        with np.load(pilot / "states" / name / f"{b}.npz") as f:
            x = f["features"]
        for k in parts:
            parts[k].append(x[res["streams"][b].index(k)])
    return {k: np.concatenate(v).astype(np.float64) for k, v in parts.items()}


def block_sums(y: np.ndarray, pred: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """(blocks, 4, outputs): n, sum y, sum y², squared error per block."""
    return np.stack([np.stack([np.full(y.shape[1], (blocks == b).sum()), y[blocks == b].sum(0),
                               (y[blocks == b] ** 2).sum(0), ((y - pred)[blocks == b] ** 2).sum(0)])
                     for b in np.unique(blocks)])  # fmt: skip


def r2_of(s: np.ndarray, idx) -> float:
    """I (mean over outputs of the unclipped R²) on the blocks idx (repeats allowed)."""
    n, sy, syy, sse = s[idx].sum(0)
    return float(np.mean(1.0 - sse / (syy - sy**2 / n)))


def score(x: dict[str, np.ndarray], ep: np.ndarray, blocks: np.ndarray) -> dict[str, np.ndarray]:
    """Per-block sums of the nested-CV predictions per stream key of x."""
    return {k: block_sums(ep, nested_cv(v, ep, blocks)["pred"], blocks) for k, v in x.items()}


def stat(s: dict, idx, kind: str) -> float:
    """I_deg (T4.1) or I_nom (nominal), each minus I_ego (uncorrected without ego streams), on blocks idx."""
    c = "T4.1" if kind == "deg" else "nominal"
    i = r2_of(s[c], idx)
    return i - r2_of(s[f"ego/{c}"], idx) if f"ego/{c}" in s else i


def handicapped(x: np.ndarray, kind: str, level: float, sd: np.ndarray, order: np.ndarray) -> np.ndarray:
    """One stream under the handicap; the same noise draw (or columns) for every stream of an instance."""
    if kind == "gaussian":
        return hc.gaussian(x, level, sd, np.random.default_rng(SEED))
    return hc.subsample(x, level, order)


def stored_blocks(res: dict, name: str) -> int:
    """Blocks the pilot stored for a state name (every block for a pilot without per-rung replay)."""
    return res.get("replay", {}).get("blocks_per_role", {}).get(name, len(res["blocks"]))


def upto(ep: np.ndarray, blocks: np.ndarray, nb: int) -> tuple[np.ndarray, np.ndarray]:
    """e_perp and block ids on the first nb blocks."""
    m = blocks < nb
    return ep[m], blocks[m]


def replay_plan(res: dict, store: dict, members: dict) -> tuple[dict, dict]:
    """Blocks per sums key: a rung's roles on the fewest any of them stored, the connectome on all it stored
    and, as "connectome@<rung>", on each rung's blocks where they are fewer; and the connectome's key per
    rung (the role swap can put an identity with more blocks into a rung: it is cut to the rung's)."""
    nb = {"connectome": stored_blocks(res, store["connectome"])}
    conn = {}
    for r, m in members.items():
        k = min(stored_blocks(res, store[n]) for n in m)
        nb |= dict.fromkeys(m, k)
        if k > nb["connectome"]:
            raise SystemExit(f"the connectome role has {nb['connectome']} blocks, rung {r} {k}: too few")
        conn[r] = "connectome" if k == nb["connectome"] else f"connectome@{r}"
        nb[conn[r]] = k
    return nb, conn


def instance_sums(pilot: Path, res: dict, store: dict, ep: np.ndarray, blocks: np.ndarray, nb: dict,
                  conn: dict, t0: float):  # fmt: skip
    """Per role (role -> stored name in store), on its nb[role] first blocks: the block sums per stream
    (checked against the pilot's I where the pilot scored the same blocks), the connectome's also on each
    rung's blocks (the keys of conn), and for the rung instances the I_nom curve per handicap kind and the
    handicap's scales (feature SDs, column order)."""
    sums, curves, scales, check = {}, {}, {}, {}
    on_rung = res.get("connectome_on_rung_blocks", {})
    for n, s in store.items():
        x = features(pilot, s, res, nb[n])
        e, bl = upto(ep, blocks, nb[n])
        every = np.arange(nb[n])
        sums[n] = score(x, e, bl)
        if nb[n] == stored_blocks(res, s):  # the pilot scored this state name on the same blocks
            check[n] = max(abs(r2_of(sums[n][k], every) - res["information_retained"][s][k]) for k in x)
        log(f"{n}: I recomputed on {nb[n]} blocks, max |difference| {check.get(n, np.nan):.2e} "
            f"({time.perf_counter() - t0:.0f} s)")  # fmt: skip
        if n == "connectome":
            for r, key in conn.items():
                if key in sums:
                    continue
                e_r, bl_r = upto(ep, blocks, nb[key])
                sums[key] = score({c: v[: len(e_r)] for c, v in x.items()}, e_r, bl_r)
                if s == "connectome" and r in on_rung:
                    got = on_rung[r]["information_retained"]
                    check[key] = max(abs(r2_of(sums[key][c], np.arange(nb[key])) - got[c]) for c in x)
            continue  # design quantities use rung-pilot instances only
        sd = standardiser(x["nominal"])[1]
        order = np.random.default_rng(SEED).permutation(x["nominal"].shape[1])
        curves[n] = {}
        for kind, levels in LEVELS.items():
            curve = [stat(sums[n], every, "nom")]
            for lv in levels[1:]:
                nom = {
                    k: handicapped(x[k], kind, lv, sd, order) for k in ("nominal", "ego/nominal") if k in x
                }
                curve.append(stat(score(nom, e, bl), every, "nom"))
            curves[n][kind] = curve
            log(f"{n} {kind}: I_nom curve {np.round(curve, 4).tolist()} ({time.perf_counter() - t0:.0f} s)")
        scales[n] = (sd, order)
    if max(check.values()) > 1e-6:
        raise SystemExit(f"recomputed I differs from the pilot's: {check}")
    return sums, curves, scales, check


def halves_of(nb: int) -> list[np.ndarray]:
    """The two halves of nb blocks: alternate blocks (even, odd)."""
    return [np.arange(0, nb, 2), np.arange(1, nb, 2)]


def reliability(sums: dict, full: dict, members: dict, d: float, closed: dict, conn: dict,
                configured: dict | None) -> dict:  # fmt: skip
    """Replay length per rung from the paired connectome-minus-instance differences on alternate blocks of
    the rung's blocks (the reliability rule's recommendation, beside the configured replay and the replay it
    was measured on), the split-half reliabilities and Deming error ratio over the rung instances, the
    closed-loop episodes."""
    per_rung = {}
    for r in members:
        nb = len(sums[conn[r]]["T4.1"])
        h = [[stat(sums[n], idx, "deg") for idx in halves_of(nb)] for n in (conn[r], *members[r])]
        a, b = (np.array([h[0][j] - hn[j] for hn in h[1:]]) for j in (0, 1))
        noise = dr.split_half_noise_sd(a, b)
        null_sd = float(np.std([full[n]["deg"] for n in members[r]], ddof=1))
        length, cap = rl.replay_length(noise, nb * BLOCK_S, null_sd, d, PLANNED_S)
        per_rung[r] = {"paired_half_a": a.tolist(), "paired_half_b": b.tolist(), "noise_sd": noise,
                       "null_sd": null_sd, "target_sd": dr.NOISE_SHARE * max(null_sd, d),
                       "replay_s_per_condition": length, "replay_blocks": int(np.ceil(length / BLOCK_S)),
                       "at_cap": cap,
                       "noise_sd_at_replay": noise * np.sqrt(nb * BLOCK_S / length)}  # fmt: skip
        if configured is not None:
            per_rung[r] |= {"configured_replay_s": configured.get(r, configured.get("default")),
                            "measured_s": nb * BLOCK_S, "measured_blocks": nb}  # fmt: skip
    inst = [n for n in full if n != "connectome" and "@" not in n]
    halves = {n: halves_of(len(sums[n]["T4.1"])) for n in inst}
    rel = {k: rl.split_half_reliability(*(np.array([stat(sums[n], halves[n][j], k) for n in inst])
                                          for j in (0, 1)))
           for k in ("deg", "nom")}  # fmt: skip
    var = {k: float(np.var([full[n][k] for n in inst], ddof=1)) for k in ("deg", "nom")}
    ratio = error_ratio(var["deg"], rel["deg"], var["nom"], rel["nom"])
    cl = closed["reliability"]
    episodes, ep_cap = dr.episode_count(cl["noise_sd"], cl["episodes_in_estimate"], 0.0, d)
    return {"halves": "alternate blocks (even, odd)",
            "measured_s_per_condition": len(sums["connectome"]["T4.1"]) * BLOCK_S,
            "planned_s_per_condition": PLANNED_S, "per_rung": per_rung, "split_half_reliability": rel,
            "instance_variance": var, "deming_error_ratio": ratio,
            "closed_loop": {"source": "closed_loop_scores/d0803a34ede7f01f", "noise_sd": cl["noise_sd"],
                            "episodes_in_estimate": cl["episodes_in_estimate"], "null_sd": 0.0, "delta": d,
                            "delta_units": "R² used on pSPL (stand-in; units differ)",
                            "episodes_per_condition": episodes, "at_cap": ep_cap}}  # fmt: skip


def calibration(kind: str, m: list[str], pilot: Path, res: dict, curves: dict, scales: dict, full: dict,
                ep: np.ndarray, blocks: np.ndarray, store: dict, nb: dict) -> dict:  # fmt: skip
    """Null calibration of one handicap kind on one rung's pilot instances m, with the handicapped I_deg
    values it needed."""
    memo = {}

    def deg_at(i: int, target: float) -> float:
        """Instance m[i]'s I_deg handicapped to nominal level target, read off its I_nom curve; unadjusted
        if the curve starts at or below target, nan if it never gets there."""
        n = m[i]
        lv = hc.level_for(LEVELS[kind], curves[n][kind], target)
        if np.isnan(lv):
            return np.nan
        if lv == 0.0:
            return full[n]["deg"]
        if (n, lv) not in memo:
            x = features(pilot, store[n], res, nb[n])
            sd, order = scales[n]
            deg = {k: handicapped(x[k], kind, lv, sd, order) for k in ("T4.1", "ego/T4.1") if k in x}
            memo[(n, lv)] = stat(score(deg, *upto(ep, blocks, nb[n])), np.arange(nb[n]), "deg")
        return memo[(n, lv)]

    cal = hc.calibration([full[n]["nom"] for n in m], [full[n]["deg"] for n in m], deg_at)
    return cal | {"handicapped": {f"{n} at {lv:.4g}": v for (n, lv), v in memo.items()}}


def pilot_classes(sums: dict, full: dict, members: dict, d: float, goal: dict, conn: dict) -> dict:
    """Descriptive classes at K = 2 per confirmatory rung, with the block-bootstrap 90% interval of D over
    the rung's blocks (the connectome on them); a rung goal-confounded under leak check (b) is unresolved."""
    rng = np.random.default_rng(SEED)
    s0 = {r: full[conn[r]]["deg"] for r in CONFIRMATORY}
    nulls = {r: np.array([full[n]["deg"] for n in members[r]]) for r in CONFIRMATORY}
    p_holm = holm(np.array([rank_p(s0[r], nulls[r]) for r in CONFIRMATORY]))
    out = {}
    for j, r in enumerate(CONFIRMATORY):
        nb = len(sums[conn[r]]["T4.1"])
        boot = np.random.default_rng(SEED).integers(0, nb, (N_BOOT, nb))
        bs0 = np.array([stat(sums[conn[r]], i, "deg") for i in boot])
        bnull = np.array([[stat(sums[n], i, "deg") for n in members[r]] for i in boot])
        ci = se.d_interval(bs0, bnull, rng)
        e = effect(s0[r], nulls[r])
        p_lower = lower_p(s0[r], nulls[r])
        out[r] = {"K": len(nulls[r]), "p_holm": float(p_holm[j]), "D": e["D"], "z": e["z"],
                  "ci90_D": list(ci), "p_lower": p_lower, "goal_leak_b": goal[r],
                  "class": se.outcome_class(p_holm[j], e["D"], ci, d, p_lower,
                                            goal[r].startswith("goal-confounded"))}  # fmt: skip
    return out


def roles(pilot: Path, names: list[str], subject: str | None) -> dict[str, str]:
    """Role -> stored state name: unchanged without a subject; with one, the subject is "connectome" and
    the identity <subject's rung>-<its id6> (as run_openloop_pilot.roles names them)."""
    if subject is None:
        return {n: n for n in names}
    if subject not in names or subject == "connectome":
        raise SystemExit(f"subject {subject} is not a rung instance of {pilot.name}")
    card = yaml.safe_load((pilot / "run_card.yaml").read_text())["config"]
    docs = [yaml.safe_load((REPO_ROOT / p / "manifest.yaml").read_text()) for p in card["instances"]]
    ident = next(d["id"][:6] for d in docs if d["rung"] == "identity")
    swap = {subject: "connectome", "connectome": f"{subject.split('-')[0]}-{ident}"}
    return {swap.get(n, n): n for n in names}


def goal_verdicts(leak_res: dict, store: dict) -> dict:
    """The leak run's (b) verdicts, or under a role swap the same two rounds on its per-instance values."""
    b = leak_res["checks"]["b_goal_leak"]
    if all(r == s for r, s in store.items()):
        return b["verdicts"]
    per = {r: leak_res["per_instance"][s] for r, s in store.items()}

    def round_(k: str) -> dict[str, bool]:
        nulls = {r: np.array([v[k] for n, v in per.items() if n.startswith(f"{r}-")]) for r in CONFIRMATORY}
        return lc.goal_leak(per["connectome"][k], nulls, b["delta"])

    return lc.goal_verdicts(round_("b_goal_r2"), round_("b_goal_r2_extended"))


def n5_median(n5_from: str | None, ego: bool) -> tuple[float, str]:
    """Median N5 statistic (I_deg) from n5_from's stored values, for a pilot without N5; and that source."""
    if n5_from is None:
        raise SystemExit("the pilot has no N5 instances: give --n5-from <openloop_pilot hash>")
    src = yaml.safe_load((DERIVED / "openloop_pilot" / n5_from / "results.yaml").read_text())
    table = src["I_minus_I_ego"] if ego else src["information_retained"]
    vals = [v["T4.1"] for n, v in table.items() if n.startswith("N5-")]
    return float(np.median(vals)), f"openloop_pilot/{n5_from}/results.yaml ({len(vals)} N5 instances, stored)"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pilot", default=PILOT, help="openloop_pilot/<hash>")
    ap.add_argument("--leak", default=LEAK, help="leak_checks/<hash> on the same pilot")
    ap.add_argument("--n5-from", help="openloop_pilot/<hash> whose stored N5 values give the N5 median")
    ap.add_argument("--subject", help="a rung instance (e.g. N1-c11471) that plays the connectome")
    ap.add_argument("--figures", default=FIG_EXPERIMENT, help="figure folder under data/figures")
    ap.add_argument("--root", type=Path, default=REPO_ROOT / "data", help="derived/ and figures/ go under it")
    args = ap.parse_args(argv)
    pilot, leak = DERIVED / "openloop_pilot" / args.pilot, DERIVED / "leak_checks" / args.leak
    t0 = time.perf_counter()
    res = yaml.safe_load((pilot / "results.yaml").read_text())
    manifest = yaml.safe_load((pilot / "manifest.yaml").read_text())
    leak_res = yaml.safe_load((leak / "results.yaml").read_text())
    on = yaml.safe_load((leak / "manifest.yaml").read_text())["sources"]["pilot"]["path"]
    if Path(on).name != args.pilot:
        raise SystemExit(f"{leak} is not on pilot {args.pilot}")
    closed = yaml.safe_load((CLOSED / "results.yaml").read_text())
    if "label lag 0" not in res["stand_ins"]:
        raise SystemExit("the pilot's label lag is not 0; lag pairs are not applied here")
    ep, blocks = perpendicular_error(res, manifest)
    ego = "ego/T4.1" in streams(res)
    store = roles(pilot, [n for n in res["information_retained"] if n != "N6"], args.subject)
    names = list(store)
    members = {r: m for r in RUNGS if (m := [n for n in names if n.split("-")[0] == r])}
    nb, conn = replay_plan(res, store, members)
    configured = yaml.safe_load((pilot / "run_card.yaml").read_text())["config"].get("replay_s")
    sums, curves, scales, check = instance_sums(pilot, res, store, ep, blocks, nb, conn, t0)

    full = {n: {k: stat(sums[n], np.arange(nb[n]), k) for k in ("deg", "nom")} for n in sums}
    med = {r: float(np.median([full[n]["deg"] for n in members[r]])) for r in members}
    n6 = (res["I_minus_I_ego"] or res["information_retained"])["N6"]["T4.1"]
    med_n5, n5_source = (med["N5"], None) if "N5" in med else n5_median(args.n5_from, ego)
    delta = se.sesoi({r: med[r] for r in members if r != "N5"}, med_n5, n6)
    d = delta["delta"]
    log(f"Delta {delta}")
    rel = reliability(sums, full, members, d, closed, conn, configured)
    handicap = {}
    for kind in LEVELS:
        handicap[kind] = {}
        for r in members:
            handicap[kind][r] = calibration(
                kind, members[r], pilot, res, curves, scales, full, ep, blocks, store, nb
            )
            log(f"handicap {kind} {r}: {handicap[kind][r]}")
    pilot_class = pilot_classes(sums, full, members, d, goal_verdicts(leak_res, store), conn)
    fc_in = {r: {"median": med[r], "null_sd": rel["per_rung"][r]["null_sd"],
                 "noise_sd": rel["per_rung"][r]["noise_sd_at_replay"]} for r in CONFIRMATORY}  # fmt: skip
    forecast = se.forecast(fc_in, d, n6, seed=SEED)
    for f in forecast.values():
        f["modal_class"] = max(f["classes"], key=f["classes"].get)

    k = max(len(v) for v in members.values())
    stand_ins = (
        STAND_INS if args.pilot == PILOT else [*STAND_INS[:-1], f"pilot {args.pilot} as the pilot results"]
    )
    status = SMOKE.replace("K = 2", f"K = {k}")
    if configured is not None:
        status += "; replay per rung (PI decision 5, not yet registered)"
    results = {
        "status": status,
        "statistic": STATISTIC[ego],
        "stand_ins": stand_ins,
        **({"roles": {r: s for r, s in store.items() if r != s}} if args.subject else {}),
        "recomputed_I_max_abs_difference": check,
        "instances": {n: full[n] for n in names},
        **({"replay": {"configured_s": configured, "blocks": {n: nb[n] for n in names},
                       "connectome_on_rung_blocks": {r: full[c] for r, c in conn.items() if "@" in c}}}
           if configured is not None else {}),
        "rung_medians_I_deg": med,
        **({"N5_median_I_deg": med_n5, "N5_median_source": n5_source} if n5_source else {}),
        "I_N6_deg": n6,
        "sesoi": delta,
        "reliability": rel,
        "target_variance": rl.target_variance(res["teacher"]["var_eperp_over_var_y_near"]),
        "handicap": {"levels": {k: list(v) for k, v in LEVELS.items()}, "curves_I_nom": curves,
                     "calibration": handicap},
        "pilot_class_descriptive": pilot_class,
        "forecast": {"inputs": fc_in, "K": 99, "prior_z": "uniform 0 to 3", "per_rung": forecast},
        "wall_s": time.perf_counter() - t0,
    }  # fmt: skip
    results = json.loads(json.dumps(results, default=float))  # numpy scalars to plain floats
    extra = {"subject": args.subject} if args.subject else {}
    if n5_source:
        extra["n5_from"] = args.n5_from
    log_run(save(results, pilot, leak, args.root, extra), args.figures, args.root)
    return 0


def save(results: dict, pilot: Path, leak: Path, root: Path, extra: dict) -> Path:
    """results.yaml and manifest.yaml (sources, config, git) under a hash of sources and config; extra
    (subject, n5_from, only when given) joins the config."""
    files = (pilot / "results.yaml", pilot / "manifest.yaml", CLOSED / "results.yaml", leak / "results.yaml")
    if "n5_from" in extra:
        files += (DERIVED / "openloop_pilot" / extra["n5_from"] / "results.yaml",)
    sources = {str(f.relative_to(DERIVED)): sha256_file(f) for f in files}
    config = {"levels": LEVELS, "n_boot": N_BOOT, "seed": SEED, "planned_s": PLANNED_S} | extra
    key = hashlib.sha256(json.dumps({"sources": sources, "config": config}, sort_keys=True).encode())
    out = root / "derived" / "D2_pilot_stats" / key.hexdigest()[:16]
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False), encoding="utf-8")
    sha, dirty = git_state()
    outputs = {"results.yaml": sha256_file(out / "results.yaml")}
    manifest = {"status": results["status"], "sources": sources, "config": config, "git_sha": sha,
                "git_dirty": dirty, "outputs": outputs}  # fmt: skip
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return out


def metric_name(key: str) -> str:
    """key in MLflow's metric-name set (ASCII letters, digits, _ . - / :), each other run as one _; the
    class wording stays as written in results.yaml."""
    return re.sub(r"[^A-Za-z0-9_.\-/:]+", "_", key)


def log_run(out: Path, folder: str, root: Path) -> None:
    """MLflow run (experiment D2-pilot) for a saved output directory: card, metrics, files and figures."""
    import mlflow

    from flybrain.provenance.run_card import default_tracking_uri, flat_metrics, log_run_card, plain_run_card
    from flybrain.viz.figures import log_figures, save_themed

    results = yaml.safe_load((out / "results.yaml").read_text())
    manifest = yaml.safe_load((out / "manifest.yaml").read_text())
    run = f"d2-pilot-stats-{out.name}"
    card = {"run_id": run, "paper": "A", "experiment": "E3", "out": str(out), "sources": manifest["sources"],
            "config": manifest["config"], "status": results["status"]}  # fmt: skip
    run_id = log_run_card(plain_run_card(card, engine="analysis", task="D2"), experiment_name=EXPERIMENT)
    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    metrics: dict[str, float] = {}
    for k in ("sesoi", "reliability", "target_variance", "pilot_class_descriptive", "forecast"):
        flat_metrics(k, results[k], metrics)
    for k, v in metrics.items():
        client.log_metric(run_id, metric_name(k), v)
    client.set_tag(run_id, "smoke", "true")
    for f in ("results.yaml", "manifest.yaml"):
        client.log_artifact(run_id, str(out / f))
    figs = {"handicap_curves": fig_curves, "split_half": fig_halves, "forecast": fig_forecast}
    for name, builder in figs.items():
        paths = save_themed(builder, results, experiment=folder, run=run, name=name, root=root / "figures")
        log_figures(paths, run_id, client=client)
    print(yaml.safe_dump({k: results[k] for k in ("sesoi", "rung_medians_I_deg", "target_variance",
                                                   "pilot_class_descriptive")}, sort_keys=False))  # fmt: skip
    print(f"wrote {out}, MLflow run {run_id}")


def fig_curves(res: dict, *, theme: str = "light"):
    """I_nom against handicap level per pilot instance, one panel per handicap, rung medians dashed."""
    from flybrain.viz.figures import new_figure, ref_line
    from flybrain.viz.style import MARKERS, palette, theme_context

    p, h = palette(theme), res["handicap"]
    with theme_context(theme):
        fig = new_figure(theme, 12.0, 4.4)
        for j, (kind, label) in enumerate((("gaussian", "Gaussian noise (feature SDs)"),
                                           ("subsample", "DN share dropped"))):  # fmt: skip
            ax = fig.add_subplot(1, 2, j + 1)
            for i, (n, c) in enumerate(h["curves_I_nom"].items()):
                r = RUNGS.index(n.split("-")[0])
                ax.plot(h["levels"][kind], c[kind], color=p.series[r], marker=MARKERS[i % 2], lw=1.5, label=n)
            if kind == "gaussian":
                ax.set_xscale("symlog", linthresh=0.25)
            ax.set_xlabel(label, color=p.muted)
            ax.set_ylabel(f"I_nom = {stat_label(res)}, nominal (R²)", color=p.muted)
            if j == 0:
                ax.legend(frameon=False, labelcolor=p.ink, fontsize=7)
                ref_line(ax, 0.0, p, "no information", "y")
        fig.suptitle(f"Handicap curves on the pilot instances: {res['status']}", color=p.ink, fontsize=9)
    return fig


def stat_label(res: dict) -> str:
    """The statistic's short name for figure labels."""
    return "I − I_ego" if res["statistic"] == STATISTIC[True] else "I (uncorrected)"


def fig_halves(res: dict, *, theme: str = "light"):
    """Paired connectome-minus-instance I_deg on half A against half B, per rung."""
    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import MARKERS, palette, theme_context

    p, rel = palette(theme), res["reliability"]["per_rung"]
    with theme_context(theme):
        fig = new_figure(theme, 6.0, 5.0)
        ax = fig.add_subplot(1, 1, 1)
        vals = [v for r in rel for v in rel[r]["paired_half_a"] + rel[r]["paired_half_b"]]
        lim = max(abs(v) for v in vals) * 1.15
        ax.plot([-lim, lim], [-lim, lim], color=p.muted, lw=0.8)
        for i, r in enumerate(rel):
            ax.plot(rel[r]["paired_half_a"], rel[r]["paired_half_b"], ls="none", marker=MARKERS[i],
                    color=p.series[i], label=f"{r}: noise SD {rel[r]['noise_sd']:.4f}")  # fmt: skip
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("connectome − instance, I_deg, even blocks", color=p.muted)
        ax.set_ylabel("odd blocks", color=p.muted)
        ax.legend(frameon=False, labelcolor=p.ink, fontsize=7)
        smoke = res["status"].replace("; K = ", ";\nK = ")
        head = f"Split-half paired differences; I_deg = {stat_label(res)}; Δ = {res['sesoi']['delta']:.3f}"
        ax.set_title(f"{head}\n{smoke}", color=p.ink, fontsize=7)
    return fig


def fig_forecast(res: dict, *, theme: str = "light"):
    """Forecast class probabilities per confirmatory rung, stacked."""
    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import palette, theme_context

    p, f = palette(theme), res["forecast"]["per_rung"]
    with theme_context(theme):
        fig = new_figure(theme, 9.0, 3.2)
        ax = fig.add_subplot(1, 1, 1)
        for i, r in enumerate(CONFIRMATORY):
            left = 0.0
            for k, c in enumerate(se.CLASSES):
                v = f[r]["classes"][c]
                ax.barh(i, v, left=left, color=p.series[k], label=c if i == 0 else None)
                left += v
        ax.set_yticks(range(len(CONFIRMATORY)), [f"{r} (P(dI_N6 ≤ Δ) {f[r]['p_dI_N6_le_delta']:.2f})"
                                                  for r in CONFIRMATORY])  # fmt: skip
        ax.set_xlim(0, 1)
        ax.set_xlabel("forecast probability, z ~ U(0, 3), K = 99", color=p.muted)
        ax.legend(frameon=False, labelcolor=p.ink, fontsize=7, ncol=3, loc="upper center",
                  bbox_to_anchor=(0.5, -0.3))  # fmt: skip
        head = f"Outcome forecast per rung; I_deg = {stat_label(res)}; Δ = {res['sesoi']['delta']:.3f}"
        ax.set_title(f"{head}\n{res['status']}", color=p.ink, fontsize=8)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    sys.exit(main())
