"""Why the closed-loop drops from nominal have their sign: a descriptive read of one scoring, a smoke.

    uv run --frozen --extra frontend python -I scripts/analyse_closed_loop_drops.py \\
        data/derived/closed_loop_scores/8a93eeb4136554b2

Reads a scores directory of scripts/score_closed_loop.py (episodes.csv and its manifest) and the
streams.npz of every episode it names, read-only, each checked against the hash the scores manifest holds.
Per arm and room it pairs nominal with every H1 condition and splits the pSPL change exactly into a
progress term and a path term (the mean of the two orders of changing one at a time). From the streams it
adds the omega command's variance (saturated controller output), the steps with |omega| at or above half
the cap, the readout's and u_goal's omega variance, the control steps with a steer module moving more than
0.53 rad (the largest motion without a wrap under the old rule, wp3-pose-check-bound.md; wraps and the new
rule's edge half-turns both count), and the module steer wraps (a reading jump over 2 pi). Progress, path,
pSPL, the omega measures and the readout share are also cut at CUT_S (10 s, before the first wrap of the
old steer rule at 11.6 s); path, progress and large omega steps are also taken after the scorer's goal
time (within 0.5 m of the route's end). Pairs without a contact are split by whether either episode wraps.
Rooms are described from the episode manifests (layout, people, clutter) and the scores (contact, minimum
clearance, route). Nothing is a gate decision; the scorer is not changed; no criterion is applied. The
output hash covers the scores files and the four analysis parameters; the manifest's git SHA and dirty
flag carry the script's version (the board's provenance ruling).

Outputs: data/derived/closed_loop_drops/<hash>/ (episodes.csv, pairs.csv, arms.csv, rooms.csv,
results.yaml, manifest.yaml with the input hashes), figures data/figures/E3_closedloop/drops-<hash>/;
--root (default data/) moves the outputs and figures, the inputs are always read from data/derived.
An existing output or figure directory for the key is refused before any stream is read or anything is
written (exit 2); only the four scores files are hashed first, for the key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from flybrain.connectome.sources import sha256_file
from flybrain.metrics import navigation as nav
from flybrain.provenance.run_card import REPO_ROOT, git_state
from flybrain.readout.hmc import KAPPA_C, V_CAP

SMOKE = "smoke, not a result or a gate decision; stand-ins for the PI's open decisions"
DERIVED = REPO_ROOT / "data" / "derived"
CUT_S = 10.0  # before the old steer rule's first wrap (11.6 s)
OMEGA_LARGE = 0.5 * V_CAP / KAPPA_C  # rad/s, half the saturation cap
MODULE_LARGE_RAD = 0.53  # largest module motion per control step without a wrap
WRAP_RAD = 2 * math.pi  # a wrap jumps 4 pi less the step's motion (8.9 to 12.5 rad)
STREAM_KEYS = ("t", "odom_pose", "route", "progress", "steer", "cmd_sat", "u_goal", "readout")
STEERING = (
    "omega_var",
    "omega_var_cut",
    "omega_mean_abs",
    "omega_large_steps",
    "omega_large_cut",
    "readout_omega_var",
    "goal_omega_var",
    "readout_share_omega",
    "share_omega_cut",
)  # [nominal, H1]
MEASURES = (
    "path_m",
    "progress_m",
    "pspl",
    "path_cut",
    "progress_cut",
    "pspl_cut",
    *STEERING,
    "module_large_steps",
    "steer_wraps",
    "path_after_goal",
    "progress_after_goal",
    "omega_large_after_goal",
    "collisions",
)
PARAMS = {  # hashed into the output key and recorded with it
    "cut_s": CUT_S,
    "omega_large_rad_s": OMEGA_LARGE,
    "module_large_rad": MODULE_LARGE_RAD,
    "wrap_rad": WRAP_RAD,
}
OUTPUTS = ("episodes.csv", "pairs.csv", "arms.csv", "rooms.csv", "results.yaml")


def stream_measures(z: dict, cut_s: float = CUT_S) -> dict:
    """Per-episode measures from the streams (STREAM_KEYS), whole and up to (not including) cut_s."""
    t, xy, route = z["t"], z["odom_pose"][:, :2], z["route"]
    n = max(1, int(np.searchsorted(t, cut_s)))
    om, route_m = z["cmd_sat"][:, 1], nav.path_length(route)
    jump = np.abs(np.diff(z["steer"], axis=0))
    wraps = np.argwhere(jump > WRAP_RAD)
    progress_cut, path_cut = float(z["progress"][n - 1]), nav.path_length(xy[:n])
    goal_t = nav.goal_time(t, xy, z["progress"], route)  # the scorer's goal region; None if never
    g = len(t) if goal_t is None else int(np.searchsorted(t, goal_t))  # after-goal slices empty if never
    return {
        "path_cut": path_cut,
        "progress_cut": progress_cut,
        "pspl_cut": nav.pspl(progress_cut, route_m, path_cut),
        "omega_var": float(om.var()),
        "omega_var_cut": float(om[:n].var()),
        "omega_mean_abs": float(np.abs(om).mean()),
        "omega_large_steps": int(np.count_nonzero(np.abs(om) >= OMEGA_LARGE)),
        "omega_large_cut": int(np.count_nonzero(np.abs(om[:n]) >= OMEGA_LARGE)),
        "readout_omega_var": float(z["readout"][:, 1].var()),
        "goal_omega_var": float(z["u_goal"][:, 1].var()),
        "share_omega_cut": float(nav.readout_share(z["u_goal"][:n], z["readout"][:n])[1]),
        "module_large_steps": int(np.count_nonzero(jump.max(1) > MODULE_LARGE_RAD)),
        "steer_wraps": len(wraps),
        "first_wrap_t": float(t[wraps[0, 0] + 1]) if len(wraps) else float("nan"),
        "path_after_goal": nav.path_length(xy[g:]),
        "progress_after_goal": float(z["progress"][-1] - z["progress"][min(g, len(t) - 1)]),
        "omega_large_after_goal": int(np.count_nonzero(np.abs(om[g:]) >= OMEGA_LARGE)),
    }


def read_episodes(scores: Path) -> tuple[pd.DataFrame, dict, list[str]]:
    """(scores' episodes.csv joined with the stream measures and room descriptors, the scores manifest,
    hash mismatches). Every streams.npz is hashed against the scores manifest."""
    manifest = yaml.safe_load((scores / "manifest.yaml").read_text())
    known = manifest["sources"]["streams_sha256"]
    ep = pd.read_csv(scores / "episodes.csv")
    rows, bad = [], []
    for run in manifest["sources"]["runs"]:
        for d in sorted(p.parent for p in (DERIVED / run).glob("*/manifest.yaml")):
            key = f"{d.parent.name}/{d.name}"
            if key not in known:
                continue
            if sha256_file(d / "streams.npz") != known[key]:
                bad.append(f"{key}: streams.npz differs from the scores manifest")
            m = yaml.safe_load((d / "manifest.yaml").read_text())
            v = m["environment"]["variant"]
            with np.load(d / "streams.npz") as f:
                z = {k: f[k] for k in STREAM_KEYS}
            rows.append(
                {
                    "run": d.parent.name,
                    "room": m["room"],
                    "arm": m["arm"],
                    "condition": m["condition"],
                    "layout": v["layout"],
                    "people": len(v.get("people") or []),
                    "clutter": len(v.get("clutter") or []),
                    **stream_measures(z),
                }
            )
    if len(rows) != len(ep):
        bad.append(f"{len(rows)} episodes found against {len(ep)} in episodes.csv")
    return ep.merge(pd.DataFrame(rows), on=["run", "room", "arm", "condition"], how="inner"), manifest, bad


def group_of(arm: str) -> str:
    """connectome, goal, or the rung of an instance arm (``N1-8b236d`` -> N1)."""
    return arm if arm in ("connectome", "goal") else arm.split("-")[0]


def decompose(prog_n, path_n, prog_h, path_h, route) -> tuple[float, float]:
    """(progress term, path term) of pSPL(H1) - pSPL(nominal): each the mean of its change in both orders;
    they sum to the change exactly, the clipping of pSPL included."""
    f = nav.pspl
    prog = 0.5 * (
        f(prog_h, route, path_n)
        - f(prog_n, route, path_n)
        + f(prog_h, route, path_h)
        - f(prog_n, route, path_h)
    )
    path = 0.5 * (
        f(prog_n, route, path_h)
        - f(prog_n, route, path_n)
        + f(prog_h, route, path_h)
        - f(prog_h, route, path_n)
    )
    return prog, path


def pairs(ep: pd.DataFrame) -> pd.DataFrame:
    """One row per arm, room and H1 condition: nominal and H1 measures, their differences (H1 - nominal)
    and the pSPL split, whole episode and cut."""
    nom = ep[ep.condition == "nominal"].set_index(["arm", "room"])
    rows = []
    for r in ep[ep.condition != "nominal"].itertuples():
        if (r.arm, r.room) not in nom.index:
            continue
        n = nom.loc[(r.arm, r.room)]
        row = {"arm": r.arm, "group": group_of(r.arm), "room": r.room, "condition": r.condition}
        for c in MEASURES:
            row[f"{c}_nominal"], row[f"{c}_h1"] = n[c], getattr(r, c)
            row[f"d_{c}"] = getattr(r, c) - n[c]
        row["progress_term"], row["path_term"] = decompose(
            n.progress_m, n.path_m, r.progress_m, r.path_m, r.route_m
        )
        row["progress_term_cut"], row["path_term_cut"] = decompose(
            n.progress_cut, n.path_cut, r.progress_cut, r.path_cut, r.route_m
        )
        rows.append(row)
    return pd.DataFrame(rows)


def arms_table(pr: pd.DataFrame) -> pd.DataFrame:
    """Per arm and H1 condition: means over rooms; drop = nominal - H1 (the scorer's sign)."""
    num = pr.select_dtypes("number").columns
    t = pr.groupby(["arm", "group", "condition"])[list(num)].mean().reset_index()
    t["drop"], t["drop_cut"] = -t["d_pspl"], -t["d_pspl_cut"]
    return t


def rooms_table(ep: pd.DataFrame, pr: pd.DataFrame) -> pd.DataFrame:
    """Per room and H1 condition: its descriptors (layout, people, clutter, route, contacts, clearances,
    wraps) and the mean over arms of each difference and term."""
    nom = ep[ep.condition == "nominal"]
    desc = nom.groupby("room").agg(
        layout=("layout", "first"),
        people=("people", "first"),
        clutter=("clutter", "first"),
        route_m=("route_m", "first"),
        clearance_static_min_m=("clearance_static_min_m", "median"),
        clearance_people_min_m=("clearance_people_min_m", "median"),
    )
    allc = ep.groupby("room").agg(
        contact_share=("collisions", lambda c: float(np.mean(c > 0))),
        people_contact_share=("clearance_people_min_m", lambda c: float(np.mean(c <= 0))),
        failure_t_median=("failure_t", "median"),
        duration_s_median=("duration_s", "median"),
        wraps_per_episode=("steer_wraps", "mean"),
    )
    d = [c for c in pr.columns if c.startswith("d_") or c.endswith("_term") or c.endswith("_term_cut")]
    eff = pr.groupby(["room", "condition"])[d].mean().reset_index()
    eff["arms_h1_higher"] = (
        pr.groupby(["room", "condition"]).d_pspl.apply(lambda x: int((x > 0).sum())).values
    )
    t = eff.merge(desc.join(allc).reset_index(), on="room")
    t["layout_kind"] = t.layout.str.split("-").str[0]
    t["h1_lower"] = t.d_pspl < 0
    return t


def _r(x, k: int = 4):
    return round(float(x), k)


def strata(p: pd.DataFrame, *, wraps: bool) -> dict:
    """Pairs without a contact in either episode, with (wraps) or without any steer wrap in either."""
    clean = (p.collisions_nominal == 0) & (p.collisions_h1 == 0)
    any_wrap = (p.steer_wraps_nominal > 0) | (p.steer_wraps_h1 > 0)
    x = p[clean & (any_wrap if wraps else ~any_wrap)]
    return {
        "pairs": len(x),
        "h1_higher": int((x.d_pspl > 0).sum()),
        "h1_lower": int((x.d_pspl < 0).sum()),
        "mean_d_pspl": _r(x.d_pspl.mean()) if len(x) else None,
        "mean_d_path_m": _r(x.d_path_m.mean(), 3) if len(x) else None,
        "mean_d_progress_m": _r(x.d_progress_m.mean(), 3) if len(x) else None,
    }


def answers(ep: pd.DataFrame, pr: pd.DataFrame, arms: pd.DataFrame, rooms: pd.DataFrame) -> dict:
    """The five questions, per H1 condition, as numbers."""
    out = {}
    for cond in sorted(pr.condition.unique()):
        p, a, rm = pr[pr.condition == cond], arms[arms.condition == cond], rooms[rooms.condition == cond]
        lower, higher = rm[rm.h1_lower], rm[~rm.h1_lower]
        q1 = {
            "pairs": len(p),
            "h1_higher_pairs": int((p.d_pspl > 0).sum()),
            "h1_lower_pairs": int((p.d_pspl < 0).sum()),
            "mean_d_pspl": _r(p.d_pspl.mean()),
            "mean_progress_term": _r(p.progress_term.mean()),
            "mean_path_term": _r(p.path_term.mean()),
            "pairs_path_term_larger": int((p.path_term.abs() > p.progress_term.abs()).sum()),
            "by_group": {
                g: {
                    "d_path_m": _r(x.d_path_m.mean(), 3),
                    "d_progress_m": _r(x.d_progress_m.mean(), 3),
                    "progress_term": _r(x.progress_term.mean()),
                    "path_term": _r(x.path_term.mean()),
                }
                for g, x in p.groupby("group")
            },
            "by_room": {
                r.room.split("-")[-1]: {
                    "d_pspl": _r(r.d_pspl),
                    "d_path_m": _r(r.d_path_m, 3),
                    "d_progress_m": _r(r.d_progress_m, 3),
                    "progress_term": _r(r.progress_term),
                    "path_term": _r(r.path_term),
                    "arms_h1_higher": int(r.arms_h1_higher),
                }
                for r in rm.itertuples()
            },
        }

        def describe(x: pd.DataFrame) -> dict:
            return {
                "rooms": [r.split("-")[-1] for r in x.room],
                "layouts": x.layout_kind.value_counts().to_dict(),
                "with_people_contact": int((x.people_contact_share > 0).sum()),
                "people_mean": _r(x.people.mean(), 2),
                "clutter_mean": _r(x.clutter.mean(), 2),
                "route_m_mean": _r(x.route_m.mean(), 2),
                "clearance_static_min_m_median": _r(x.clearance_static_min_m.median(), 3),
                "clearance_people_min_m_median": _r(x.clearance_people_min_m.median(), 3),
                "wraps_per_episode_mean": _r(x.wraps_per_episode.mean(), 2),
                "d_path_m_mean": _r(x.d_path_m.mean(), 3),
                "d_progress_m_mean": _r(x.d_progress_m.mean(), 3),
            }

        q2 = {"h1_lower": describe(lower), "h1_higher": describe(higher)}
        q3, groups = {}, ep.arm.map(group_of)
        for g, x in p.groupby("group"):
            en = ep[(groups == g) & (ep.condition == "nominal")]
            eh = ep[(groups == g) & (ep.condition == cond)]
            q3[g] = {c: [_r(x[f"{c}_nominal"].mean()), _r(x[f"{c}_h1"].mean())] for c in STEERING}
            q3[g] |= {
                f"pairs_{c}_falls": int((x[f"d_{c}"] < 0).sum()) for c in ("omega_var", "omega_var_cut")
            }
            q3[g] |= {
                c: [_r(en[c].mean(), 2), _r(eh[c].mean(), 2)] for c in ("module_large_steps", "steer_wraps")
            }
            first = pd.concat([en, eh]).first_wrap_t.dropna()
            q3[g] |= {
                "pairs": len(x),
                "episodes_with_wrap": [int((en.steer_wraps > 0).sum()), int((eh.steer_wraps > 0).sum())],
                "first_wrap_t_min": _r(first.min(), 2) if len(first) else None,
            }
        q4 = {
            "cut_s": CUT_S,
            "arms_drop_negative": int((a["drop"] < 0).sum()),
            "arms_drop_cut_negative": int((a.drop_cut < 0).sum()),
            "arms": len(a),
            "h1_higher_pairs_cut": int((p.d_pspl_cut > 0).sum()),
            "h1_lower_pairs_cut": int((p.d_pspl_cut < 0).sum()),
            "mean_d_path_cut_m": _r(p.d_path_cut.mean(), 3),
            "mean_d_progress_cut_m": _r(p.d_progress_cut.mean(), 3),
            "mean_progress_term_cut": _r(p.progress_term_cut.mean()),
            "mean_path_term_cut": _r(p.path_term_cut.mean()),
            "by_arm": {r.arm: {"drop": _r(r.drop), "drop_cut": _r(r.drop_cut)} for r in a.itertuples()},
            "mean_d_path_after_cut_m": _r((p.d_path_m - p.d_path_cut).mean(), 3),
            "mean_d_progress_after_cut_m": _r((p.d_progress_m - p.d_progress_cut).mean(), 3),
            "mean_d_path_after_goal_m": _r(p.d_path_after_goal.mean(), 3),
            "mean_d_progress_after_goal_m": _r(p.d_progress_after_goal.mean(), 3),
            "path_after_goal_m": [
                _r(p.path_after_goal_nominal.mean(), 3),
                _r(p.path_after_goal_h1.mean(), 3),
            ],
            "omega_large_after_goal": [
                _r(p.omega_large_after_goal_nominal.mean(), 1),
                _r(p.omega_large_after_goal_h1.mean(), 1),
            ],
            "no_wrap_no_contact": strata(p, wraps=False),
            "wrap_no_contact": strata(p, wraps=True),
        }
        cols = (
            "drop",
            "drop_cut",
            "d_path_m",
            "d_progress_m",
            "progress_term",
            "path_term",
            "d_omega_var",
            "d_omega_var_cut",
            "d_omega_large_steps",
            "d_readout_share_omega",
            "d_steer_wraps",
        )
        q5 = {}
        for c in cols:
            v = {"connectome": _r(a[a.group == "connectome"][c].mean(), 5)}  # the scorer requires it
            for g in sorted(set(a.group) - {"connectome", "goal"}):
                x = a[a.group == g][c]
                v[f"{g}_median"] = _r(x.median(), 5)
                v[f"{g}_range"] = [_r(x.min(), 5), _r(x.max(), 5)]
            q5[c] = v
        out[cond] = {
            "q1_terms": q1,
            "q2_rooms": q2,
            "q3_steering": q3,
            "q4_cut_and_wraps": q4,
            "q5_connectome": q5,
        }
    return out


def figure(pr: pd.DataFrame, arms: pd.DataFrame, rooms: pd.DataFrame, *, scores: str, theme: str):
    """Per room: the pSPL change split into its progress and path terms (mean over arms; H1-lower rooms
    starred). Per arm: the drop over the whole episode and up to the cut; the omega variance change."""
    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import MARKERS, palette, theme_context

    p = palette(theme)
    cond = sorted(pr.condition.unique())[0]
    rm, a = rooms[rooms.condition == cond], arms[arms.condition == cond]
    a = a.sort_values("arm", key=lambda s: s.map(lambda x: (x != "connectome", x)))
    names = [r.split("-")[-1] + ("*" if low else "") for r, low in zip(rm.room, rm.h1_lower, strict=True)]
    x = np.arange(len(rm))
    with theme_context(theme):
        fig = new_figure(theme, 15.0, 4.6)
        ax = fig.add_subplot(1, 3, 1)
        ax.bar(x - 0.2, rm.progress_term, 0.38, color=p.series[0], label="progress term")
        ax.bar(x + 0.2, rm.path_term, 0.38, color=p.series[1], label="path term")
        ax.plot(
            x, rm.d_pspl, ls="none", marker="D", ms=4, color=p.ink, label=f"pSPL change ({cond} - nominal)"
        )
        ax.axhline(0.0, color=p.ink_secondary, lw=0.8)
        ax.set_xticks(x, names, rotation=90, fontsize=7)
        ax.set_ylabel("pSPL change, mean over arms")
        ax.set_title(f"Per room (* {cond} lower)", color=p.ink, fontsize=9)
        ax.legend(frameon=False, labelcolor=p.ink, fontsize=7)
        xa = np.arange(len(a))
        for j, (col, col_cut, title, ylab) in enumerate(
            (
                ("drop", "drop_cut", "Drop from nominal per arm", "drop (nominal - H1 pSPL)"),
                (
                    "d_omega_var",
                    "d_omega_var_cut",
                    "Omega command variance change per arm",
                    "variance change (rad/s)^2, mean over rooms",
                ),
            )
        ):
            ax = fig.add_subplot(1, 3, j + 2)
            for k, (c, lab) in enumerate(((col, "whole episode"), (col_cut, f"t < {CUT_S:g} s"))):
                ax.plot(xa, a[c], ls="none", marker=MARKERS[k], ms=6, color=p.series[k], label=lab)
            ax.axhline(0.0, color=p.ink_secondary, lw=0.8)
            ax.set_xticks(xa, list(a.arm), rotation=90, fontsize=7)
            ax.set_ylabel(ylab)
            ax.set_title(title, color=p.ink, fontsize=9)
            ax.legend(frameon=False, labelcolor=p.ink, fontsize=7)
        fig.suptitle(
            f"Closed-loop drops, {cond} against nominal (scores {scores}): {SMOKE}", color=p.ink, fontsize=10
        )
    return fig


def output_key(scores: Path) -> tuple[str, dict]:
    """(output key, sources): the key hashes the scores files and PARAMS."""
    files = {
        f: sha256_file(scores / f) for f in ("episodes.csv", "criterion.csv", "results.yaml", "manifest.yaml")
    }
    sources = {"scores": scores.name, "scores_files_sha256": files}
    key = hashlib.sha256(json.dumps({**sources, **PARAMS}, sort_keys=True).encode()).hexdigest()[:16]
    return key, sources


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scores", type=Path, help="a closed_loop_scores/<hash> directory")
    ap.add_argument("--root", type=Path, default=REPO_ROOT / "data", help="derived/ and figures/ go under it")
    args = ap.parse_args(argv)
    scores = args.scores.resolve()
    key, sources = output_key(scores)
    out = args.root / "derived" / "closed_loop_drops" / key
    figs = args.root / "figures" / "E3_closedloop" / f"drops-{key}"
    for d in (out, figs):
        if d.exists():  # same inputs, same key: never write over an earlier output (as run_d1_gates.py)
            print(f"refusing to write: {d} exists; nothing written", file=sys.stderr)
            return 2
    ep, smf, bad = read_episodes(scores)
    for b in bad:
        print("MISMATCH", b)
    pr = pairs(ep)
    arms, rooms = arms_table(pr), rooms_table(ep, pr)
    res = {
        "status": SMOKE,
        "scores": scores.name,
        "parameters": PARAMS,
        "answers": answers(ep, pr, arms, rooms),
    }
    out.mkdir(parents=True)
    for name, t in (("episodes.csv", ep), ("pairs.csv", pr), ("arms.csv", arms), ("rooms.csv", rooms)):
        t.to_csv(out / name, index=False)
    (out / "results.yaml").write_text(yaml.safe_dump(res, sort_keys=False), encoding="utf-8")
    sha, dirty = git_state()
    manifest = {
        "status": SMOKE,
        "sources": {
            **sources,
            "runs": smf["sources"]["runs"],
            "streams_checked": len(ep),
            "streams_sha256": "as in the scores manifest",
        },
        "parameters": PARAMS,
        "git_sha": sha,
        "git_dirty": dirty,
        "mismatches": bad,
        "outputs": {f: sha256_file(out / f) for f in OUTPUTS},
    }
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")

    from flybrain.viz.figures import save_themed

    paths = save_themed(
        figure,
        pr,
        arms,
        rooms,
        experiment="E3_closedloop",
        run=f"drops-{key}",
        name="drops",
        root=args.root / "figures",
        scores=scores.name,
    )
    print(yaml.safe_dump(res["answers"], sort_keys=False))
    print(f"wrote {out} and {len(paths)} figure files")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
