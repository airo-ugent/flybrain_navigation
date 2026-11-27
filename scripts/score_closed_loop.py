"""Score recorded closed-loop episodes and apply the closed-loop criterion: a smoke, not a result.

    uv run --frozen --extra frontend python -I scripts/score_closed_loop.py \\
        data/derived/closed_loop_batch/20261010T134325Z data/derived/closed_loop_batch/20261010T135741Z

Every episode directory (<run>/<room>-<arm>-<condition>/, sim/tasks/closed_loop_batch.py; the
one-environment runs of sim/tasks/closed_loop.py score the same way) is scored with
flybrain/metrics/navigation.py. The criterion (analysis/directional.py, docs/04 E3): an instance's statistic
is its mean pSPL over the H1 conditions, episodes pooled over rooms; the connectome against the 80th
percentile of each rung, descriptive below K = 49; each arm's drop from nominal beside it; the closed-loop
floor against the goal controller alone; the reliability rule's episode count with the rooms split into
two disjoint halves (alternate rooms; an even count is required) and an illustrative Delta (the pilot fixes
Delta). Arms and conditions come from the episode manifests, in three classes (``arm_class``): the
connectome (required); reference arms, named up to the first "-" in REFERENCE: "goal" (u_goal alone, the
goal-controller-only arm, PI decision 6, also the floor), "N6" (no core), "il_gru", "nav2" or its declared
stand-in "nav2_standin" (PI decisions 24 and 43), "teacher" (the privileged teacher's own driving, PI
decision 43 option C: a T1 twin batch's teacher-driven episodes, read by ``load``; "teacher-dart" those
it drove with DART noise), reported beside the rungs and never pooled into one; every other arm is one
rung's instance (N5, N1, N3c, ...). Every condition but "nominal" is an H1 condition. Every arm's
success rate, mean pSPL and contacts per episode per condition (decision 24's three numbers) go to
outcomes.csv and results.yaml ``outcomes``, whether or not the criterion applies.
Rooms are not exchangeable episodes, so the noise SD is a smoke figure. No nominal adjustment (it needs a
rung). Runs that cannot carry the criterion (no connectome, no rung arm, no H1 condition, an odd room
count) are scored per episode only; results.yaml says why.

The end rule (``--end-rule``; the flag decides, not the manifests). ``stored`` (default): episodes end where
their streams end, scored as stored (l the route's length, pi the carrot's progress) and checked against
their manifests' progress and path; older runs (whole episodes, the decision-6 smoke cut at the carrot's
0.3 m, the decision-18 runs with progress snapped) score under their own rule, byte-identically. The
manifest's ``ended_by`` and ``end_step`` are copied into episodes.csv when the manifests carry them.
``goal``: PI decisions 18 and 21 applied to stored streams. The goal is the room's, stored with the
streams (``goal``, the runner since the planner route); streams without one (the scripted-drive runs) take
the route's end, past half the route. The end (decision 18's, sim/tasks/closed_loop_batch.cut, the runner's
own rule): the first contact or the first step within navigation.GOAL_M = 0.5 m of the goal, that step
included, the route left whole, no snap; ``ended_by`` and ``end_step`` from the cut. The reference and
progress (decision 21, flybrain/metrics/free_space.py): l is the shortest free-space path on the episode's
stored floor plan (walls, partitions and fixed furniture, inflated by the bumper outline's circumscribed
radius; the planner's search, so on planner routes l is the route's length to the region edge) from the
start pose to the 0.5 m region's edge (the straight line where the streams carry no floor plan, named in
``reference_kind``), progress the share of it closed at each step; episodes.csv gains ``reference_m`` and
``reference_kind``. The goal region lies on the stored path before any 0.3 m cut, so no rerun is needed;
the manifests' progress and path (old rule) are not compared. The rule joins the output key and
results.yaml, so a rescore never lands in the stored rule's directory (the decision-18 keys
2eefe33a5bbafaeb and f8f85ab80892ca99 hashed an older END_RULE_NOTE and stay as they are). Runs from the
runner since decision 21 score under ``goal``.

Outputs: <root>/derived/closed_loop_scores/<hash>/ (episodes.csv, criterion.csv, results.yaml, manifest.yaml
with source hashes), figures <root>/figures/E3_closedloop/scores-<hash>/; root data/ by default, where the
run is also logged to MLflow (experiment E3-closedloop); ``--root`` elsewhere (a scratch rescore) logs
nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from analysis import directional as dr
from flybrain.connectome.sources import sha256_file
from flybrain.metrics import free_space as fs
from flybrain.metrics import navigation as nav
from flybrain.provenance.run_card import REPO_ROOT, git_state
from sim.tasks import closed_loop_batch as clb

EXPERIMENT = "E3-closedloop"
SMOKE = "smoke, not a result; stand-ins for the PI's open decisions"
FIG_NOTE = "every number a smoke until the registration note is filed"  # figure titles
NOT_RUN = ("type-level (N3c stand-in)",)  # rungs with no recorded arm
OUTPUTS = ("episodes.csv", "outcomes.csv", "criterion.csv", "results.yaml")
CLASSES = ("connectome", "rung", "reference")  # arm classes, in table and figure order
REFERENCE = ("goal", "N6", "il_gru", "nav2", "nav2_standin", "teacher")  # reference arms (to the first "-")
END_RULES = ("stored", "goal")  # see the module docstring
END_RULE_NOTE = (f"goal: PI decisions 18 and 21 on the stored streams (the first contact or goal-region "
                 f"arrival, within {nav.GOAL_M} m, docs/04 1.8; no snap)")  # fmt: skip
REFERENCE_NOTE = f"shortest free-space path to the {nav.GOAL_M} m region edge (decision 21)"
DELTA = 0.05  # illustrative only: Delta is fixed by the D2 pilot
PANELS = (("pspl", "pSPL"), ("protective_per_km", "protective-field events per km"),
          ("clearance_people_min_m", "min people clearance (m)"),
          ("readout_share_omega", "readout share of omega"))  # fmt: skip


def load(ep: Path) -> tuple[dict, dict]:
    """(manifest, streams) of an episode: navigation.load's, or for a teacher-driven T1 twin episode
    (sim/tasks/t1_batch.py; its manifest names its teacher) the arm "teacher" (PI decision 43, option C;
    "teacher-dart" where the teacher drove with DART noise, the odd environment ids) on room <batch>-e<ii>
    (the episode's name, as the runner names its rooms) under the room's render condition, ended_by and
    end_step from the teacher's record, no metrics (nothing to check against); u_goal zero and readout the
    label y, the chain's own command, as the stand-in's (no shared u_goal is in the teacher's command;
    y_free is not recorded)."""
    m = yaml.safe_load((ep / "manifest.yaml").read_text())
    if "teacher" not in m:
        return nav.load(ep)
    with np.load(ep / "streams.npz") as f:
        z = {k: f[k] for k in nav.STREAMS if k not in ("u_goal", "readout")} | {"goal": f["goal"]}
        z |= {"u_goal": np.zeros_like(f["y"]), "readout": f["y"]}
    arm = "teacher-dart" if m["teacher"]["noise"] else "teacher"
    m |= {"room": m["run"], "arm": arm, "condition": m["environment"]["condition"],
          "ended_by": m["teacher"]["ended_by"], "end_step": len(z["t"]) - 1}  # fmt: skip
    return m, z


def score_runs(runs: list[Path], end_rule: str = "stored") -> tuple[pd.DataFrame, dict, list[str]]:
    """(one row per episode, streams.npz hashes, mismatches against the episode manifests) under the end
    rule (END_RULES)."""
    rows, hashes, bad = [], {}, []
    for run in runs:
        for ep in sorted(p.parent for p in run.glob("*/manifest.yaml")):
            m, z = load(ep)
            h = sha256_file(ep / "streams.npz")
            if h != m["files"]["streams.npz"]:
                bad.append(f"{ep}: streams.npz hash differs from its manifest")
            hashes[f"{run.name}/{ep.name}"] = h
            if end_rule == "goal":  # PI decisions 18 and 21 on the stored streams; the manifest: the old rule
                z = clb.cut(z)
                end = {k: v for k, v in clb.ending(z).items() if k in ("ended_by", "end_step")}
                plan = fs.load_plan(ep / "streams.npz")
                ref, prog, kind = fs.progress(plan, z["odom_pose"], z.get("goal", z["route"][-1]))
                s = nav.score(z, (ref, prog)) | {"reference_kind": kind}
            else:
                end = {k: m[k] for k in ("ended_by", "end_step") if k in m}  # batch runs since PI decision 6
                s = nav.score(z)
                for k, mk in (("progress_m", "route_progress_m"), ("path_m", "path_length_m")):
                    if "metrics" in m and abs(s[k] - m["metrics"][mk]) > 1e-9:
                        bad.append(f"{ep}: {k} {s[k]} against manifest {m['metrics'][mk]}")
            rows.append({"run": run.name, **{k: m[k] for k in ("room", "arm", "condition")}, **s, **end})
    return pd.DataFrame(rows), hashes, bad


def rung_of(arm: str) -> str:
    """The rung of an instance arm: its name up to the first "-" (``N1-8b236d`` -> N1; ``N1`` -> N1)."""
    return arm.split("-")[0]


def arm_class(arm: str) -> str:
    """The arm's class: connectome, reference (REFERENCE, by the name up to the first "-") or rung."""
    return "connectome" if arm == "connectome" else "reference" if rung_of(arm) in REFERENCE else "rung"


def arm_order(arms) -> list[str]:
    """Arms by class (CLASSES), then name."""
    return sorted(arms, key=lambda a: (CLASSES.index(arm_class(a)), a))


def outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Per arm and condition (arms by class): episodes, success rate, mean pSPL and contacts (contact onsets)
    per episode, from the scored episodes (flybrain/metrics/navigation.score)."""
    rows = []
    for a in arm_order(df.arm.unique()):
        for c in sorted(df.condition.unique(), key=lambda c: (c != "nominal", c)):
            d = df[(df.arm == a) & (df.condition == c)]
            if len(d):
                rows.append({"arm": a, "class": arm_class(a), "condition": c, "episodes": len(d),
                             "success_rate": float(d.success.mean()), "pspl_mean": float(d.pspl.mean()),
                             "contacts_per_episode": float(d.collisions.mean())})  # fmt: skip
    return pd.DataFrame(rows)


def criterion(df: pd.DataFrame) -> dict:
    """Statistic per arm, the criterion per rung (its instance arms pooled), drops, floor and the reliability
    rule's episode count per rung (null SD the rung's instance SD; 0 at K = 1). Arms with no H1 episodes
    (the teacher's nominal-only line, option C) carry no statistic: they are named under no_h1_episodes, not
    in arms. An arm with episodes under some H1 conditions but not all (a partial run) is refused, so it
    cannot quietly leave its rung and lower K."""
    conds = sorted(df.condition.unique())
    h1 = [c for c in conds if c != "nominal"]
    by = {
        a: {c: df.pspl[(df.arm == a) & (df.condition == c)].to_numpy() for c in conds}
        for a in df.arm.unique()
    }
    partial = {a: [c for c in h1 if not len(by[a][c])] for a in by}
    partial = {a: m for a, m in partial.items() if 0 < len(m) < len(h1)}
    if partial:
        raise ValueError(f"arms missing some H1 conditions (arm: missing): {partial}")
    arms = sorted(a for a in by if all(len(by[a][c]) for c in h1))
    rung_arms = [a for a in arms if arm_class(a) == "rung"]
    if "connectome" not in arms or "nominal" not in conds or not h1 or not rung_arms:
        raise ValueError(f"need the connectome, a rung arm, nominal and an H1 condition: {arms}, {conds}")
    stat = {a: dr.statistic(by[a], h1) for a in arms}
    nominal = {a: float(by[a]["nominal"].mean()) for a in arms}
    members = {r: [a for a in rung_arms if rung_of(a) == r] for r in dict.fromkeys(map(rung_of, rung_arms))}
    rungs = {r: np.array([stat[a] for a in m]) for r, m in members.items()}
    room = df[df.condition.isin(h1)].pivot_table(index="room", columns="arm", values="pspl")
    if len(room) % 2:
        raise ValueError(f"the split-half rule needs an even number of rooms, got {len(room)}")
    reliability = {}
    for r, m in members.items():
        d = room["connectome"].to_numpy()[:, None] - room[m].to_numpy()  # (room, instance), paired
        noise = dr.split_half_noise_sd(d[0::2].mean(0), d[1::2].mean(0))
        null = float(np.std(rungs[r], ddof=1)) if len(m) > 1 else 0.0
        n, cap = dr.episode_count(noise, len(d), null_sd=null, delta=DELTA)
        by_room = {x: dict(zip(m, row, strict=True)) for x, row in zip(room.index, d.tolist(), strict=True)}
        reliability[r] = {"paired_difference_by_room": by_room, "noise_sd": noise, "null_sd": null,
                          "episodes_per_condition": n, "at_cap": cap}  # fmt: skip
    drop = {a: float(dr.drop_from_nominal(nominal[a], stat[a])) for a in arms}
    not_run = {} if "N3c" in rungs else dict.fromkeys(NOT_RUN, "not run")
    return {
        "status": SMOKE,
        "statistic": "mean pSPL over the H1 conditions " + ", ".join(h1) + ", episodes pooled over rooms",
        "no_h1_episodes": sorted(set(by) - set(arms)),
        "arms": {a: {"class": arm_class(a), "rung": rung_of(a) if a in rung_arms else a, "statistic": stat[a],
                     "nominal": nominal[a], "drop_from_nominal": drop[a]} for a in arms},
        "criterion": dr.criterion(stat["connectome"], rungs) | not_run,
        "drop_by_rung": {r: {"connectome": drop["connectome"], "mean": float(np.mean([drop[a] for a in m])),
                             "min": min(drop[a] for a in m), "max": max(drop[a] for a in m)}
                         for r, m in members.items()},
        "floor_beats_goal": {a: {c: dr.beats_goal(by[a][c], by["goal"][c]) for c in conds} for a in rung_arms}
        if "goal" in arms else "no goal arm",
        "reliability": {"halves": [list(room.index[0::2]), list(room.index[1::2])], "rooms": len(room),
                        "delta_illustrative": DELTA, "per_rung": reliability},
    }  # fmt: skip


def table(res: dict) -> pd.DataFrame:
    """The criterion table: one row per arm by class (statistic, nominal, drop) with its rung's K, p80 and
    verdict (empty for the connectome and the reference arms)."""
    rows = []
    for a in arm_order(res["arms"]):
        v = res["arms"][a]
        c = res["criterion"].get(v["rung"], {})
        rows.append({"arm": a, "class": v["class"], "rung": v["rung"], "nominal_pspl": v["nominal"],
                     "h1_pspl": v["statistic"],
                     "drop_from_nominal": v["drop_from_nominal"], "K": c.get("K"), "rung_p80": c.get("p80"),
                     "connectome_above_p80": c.get("above_p80"), "holds": c.get("holds"),
                     "descriptive": c.get("descriptive")})  # fmt: skip
    return pd.DataFrame(rows)


def figure(df: pd.DataFrame, *, theme: str = "light"):
    """Per panel: each arm's rooms (dots) and mean (bar tick), nominal and the H1 conditions side by side;
    arms by class, the classes apart (dotted lines) and named."""
    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import palette, theme_context

    p = palette(theme)
    arms = arm_order(df.arm.unique())
    cls = [arm_class(a) for a in arms]
    conds = sorted(df.condition.unique(), key=lambda c: (c != "nominal", c))  # nominal first
    with theme_context(theme):
        fig = new_figure(theme, 4.0 * len(PANELS), 4.2 + 0.08 * len(arms))
        for j, (col, label) in enumerate(PANELS):
            ax = fig.add_subplot(1, len(PANELS), j + 1)
            for i, arm in enumerate(arms):
                for k, c in enumerate(conds):
                    y = df[(df.arm == arm) & (df.condition == c)][col].to_numpy()
                    x = i + (k - (len(conds) - 1) / 2) * 0.3
                    ax.plot(np.full(len(y), x), y, ls="none", marker="o", ms=2.5, alpha=0.5,
                            color=p.series[k], label=c if i == 0 else None)  # fmt: skip
                    ax.plot([x - 0.12, x + 0.12], [y.mean()] * 2, color=p.ink, lw=1.2)
            ax.set_xticks(range(len(arms)), arms, rotation=90 if len(arms) > 3 else 0, fontsize=7)
            ax.set_xlim(-0.5, len(arms) - 0.5)
            for i in range(1, len(arms)):
                if cls[i] != cls[i - 1]:
                    ax.axvline(i - 0.5, color=p.ink_secondary, lw=0.8, ls=":")
            for k in dict.fromkeys(cls):
                x = np.mean([i for i, c in enumerate(cls) if c == k])
                ax.text(x, 0.98, k, transform=ax.get_xaxis_transform(), ha="center", va="top",
                        color=p.ink_secondary, fontsize=7)  # fmt: skip
            ax.set_title(label, color=p.ink, fontsize=9)
            if j == 0:
                ax.legend(frameon=False, labelcolor=p.ink, fontsize=7)
        n_room = df.room.nunique()
        fig.suptitle(f"Closed-loop outcomes, one episode per room ({n_room} rooms), dots rooms, ticks means: "
                     f"{SMOKE}; {FIG_NOTE}", color=p.ink, fontsize=9)  # fmt: skip
    return fig


def criterion_figure(res: dict, *, theme: str = "light"):
    """Left: each rung's instance statistics, its 80th percentile, the connectome's statistic and the
    reference arms' beside them (never inside a rung). Right: the drop from nominal to the H1 conditions per
    arm, coloured by class."""
    from flybrain.viz.figures import new_figure, ref_line
    from flybrain.viz.style import palette, theme_context

    p = palette(theme)
    crit = {r: v for r, v in res["criterion"].items() if isinstance(v, dict)}
    with theme_context(theme):
        fig = new_figure(theme, 11.0, 4.2)
        ax = fig.add_subplot(1, 2, 1)
        s0 = res["arms"]["connectome"]["statistic"]
        for i, (r, c) in enumerate(crit.items()):
            v = [a["statistic"] for a in res["arms"].values() if a["rung"] == r]
            ax.plot(np.full(len(v), i), v, ls="none", marker="o", color=p.series[i + 1],
                    label=f"{r} (K = {c['K']})")  # fmt: skip
            ax.plot([i - 0.2, i + 0.2], [c["p80"]] * 2, color=p.ink_secondary, lw=1.5,
                    label="rung 80th percentile" if i == 0 else None)  # fmt: skip
        ref_line(ax, s0, p, f"connectome {s0:.3f}", "y")
        refs = [a for a in arm_order(res["arms"]) if res["arms"][a]["class"] == "reference"]
        for j, a in enumerate(refs):
            v = res["arms"][a]["statistic"]
            ax.axhline(v, color=p.series[(len(crit) + 1 + j) % len(p.series)], lw=1.0, ls="--",
                       label=f"{a} (reference) {v:.3f}")  # fmt: skip
        ax.set_xticks(range(len(crit)), list(crit))
        ax.set_xlim(-0.6, len(crit) - 0.4)
        ax.set_ylabel("statistic: mean pSPL over the H1 conditions")
        ax.set_title("Directional criterion, descriptive below K = 49", color=p.ink, fontsize=9)
        ax.legend(frameon=False, labelcolor=p.ink, fontsize=7)
        ax = fig.add_subplot(1, 2, 2)
        arms = arm_order(res["arms"])
        drop = [res["arms"][a]["drop_from_nominal"] for a in arms]
        cls = [res["arms"][a]["class"] for a in arms]
        for k, name in enumerate(CLASSES):
            i = [j for j, c in enumerate(cls) if c == name]
            ax.bar(i, [drop[j] for j in i], color=p.series[k], label=name)
        ax.legend(frameon=False, labelcolor=p.ink, fontsize=7)
        ax.axhline(0.0, color=p.ink_secondary, lw=0.8)
        ax.set_xticks(range(len(arms)), arms, rotation=90, fontsize=7)
        ax.set_ylabel("drop from nominal (pSPL)")
        ax.set_title("Drop from nominal under the H1 conditions, per arm", color=p.ink, fontsize=9)
        fig.suptitle(f"Closed-loop directional criterion: {SMOKE}; {FIG_NOTE}", color=p.ink, fontsize=9)
    return fig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--root", type=Path, default=REPO_ROOT / "data",
                    help="derived/ and figures/ go under it; MLflow only with the default")  # fmt: skip
    ap.add_argument("--end-rule", choices=END_RULES, default="stored",
                    help="stored: as the streams end; goal: decisions 18 and 21 applied")  # fmt: skip
    args = ap.parse_args(argv)
    df, hashes, bad = score_runs(args.runs, args.end_rule)
    for b in bad:
        print("MISMATCH", b)
    try:
        res = criterion(df)
    except ValueError as e:  # a run that cannot carry the criterion (the arrival smoke: one arm)
        res = {"status": SMOKE, "criterion": f"not applied: {e}"}
    sources = {"runs": [f"{r.parent.name}/{r.name}" for r in args.runs], "streams_sha256": hashes}
    if args.end_rule != "stored":  # the stored rule's keys and files stay as they were
        sources["end_rule"] = res["end_rule"] = END_RULE_NOTE
        res["reference"] = REFERENCE_NOTE
    res["outcomes"] = (out_tab := outcomes(df)).to_dict("records")
    tab = table(res) if "arms" in res else None
    sha, dirty = git_state()
    key = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:16]
    out = args.root / "derived" / "closed_loop_scores" / key
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "episodes.csv", index=False)
    out_tab.to_csv(out / "outcomes.csv", index=False)
    outputs = [f for f in OUTPUTS if f != "criterion.csv" or tab is not None]
    if tab is not None:
        tab.to_csv(out / "criterion.csv", index=False)
    (out / "results.yaml").write_text(yaml.safe_dump(res, sort_keys=False), encoding="utf-8")
    manifest = {"status": SMOKE, "sources": sources, "git_sha": sha, "git_dirty": dirty, "mismatches": bad,
                "outputs": {f: sha256_file(out / f) for f in outputs}}  # fmt: skip
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    cols = ["room", "arm", "condition", "pspl", "pspl_to_failure", "collisions_per_km", "protective_per_km",
            "clearance_static_min_m", "clearance_people_min_m", "readout_share_omega"]  # fmt: skip
    cols += [c for c in ("ended_by", "end_step", "reference_m") if c in df]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(out_tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if tab is not None:
        print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(yaml.safe_dump({k: res[k] for k in ("criterion", "drop_by_rung")}, sort_keys=False))
    else:
        print(res["criterion"])
    figs = args.root / "figures"
    if args.root.resolve() != (REPO_ROOT / "data").resolve():
        save_figures(df, res, key, figs)
        print(f"wrote {out} (no MLflow run outside data/)")
        return 1 if bad else 0

    import mlflow

    from flybrain.provenance.run_card import default_tracking_uri, flat_metrics, log_run_card, plain_run_card
    from flybrain.viz.figures import log_figures

    config = {"run_id": f"e3-closedloop-scores-{key}", "paper": "A", "experiment": "E3", "out": str(out),
              "sources": sources, "status": SMOKE, "delta_illustrative": DELTA}  # fmt: skip
    run_id = log_run_card(plain_run_card(config, engine="analysis", task="T1"), experiment_name=EXPERIMENT)
    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    metrics: dict[str, float] = {}
    flat_metrics("crit", res, metrics)  # skips the strings
    for r in df.itertuples():
        flat_metrics(f"{r.room}-{r.arm}-{r.condition}", {c: getattr(r, c) for c, _ in PANELS}, metrics)
    for k, v in metrics.items():
        client.log_metric(run_id, k, v)
    client.set_tag(run_id, "smoke", "true")
    for f in (*outputs, "manifest.yaml"):
        client.log_artifact(run_id, str(out / f))
    log_figures(save_figures(df, res, key, figs), run_id, client=client)
    print(f"wrote {out}, MLflow run {run_id}")
    return 1 if bad else 0


def save_figures(df: pd.DataFrame, res: dict, key: str, root: Path) -> list[Path]:
    """The outcome figure and, when the criterion applied, the criterion figure, both themes, under root."""
    from flybrain.viz.figures import save_themed

    run = f"scores-{key}"
    paths = save_themed(figure, df, experiment="E3_closedloop", run=run, name="outcomes", root=root)
    if "arms" in res:
        paths += save_themed(criterion_figure, res, experiment="E3_closedloop", run=run, name="criterion",
                             root=root)  # fmt: skip
    return paths


if __name__ == "__main__":
    sys.exit(main())
