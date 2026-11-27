"""E7 (H4) on the workstation: IL-N5 and IL-N6 in open-loop form, the H4 design table and the power
simulation. A smoke, not a result: stored pilot material, illustrative variance components, stand-ins for
the PI's open decisions throughout.

    scripts/polite_run.sh -c 6 -m 48G -- uv run --frozen --extra frontend python -I scripts/run_h4_design.py

IL-N5 and IL-N6 (baselines/il_core): the teacher round of the DAgger schedule on the 16 nominal scene blocks
of the sprint 8 GPU pilot, label y - u_goal with u_goal the linear law of the closed-loop bundle; x the
stored DN-pool features of the median N5 instance (by the pilot's nominal I) or the N6 vector of the cached
VPN currents (held as in the pilot, filtered by tau_r, projected to N_DN). I from the nested scene-block CV;
each also scored on the pilot's target e (g_hat zeroed) and checked against the pilot's I. The round-0
readouts (all blocks) are saved. Design: analysis/h4_design.py. Power: analysis/power.py on components
from the sprint 10 closed-loop smoke (rooms as courses, the two readout arms as seeds, nominal and T4.1 as
repeated trials; illustrative only); the MDC is reported as a function of the seed-by-domain SD and the
courses per seed only. Seed intercepts cancel in the drop, so the seed-by-domain term alone decides the bar
check, and nothing here estimates it: no design point and no bar verdict until the PI registers a prior.

Outputs: data/derived/E7_il/<hash>/ (results.yaml, design.yaml, schedule.csv, il_n5.npz, il_n6.npz,
manifest.yaml with source hashes and git state), figures data/figures/E7_il/<run>/, MLflow experiment E7-il.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from analysis import h4_design as h4
from analysis import power
from baselines import il_core
from baselines.common import N_DN, STAND_INS
from flybrain.connectome.sources import sha256_file
from flybrain.ladder.n6 import projection
from flybrain.openloop import cache, states
from flybrain.openloop.conditions import CACHE_ROOT
from flybrain.provenance.run_card import REPO_ROOT, git_state, log
from flybrain.readout.features import n6_vector
from flybrain.readout.goal import law_of, linear_law
from flybrain.readout.ridge import nested_cv
from flybrain.teacher import run_labels

DERIVED = REPO_ROOT / "data" / "derived"
PILOT = DERIVED / "openloop_pilot" / "5a875502d72c72ad"
BUNDLE = DERIVED / "closed_loop_bundle" / "12939da8702f1ac1"
SCORES = DERIVED / "closed_loop_scores" / "d0803a34ede7f01f"
MAP_ID = "68d9cf1e77830221"
EXPERIMENT, FIG_EXPERIMENT = "E7-il", "E7_il"
SCHEDULE_SEED, POWER_SEED, N_SIM = 0, 0, 20000
COURSES = (5, 10, 20, 40)  # courses per seed in the power curve
SD_SEED_DOMAIN = (0.0, 0.025, 0.05)  # seed-by-domain SD in pSPL (sensitivity)
SMOKE = "smoke, not a result: open-loop form on stored pilot material, illustrative variance components"
EXTRA_STAND_INS = (
    "median N5 = lower median of two pilot instances by nominal pilot I",
    "GRU observation and sizes of baselines/common (docs/05 6.6, nearest-count rule)",
)
DESIGN_VERSION = 2  # 1: design point and bar verdict from the stand-in seed-by-domain = seed variance


def material(res: dict, manifest: dict):
    """Blocks, the label r = y - u_goal (bundle law), the pilot's target e and the block id per step."""
    labs = [run_labels.read(run_labels.OUT / manifest["labels"][b][0]) for b in res["blocks"]]
    law, _ = law_of(BUNDLE)  # checked against bundle.yaml
    f_c, y, y_free = (np.concatenate([lb[k] for lb in labs]) for k in ("f_c", "y", "y_free"))
    blocks = np.repeat(np.arange(len(labs)), [len(lb["t"]) for lb in labs])
    return y - linear_law(law, f_c), y - y_free, blocks


def n5_features(name: str, res: dict) -> np.ndarray:
    """Stored nominal DN-pool features of a pilot instance over all blocks."""
    parts = []
    for b in res["blocks"]:
        with np.load(PILOT / "states" / name / f"{b}.npz") as f:
            parts.append(f["features"][res["streams"][b].index("nominal")])
    return np.concatenate(parts).astype(np.float64)


def n6_features(res: dict) -> tuple[np.ndarray, list[str]]:
    """N6 vector of the cached nominal currents (held, filtered, projected to N_DN) and the cache manifests'
    currents hashes."""
    parts, hashes, proj = [], [], None
    for b in res["blocks"]:
        c, doc = cache.read(CACHE_ROOT / MAP_ID / b / "nominal", mmap=True)
        cur = states.held(c["currents"], c["grey_current"])
        proj = projection(cur.shape[1], N_DN) if proj is None else proj
        parts.append(n6_vector(cur) @ proj)
        hashes.append(doc["files"]["currents.npy"])
    return np.concatenate(parts), hashes


def readouts(res: dict, manifest: dict, out: Path) -> dict:
    """IL-N5 and IL-N6: nested-CV I on r and on e (checked against the pilot), round-0 fit saved."""
    r, e, blocks = material(res, manifest)
    pilot_i = res["information_retained"]
    n5 = il_core.median_instance({n: v["nominal"] for n, v in pilot_i.items() if n.startswith("N5-")})
    t0 = time.perf_counter()
    x6, cur_hashes = n6_features(res)
    log(f"N6 vector {x6.shape} ({time.perf_counter() - t0:.0f} s)")
    got = {}
    for arm, name, x in (("IL-N5", n5, n5_features(n5, res)), ("IL-N6", "N6", x6)):
        on_r, on_e = nested_cv(x, r, blocks), nested_cv(x, e, blocks)
        diff = abs(on_e["I"] - pilot_i[name]["nominal"])
        if diff > 1e-6:
            raise SystemExit(f"{arm}: I on e {on_e['I']} differs from the pilot's {pilot_i[name]['nominal']}")
        (m,) = il_core.dagger([(x, r, blocks)])
        np.savez(out / f"{arm.lower().replace('-', '_')}.npz", **m)
        got[arm] = {
            "substrate": name,
            "I": on_r["I"],
            "r2": on_r["r2"].tolist(),
            "lam_outer": on_r["lam"],
            "I_on_e": on_e["I"],
            "pilot_I_on_e": pilot_i[name]["nominal"],
            "check_abs_diff": diff,
            "round0_lam": float(m["lam"]),
            "round0_W_norm": np.linalg.norm(m["W"], axis=0).tolist(),
            "round0_b": m["b"].tolist(),
            "n_samples": len(r),
            "blocks": len(np.unique(blocks)),
        }
        log(
            f"{arm} ({name}): I on y - u_goal {on_r['I']:.4f} {on_r['r2'].round(4).tolist()}, on e "
            f"{on_e['I']:.4f} (pilot {pilot_i[name]['nominal']:.4f})"
        )
    got["labels"] = "y - u_goal, u_goal the bundle's linear law; teacher seed 0; label lag 0"
    got["schedule"] = (
        f"teacher round only (open-loop form); the {il_core.ROUNDS} rounds of "
        f"{il_core.EPISODES_PER_ROUND} episodes need closed-loop rollouts"
    )
    got["currents_sha256"] = cur_hashes
    return got


def components(df: pd.DataFrame) -> dict:
    """Method-of-moments variance components of pSPL on a balanced course x seed table with repeats:
    course (room), seed (readout arm), trial (residual and interaction); negative estimates set to 0."""
    a, b = df["room"].nunique(), df["arm"].nunique()
    n = len(df) // (a * b)
    grand = df["pspl"].mean()
    ms_c = b * n * ((df.groupby("room")["pspl"].mean() - grand) ** 2).sum() / (a - 1)
    ms_s = a * n * ((df.groupby("arm")["pspl"].mean() - grand) ** 2).sum() / (b - 1)
    fit = df.groupby("room")["pspl"].transform("mean") + df.groupby("arm")["pspl"].transform("mean") - grand
    ms_e = ((df["pspl"] - fit) ** 2).sum() / (len(df) - a - b + 1)
    return {
        "var_course": max((ms_c - ms_e) / (b * n), 0.0),
        "var_seed": max((ms_s - ms_e) / (a * n), 0.0),
        "var_trial": float(ms_e),
        "courses": a,
        "seeds": b,
        "repeats": n,
    }


def power_study() -> dict:
    """Illustrative components from the closed-loop smoke and the MDC by seed-by-domain SD and courses."""
    df = pd.read_csv(SCORES / "episodes.csv")
    comp = components(df[df["arm"] != "goal"])
    kw = {"n_seeds": h4.SEEDS_ROBOT, "n_sim": N_SIM, "seed": POWER_SEED}
    curves = {
        f"{s:g}": [
            power.mdc(comp["var_course"], comp["var_trial"], comp["var_seed"], s**2, n_courses=c, **kw)
            for c in COURSES
        ]
        for s in SD_SEED_DOMAIN
    }
    exact = {
        f"{s:g}": power.mdc_exact(comp["var_trial"], s**2, n_seeds=h4.SEEDS_ROBOT) for s in SD_SEED_DOMAIN
    }
    return {
        "illustrative": True,
        "source": "sprint 10 closed-loop smoke: 2 rooms, 2 readout arms, 2 conditions",
        "components": comp,
        "bar": power.BAR,
        "open": "the seed-by-domain variance decides the bar check (seed intercepts cancel) and is not "
        "estimated here: no design point or bar verdict until the PI registers a prior",
        "courses": list(COURSES),
        "sd_seed_domain": list(SD_SEED_DOMAIN),
        "mdc_by_courses": curves,
        "mdc_exact_10_courses": exact,
        "n_sim": N_SIM,
        "seed": POWER_SEED,
    }


def fig_schedule(design: dict, *, theme: str = "light"):
    """Run order per course (rows) and position (columns), coloured by arm, seed written in the cell."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import palette, series_color, theme_context

    p, sched = palette(theme), design["schedule"]
    arms = [a["arm"] for a in design["arms"] if a["robot"]]
    grid = np.array([[arms.index(q.split("/")[0]) for q in c["order"]] for c in sched])
    with theme_context(theme):
        fig = new_figure(theme, 10.0, 4.6)
        ax = fig.add_subplot()
        cmap = ListedColormap([series_color(i, theme) for i in range(len(arms))])
        ax.imshow(grid, cmap=cmap, aspect="auto", vmin=-0.5, vmax=len(arms) - 0.5)
        ax.grid(False)
        for i, c in enumerate(sched):
            for j, q in enumerate(c["order"]):
                ax.text(j, i, q.split("/s")[1], ha="center", va="center", fontsize=7, color=p.surface)
        ax.set_yticks(range(len(sched)), [f"{c['course']} (env {c['env']})" for c in sched])
        ax.set_xticks(range(grid.shape[1]), [str(k + 1) for k in range(grid.shape[1])])
        ax.set_xlabel("run position within the course (seeded subset of Williams square rows: not balanced)")
        ax.legend(
            handles=[Patch(color=series_color(i, theme), label=a) for i, a in enumerate(arms)],
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            frameon=False,
            fontsize=8,
        )
        t = design["totals"]
        ax.set_title(
            f"H4 robot schedule (design, smoke): {t['real_trials']} real trials; cell: seed", loc="left"
        )
    return fig


def fig_power(pw: dict, *, theme: str = "light"):
    """MDC against courses per seed, one line per seed-by-domain SD, and the 0.1 bar."""
    from matplotlib.ticker import NullFormatter

    from flybrain.viz.figures import new_figure, ref_line
    from flybrain.viz.style import LINE_W, MARKER_SIZE, palette, series_color, theme_context

    p = palette(theme)
    with theme_context(theme):
        fig = new_figure(theme, 6.4, 4.0)
        ax = fig.add_subplot()
        for i, (s, ys) in enumerate(pw["mdc_by_courses"].items()):
            ax.plot(
                pw["courses"],
                ys,
                marker="o",
                lw=LINE_W,
                ms=MARKER_SIZE,
                color=series_color(i, theme),
                label=f"seed x domain SD {s} pSPL",
            )
        ref_line(ax, pw["bar"], p, "0.1 pSPL bar", "y")
        ax.set_xscale("log")
        ax.set_xticks(pw["courses"], [str(c) for c in pw["courses"]])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("courses per seed (3 seeds per arm)")
        ax.set_ylabel("minimum detectable contrast (pSPL)")
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
        ax.set_title(
            "H4 power by seed x domain SD (illustrative components; awaits a registered prior)",
            loc="left",
            fontsize=9,
        )
    return fig


def main() -> int:
    t0 = time.perf_counter()
    res = yaml.safe_load((PILOT / "results.yaml").read_text())
    manifest = yaml.safe_load((PILOT / "manifest.yaml").read_text())
    config = {
        "pilot": PILOT.name,
        "bundle": BUNDLE.name,
        "scores": SCORES.name,
        "map": MAP_ID,
        "schedule_seed": SCHEDULE_SEED,
        "power_seed": POWER_SEED,
        "n_sim": N_SIM,
        "courses": COURSES,
        "sd_seed_domain": SD_SEED_DOMAIN,
        "n6_projection_seed": 0,
        "design_version": DESIGN_VERSION,
    }
    files = [
        PILOT / "results.yaml",
        PILOT / "manifest.yaml",
        BUNDLE / "bundle.yaml",
        BUNDLE / "law.npz",
        SCORES / "episodes.csv",
        SCORES / "manifest.yaml",
    ]
    sources = {str(f.relative_to(DERIVED)): sha256_file(f) for f in files}
    key = hashlib.sha256(json.dumps({"sources": sources, "config": config}, sort_keys=True).encode())
    out = DERIVED / "E7_il" / key.hexdigest()[:16]
    if out.exists():
        raise SystemExit(f"{out} exists; it is not rewritten")
    out.mkdir(parents=True)
    log(f"output {out}")

    table = h4.arms()
    design = {
        "status": SMOKE,
        "arms": table,
        "totals": h4.totals(table),
        "courses": h4.courses(),
        "schedule": h4.schedule(table, SCHEDULE_SEED),
        "schedule_seed": SCHEDULE_SEED,
        "schedule_rule": "course i takes row i of a Williams square over the 19 robot policies, labels "
        "shuffled by the seed; ten courses are a subset of its 38 rows, so positions and "
        "carryover are not balanced (run order open for the PI)",
        "repetitions_per_seed_and_course": 1,
        "seeds_to_robot": "the first three registered: 0, 1, 2",
        "twins": "one twin episode per course and policy run; each twin injects its arm's measured latency",
    }
    (out / "design.yaml").write_text(yaml.safe_dump(design, sort_keys=False), encoding="utf-8")
    rows = [
        {"course": c["course"], "env": c["env"], "position": j + 1, "policy": q}
        for c in design["schedule"]
        for j, q in enumerate(c["order"])
    ]
    pd.DataFrame(rows).to_csv(out / "schedule.csv", index=False)
    il = readouts(res, manifest, out)
    pw = power_study()
    log(f"power: {pw['components']}, MDC at 10 courses by seed x domain SD {pw['mdc_exact_10_courses']}")
    results = {
        "status": SMOKE,
        "stand_ins": [*STAND_INS, *EXTRA_STAND_INS],
        "il": il,
        "power": pw,
        "totals": design["totals"],
        "wall_s": time.perf_counter() - t0,
    }
    results = json.loads(json.dumps(results, default=lambda o: o.item() if hasattr(o, "item") else list(o)))
    (out / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False), encoding="utf-8")
    sha, dirty = git_state()
    outputs = {f.name: sha256_file(f) for f in sorted(out.iterdir()) if f.name != "manifest.yaml"}
    doc = {
        "status": SMOKE,
        "sources": sources,
        "config": config,
        "git_sha": sha,
        "git_dirty": dirty,
        "outputs": outputs,
    }
    (out / "manifest.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    log_run(out, results, design)
    return 0


def log_run(out: Path, results: dict, design: dict) -> None:
    """MLflow run (E7-il): run card, metrics, files and both figures."""
    import mlflow

    from flybrain.provenance.run_card import default_tracking_uri, flat_metrics, log_run_card, plain_run_card
    from flybrain.viz.figures import log_figures, save_themed

    manifest = yaml.safe_load((out / "manifest.yaml").read_text())
    run = f"e7-il-{out.name}"
    card = {
        "run_id": run,
        "paper": "B",
        "experiment": "E7",
        "out": str(out),
        "sources": manifest["sources"],
        "config": manifest["config"],
        "status": SMOKE,
        "stand_ins": [*STAND_INS, *EXTRA_STAND_INS],
    }
    run_id = log_run_card(plain_run_card(card, engine="analysis", task="E7-il"), experiment_name=EXPERIMENT)
    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    metrics: dict[str, float] = {}
    for arm in ("IL-N5", "IL-N6"):
        flat_metrics(arm, {k: results["il"][arm][k] for k in ("I", "I_on_e", "round0_lam")}, metrics)
    flat_metrics("power", {k: results["power"][k] for k in ("components", "mdc_exact_10_courses")}, metrics)
    flat_metrics("totals", results["totals"], metrics)
    for k, v in metrics.items():
        client.log_metric(run_id, k, v)
    client.set_tag(run_id, "smoke", "true")
    for f in sorted(out.iterdir()):
        client.log_artifact(run_id, str(f))
    for name, builder, arg in (("schedule", fig_schedule, design), ("power", fig_power, results["power"])):
        log_figures(
            save_themed(builder, arg, experiment=FIG_EXPERIMENT, run=run, name=name), run_id, client=client
        )
    log(f"wrote {out}, MLflow run {run_id}")


if __name__ == "__main__":
    sys.exit(main())
