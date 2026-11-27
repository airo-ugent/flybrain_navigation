"""Compute the time-scaling factor s: design distributions, the docs/05 1.2 rule and the 1.3 latency ceiling.

Every number in docs/decisions/wp1-time-scaling.md comes from this script. Writes
data/derived/time_scaling/<id>/results.yaml (inputs, source hashes, results), figures (light and dark) to
data/figures/WP1_time_scaling/<run>/ and an MLflow run with a run card. CPU only, a few seconds::

    uv run --frozen python -I scripts/compute_s.py

With ``--steps`` (E1 "Time scaling"; a smoke under the stand-ins, not a registration) the ceiling is rerun
with L_fe and L_core measured by scripts/run_time_scaling_steps.py, every other input unchanged::

    uv run --frozen python -I scripts/compute_s.py --steps data/derived/E1_time_scaling/<hash>/results.yaml

Two variants: "median" (L_fe the median over the bright and dark steps, L_core the median over the
networks and both steps) and "upper" (the largest of each). Each writes its own results.yaml as above (the
id hashes the inputs, the measurement's file hash included); the summary ceiling_measured.yaml, the figure
and the run card go to data/figures/E1_time_scaling/<run>/, the MLflow run to "E1-time-scaling".
"""

from __future__ import annotations

import argparse
import datetime as _dt
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from flybrain.config import canonical_json, sha256_hex
from flybrain.connectome.sources import sha256_file
from flybrain.interfaces import time_scaling as ts
from flybrain.provenance.run_card import REPO_ROOT, RunCard, default_tracking_uri, log, plain_run_card
from flybrain.viz.figures import log_figures, new_figure, ref_line, save_themed
from flybrain.viz.style import MARKERS, series_color, theme_context

SEED = 0
N = 100_000  # samples per scene class

# T1 and T3 design distributions: a proposal for the PI to register (docs/04 section 1.4), all [design].
# Ranges are uniform; speed fractions multiply the speed cap; "along" is the share of an agent's speed
# directed at the eye on an approach (0 = crossing, 1 = head-on).
SPEED_CAP = 0.4  # m/s, the platform's design maximum; the trial cap lies at or below it
DESIGN = {
    "T1 static surroundings": dict(r=(0.5, 5.0), robot=(0.5, 1.0), agent=(0.0, 0.0), half=(0.1, 0.5)),
    "T1 walking people": dict(r=(0.5, 5.0), robot=(0.5, 1.0), agent=(0.5, 1.4), half=(0.25, 0.25)),
    "T3 human actors": dict(r=(0.5, 5.0), robot=(0.0, 1.0), agent=(0.5, 1.4), half=(0.25, 0.25)),
    "T3 pet proxy": dict(r=(0.5, 5.0), robot=(0.0, 1.0), agent=(0.3, 1.0), half=(0.1, 0.25)),
}

# Published optima; see the record for what was and was not verified in the primary source.
OPTIMA = {
    "T4/T5 angular speed": dict(value=28.0, unit="deg/s", loom=False),  # Gruntman 2018, 2019
    "LPLC2 l/|v|": dict(value=40.0, unit="ms", loom=True),  # Klapoetke 2017 [verify: optimum]
    "giant fibre l/|v|": dict(value=40.0, unit="ms", loom=True),  # von Reyn 2014, 2017; Ache 2019 [verify]
}

# Latency ceiling, docs/05 1.3: declared upper bounds (ms) until E1 and WP5 measure them.
BOUNDS = {
    "L_cap": 35.0,  # 10 ms exposure plus one 60 fps frame plus ISP and SDK [design; measure]
    "L_link": 20.0,  # tethered mode only; 0 onboard and in simulation [design; measure]
    "L_sync": 21.0,  # docs/05 1.3
    "tau_r": 50.0,  # docs/05 1.3
    "L_cmd": 40.0,  # docs/05 1.3
    "L_ros": 10.0,  # [design; measure]
    "L_steer": 0.0,  # a stop brakes along the current module headings [design; verify: slew rate]
}
HOLD_MS = 20.0  # L_hold <= Delta t_fe, the pinned flyvis native step (model time)
L_FE_MS = 40.0  # front-end dynamics, model time [design; E1 measures]
L_CORE_MS = 20.0  # VPN-to-DN path, model time [design; E1 measures]
DECEL = 1.0  # m/s^2, braking limit [verify: field set and drive limits; mass 125 or 150 kg]
DECEL_SWEEP = (0.5, 1.0, 2.0)
HOLD_SWEEP = (HOLD_MS, 10.0)  # 10 ms: the docs/05 1.2 default front-end step

# Measured compute (context, not in the ceiling): sources hashed into the results.
E1_RESULTS = "data/derived/E1_engine_gate/e1-shiu-v783-brian2-full_20261007T124140/results.yaml"
FE_RECORD = "docs/decisions/wp3-input-map-freeze.md"
FE_WALL_MS_PER_STEP = 7.45  # whole chain per 20 ms model step, 8 CPU threads (FE_RECORD)

EXPERIMENT_DIR = "WP1_time_scaling"
MLFLOW_EXPERIMENT = "WP1-time-scaling"
MEASURED_EXPERIMENT_DIR = "E1_time_scaling"  # --steps
MEASURED_MLFLOW_EXPERIMENT = "E1-time-scaling"
SMOKE = "smoke under the stand-ins, not a gate decision or a registration"


def sample(rng: np.random.Generator, d: dict) -> tuple[np.ndarray, np.ndarray]:
    """Angular speeds (deg/s) of objects around the eye and l/|v| (ms) of approaches, for one class."""
    robot = rng.uniform(*d["robot"], N) * SPEED_CAP
    agent = rng.uniform(*d["agent"], N)
    pos = ts.annulus_points(rng, N, *d["r"])
    heading = rng.uniform(-np.pi, np.pi, N)
    vel = np.column_stack([agent * np.cos(heading) - robot, agent * np.sin(heading)])
    omega = np.degrees(ts.angular_speed(pos, vel))
    closing = robot + agent * rng.uniform(0.0, 1.0, N)
    half = rng.uniform(*d["half"], N)
    ok = closing > 0  # a stationary robot facing a stationary agent does not loom
    return omega, 1000.0 * half[ok] / closing[ok]


def e1_qrtf() -> float:
    res = yaml.safe_load((REPO_ROOT / E1_RESULTS).read_text(encoding="utf-8"))
    return float(np.median([q for c in res["conditions"].values() for q in c["qrtf_per_trial"]]))


def compute(l_fe: float = L_FE_MS, l_core: float = L_CORE_MS) -> dict:
    """Distributions, the rule and the ceiling, with L_fe + L_core (model ms) as given."""
    rng = np.random.default_rng(SEED)
    omega, loom = {}, {}
    for name, d in DESIGN.items():
        omega[name], loom[name] = sample(rng, d)
    pooled = {"omega": np.concatenate(list(omega.values())), "loom": np.concatenate(list(loom.values()))}

    def q(x: np.ndarray) -> dict[str, float]:
        return {f"p{p}": round(float(np.percentile(x, p)), 2) for p in (10, 25, 50, 75, 90)}

    design = {
        "T4/T5 angular speed": pooled["omega"],
        "LPLC2 l/|v|": pooled["loom"],
        "giant fibre l/|v|": pooled["loom"],
    }
    s_q, s_q_iqr = {}, {}
    for term, o in OPTIMA.items():
        x = design[term]
        s_q[term] = ts.required_s(float(np.median(x)), o["value"], o["loom"])
        lo, hi = (ts.required_s(float(np.percentile(x, p)), o["value"], o["loom"]) for p in (25, 75))
        s_q_iqr[term] = sorted([round(lo, 2), round(hi, 2)])
    chosen = ts.rule_s(s_q)

    def ceiling(decel: float, link: float, hold: float) -> dict:
        t_stop = ts.stopping_time_ms(SPEED_CAP, decel)
        robot = sum(BOUNDS.values()) - BOUNDS["L_link"] + link
        budget = {s: round(ts.core_budget_ms(s, t_stop, robot, hold), 1) for s in ts.CANDIDATES}
        adm = [s for s in ts.CANDIDATES if budget[s] >= l_fe + l_core]
        return {"t_stop_ms": t_stop, "L_rest_unscaled_ms": robot, "budget_ms": budget, "admissible": adm,
                "registered": ts.register(chosen, adm)}  # fmt: skip

    robot = sum(BOUNDS.values())
    max_decel = {  # braking limit (m/s^2) up to which s is admissible, tethered
        s: round(SPEED_CAP / ((s * (l_fe + l_core) + robot + s * HOLD_MS) / 1000.0), 3) for s in ts.CANDIDATES
    }
    med = {
        "angular_speed_deg_s": float(np.median(pooled["omega"])),
        "l_over_v_ms": float(np.median(pooled["loom"])),
    }
    model_medians = {s: {k: round(v * s if k.startswith("angular") else v / s, 1) for k, v in med.items()}
                     for s in ts.CANDIDATES}  # fmt: skip
    qrtf_model = e1_qrtf()
    fe_qrtf_model = FE_WALL_MS_PER_STEP / HOLD_MS
    return {
        "per_class": {n: {"angular_speed_deg_s": q(omega[n]), "l_over_v_ms": q(loom[n])} for n in DESIGN},
        "pooled": {"angular_speed_deg_s": q(pooled["omega"]), "l_over_v_ms": q(pooled["loom"])},
        "s_q": {k: round(v, 2) for k, v in s_q.items()},
        "s_q_iqr": s_q_iqr,
        "rule_cost": {s: round(ts.rule_cost(s, s_q), 3) for s in ts.CANDIDATES},
        "rule_s": chosen,
        "rule_s_iqr_corners": sorted({ts.rule_s({k: v[i] for k, v in s_q_iqr.items()}) for i in (0, 1)}),
        "ceiling": {
            f"decel {a:g} m/s2, link {link:g} ms, hold {hold:g} ms": ceiling(a, link, hold)
            for a in DECEL_SWEEP
            for link in (BOUNDS["L_link"], 0.0)
            for hold in HOLD_SWEEP
        },
        "model_time_medians": model_medians,
        "declared_L_fe_plus_L_core_ms": l_fe + l_core,
        "max_decel_admissible": max_decel,
        "compute_context": {
            "e1_brian2_qrtf_model_time_median": round(qrtf_model, 2),
            "e1_brian2_qrtf_robot_time": {s: round(qrtf_model / s, 2) for s in ts.CANDIDATES},
            "front_end_qrtf_model_time": round(fe_qrtf_model, 3),
            "front_end_qrtf_robot_time": {s: round(fe_qrtf_model / s, 3) for s in ts.CANDIDATES},
        },
        "_samples": pooled | {"omega_by_class": omega, "loom_by_class": loom},
    }


def inputs(l_fe: float = L_FE_MS, l_core: float = L_CORE_MS) -> dict:
    return {
        "seed": SEED, "n_per_class": N, "speed_cap": SPEED_CAP, "design": DESIGN, "optima": OPTIMA,
        "bounds_ms": BOUNDS, "hold_ms": HOLD_MS, "L_fe_ms": l_fe, "L_core_ms": l_core,
        "decel": DECEL, "decel_sweep": list(DECEL_SWEEP), "hold_sweep": list(HOLD_SWEEP),
        "candidates": list(ts.CANDIDATES), "fe_wall_ms_per_step": FE_WALL_MS_PER_STEP,
        "sources": {f: sha256_file(REPO_ROOT / f) for f in (E1_RESULTS, FE_RECORD)},
    }  # fmt: skip


def write_results(inp: dict, res: dict) -> Path:
    """data/derived/time_scaling/<id>/results.yaml, id from the inputs; an existing id must match exactly."""
    ident = sha256_hex(canonical_json(inp))[:16]
    out = REPO_ROOT / "data" / "derived" / "time_scaling" / ident
    text = yaml.safe_dump({"id": ident, "inputs": inp, "results": res}, sort_keys=False, width=110)
    path = out / "results.yaml"
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise RuntimeError(f"{path} exists with different content")
    else:
        out.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return path


# figures ------------------------------------------------------------------------------------------------
def distributions_figure(res: dict, *, theme: str = "light"):
    """Per-class distributions with the published optimum mapped back to robot time for each candidate s."""
    smp = res["_samples"]
    panels = (
        ("omega_by_class", "angular speed on the eye (deg/s, robot time)", "T4/T5 angular speed",
         "T4/T5 angular speed", (0.01, 1e3)),
        ("loom_by_class", "l/|v| of approaches (ms, robot time)", "LPLC2 l/|v|",
         "LPLC2 and giant-fibre l/|v|", (10, 1e4)),
    )  # fmt: skip
    with theme_context(theme) as p:
        fig = new_figure(theme, 10.0, 4.2)
        for ax, (key, xlabel, term, title, lim) in zip(fig.subplots(1, 2), panels, strict=True):
            bins = np.logspace(*np.log10(lim), 61)
            for i, (name, x) in enumerate(smp[key].items()):
                ax.hist(x, bins=bins, histtype="step", lw=1.6, color=series_color(i, theme), label=name)
            opt = OPTIMA[term]
            for s in ts.CANDIDATES:
                v = opt["value"] * s if opt["loom"] else opt["value"] / s
                ref_line(ax, v, p, f"s = {s}", "x")
            med = res["pooled"]["l_over_v_ms" if opt["loom"] else "angular_speed_deg_s"]["p50"]
            ax.axvline(med, color=p.ink_secondary, lw=1.2, ls=":")
            ax.set_xscale("log")
            ax.set_xlim(*lim)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("samples per bin")
            ax.set_title(
                f"{title}\noptimum {opt['value']:g} {opt['unit']} at each s; dotted: median {med:.3g}"
            )
        fig.axes[0].legend(loc="upper left", fontsize=7.5)
    return fig


def plot_budgets(ax, theme: str) -> None:
    """Largest L_fe + L_core the ceiling allows per s against the braking deceleration (tethered bounds)."""
    decels = np.linspace(0.3, 3.0, 55)
    robot = sum(BOUNDS.values())
    for i, s in enumerate(ts.CANDIDATES):
        b = [ts.core_budget_ms(s, ts.stopping_time_ms(SPEED_CAP, a), robot, HOLD_MS) for a in decels]
        ax.plot(decels, b, color=series_color(i, theme), marker=MARKERS[i], markevery=9, label=f"s = {s}")
    ax.set_ylim(0, 400)
    ax.set_xlabel("braking deceleration (m/s², from the speed cap of 0.4 m/s)")
    ax.set_ylabel("largest L_fe + L_core (model ms)")


def ceiling_figure(res: dict, *, theme: str = "light"):
    """Largest L_fe + L_core the ceiling allows per s, against the braking deceleration."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 7.0, 4.4)
        ax = fig.subplots()
        plot_budgets(ax, theme)
        ref_line(ax, L_FE_MS + L_CORE_MS, p, f"declared L_fe + L_core = {L_FE_MS + L_CORE_MS:g} ms", "y")
        ax.axvline(DECEL, color=p.ink_secondary, lw=1.2, ls=":")
        ax.legend(loc="upper right")
        ax.set_title("Latency ceiling: s admissible where its line lies above the declared bound\n"
                     f"tethered link bounds; dotted: declared deceleration {DECEL:g} m/s²")  # fmt: skip
    return fig


# --steps: the ceiling with measured L_fe and L_core --------------------------------------------------------
def measured(doc: dict[str, Any]) -> dict[str, dict[str, float]]:
    """From a run_time_scaling_steps results.yaml: L_fe and L_core (model ms), median and upper.

    A latency the run could not resolve (None) is left out of the median and the maximum.
    """
    fe = [v for v in doc["summary"]["L_fe_ms"]["per_step"].values() if v is not None]
    core = [
        v for s in doc["summary"]["L_core_ms"].values() for v in s["per_network"].values() if v is not None
    ]
    if not fe or not core:
        raise ValueError("no resolved L_fe or L_core in the measurement")
    return {
        "median": {"L_fe": float(np.median(fe)), "L_core": float(np.median(core))},
        "upper": {"L_fe": float(max(fe)), "L_core": float(max(core))},
    }


def measured_ceiling_figure(values: dict[str, dict[str, float]], *, theme: str = "light"):
    """Largest L_fe + L_core per s against deceleration (tethered, 20 ms hold), with the measured sums."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 7.4, 4.8)
        ax = fig.subplots()
        plot_budgets(ax, theme)
        for (name, v), ls in zip(values.items(), ((0, (5, 3)), (0, (8, 2, 2, 2))), strict=False):
            total = v["L_fe"] + v["L_core"]
            ax.axhline(total, color=p.ink, lw=1.1, ls=ls, label=f"measured {name}: {total:.1f} ms")
        declared = L_FE_MS + L_CORE_MS
        ax.axhline(declared, color=p.muted, lw=1.0, ls=":", label=f"declared: {declared:g} ms")
        ax.axvline(DECEL, color=p.ink_secondary, lw=1.2, ls=":")
        ax.legend(loc="upper right")
        ax.set_title(
            "Latency ceiling: s admissible where its curve lies above the measured L_fe + L_core\n"
            f"tethered link, 20 ms hold; dotted vertical: {DECEL:g} m/s². {SMOKE}",
            fontsize=8,
        )
    return fig


def measured_ceiling(steps: Path) -> tuple[dict[str, Any], dict[str, dict[str, float]], dict[str, Path]]:
    """Summary, measured values and results.yaml path per variant of the ceiling rerun on ``steps``."""
    doc = yaml.safe_load(steps.read_text(encoding="utf-8"))
    values = measured(doc)
    source = {"path": str(steps.relative_to(REPO_ROOT)), "sha256": sha256_file(steps), "run": doc["run"]}
    out: dict[str, Any] = {"status": SMOKE, "stand_ins": doc["stand_ins"], "measured_from": source}
    paths = {}
    for name, v in values.items():
        inp = inputs(v["L_fe"], v["L_core"]) | {"measured_from": source, "measured_variant": name}
        res = {k: x for k, x in compute(v["L_fe"], v["L_core"]).items() if not k.startswith("_")}
        paths[name] = write_results(inp, res)
        out[name] = {
            "L_fe_ms": round(v["L_fe"], 2),
            "L_core_ms": round(v["L_core"], 2),
            "sum_ms": round(v["L_fe"] + v["L_core"], 2),
            "rule_s": res["rule_s"],
            "max_decel_admissible": res["max_decel_admissible"],
            "ceiling": {
                k: {"budget_ms": r["budget_ms"], "admissible": r["admissible"], "registered": r["registered"]}
                for k, r in res["ceiling"].items()
            },
            "results": str(paths[name].relative_to(REPO_ROOT)),
        }
    return out, values, paths


def main_measured(steps: Path, run: str, no_mlflow: bool) -> None:
    """--steps: write the two variants, the summary, the figure and the run card; log to MLflow."""
    src = steps if steps.is_absolute() else REPO_ROOT / steps
    out, values, paths_yaml = measured_ceiling(src)
    text = yaml.safe_dump(out, sort_keys=False, width=110)
    print(text)
    figs = save_themed(
        measured_ceiling_figure, values, experiment=MEASURED_EXPERIMENT_DIR, run=run, name="latency_ceiling"
    )
    log("\n".join(str(x) for x in figs))
    summary = figs[0].parent / "ceiling_measured.yaml"
    summary.write_text(text, encoding="utf-8")
    results = {k: str(p.relative_to(REPO_ROOT)) for k, p in paths_yaml.items()}
    cfg = {"run_id": run, "paper": "A", "experiment": "E1", "work_package": "WP1",
           "step": "latency ceiling with measured L_fe and L_core", "measured_from": out["measured_from"],
           "values": values, "results": results}  # fmt: skip
    card = plain_run_card(cfg, engine="none (analytic)", task="time-scaling ceiling, measured latencies")
    card.write(figs[0].parent / "run_card.yaml")
    if no_mlflow:
        return
    from flybrain.provenance.run_card import mlflow_run

    client, run_id = mlflow_run(MEASURED_MLFLOW_EXPERIMENT, run, {**card.tags(), "smoke": "true"})
    for name in values:
        client.log_metric(run_id, f"{name}.L_fe_plus_L_core_ms", out[name]["sum_ms"])
        for row, r in out[name]["ceiling"].items():
            key = row.replace(" ", "_").replace(",", "").replace("/", "")
            client.log_metric(run_id, f"{name}.registered.{key}", float(r["registered"] or 0))
    for f in (summary, figs[0].parent / "run_card.yaml", *paths_yaml.values()):
        client.log_artifact(run_id, str(f), artifact_path="tables")
    log_figures(figs, run_id, client=client)
    client.set_terminated(run_id, status="FINISHED")
    log(f"MLflow run {run_id}")


def run_card(run: str, inp: dict, ident: str) -> RunCard:
    step = "time-scaling factor s (docs/05 1.2, 1.3)"
    cfg = {"run_id": run, "paper": "A", "experiment": "E1", "work_package": "WP1", "step": step,
           "inputs": inp, "results_id": ident}  # fmt: skip
    return plain_run_card(cfg, engine="none (analytic)", task="time-scaling factor s (analytic)", seed=SEED)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", help="run name (default: time-scaling[-measured]-<timestamp>)")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--steps", type=Path, help="run_time_scaling_steps results.yaml: measured L_fe, L_core")
    args = ap.parse_args()
    stamp = f"{_dt.datetime.now():%Y%m%dT%H%M%S}"
    if args.steps:
        main_measured(args.steps, args.run or f"time-scaling-measured-{stamp}", args.no_mlflow)
        return
    args.run = args.run or f"time-scaling-{stamp}"

    inp, res = inputs(), compute()
    public = {k: v for k, v in res.items() if not k.startswith("_")}
    path = write_results(inp, public)
    print(yaml.safe_dump(public, sort_keys=False, width=110))
    print(path)
    out = {"experiment": EXPERIMENT_DIR, "run": args.run}
    paths = save_themed(distributions_figure, res, name="distributions", **out)
    paths += save_themed(ceiling_figure, res, name="latency_ceiling", **out)
    print("\n".join(str(x) for x in paths))
    card = run_card(args.run, inp, path.parent.name)
    card.write(paths[0].parent / "run_card.yaml")
    if args.no_mlflow:
        return

    import mlflow

    from flybrain.provenance.run_card import log_run_card

    run_id = log_run_card(card, experiment_name=MLFLOW_EXPERIMENT)
    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    client.log_metric(run_id, "rule_s", public["rule_s"])
    for k, v in public["s_q"].items():
        client.log_metric(run_id, "s_q_" + k.replace("/", "").replace("|", "").replace(" ", "_"), v)
    client.set_tag(run_id, "results_id", path.parent.name)
    client.log_artifact(run_id, str(path), artifact_path="tables")
    log_figures(paths, run_id, client=client)
    print("mlflow run", run_id)


if __name__ == "__main__":
    main()
