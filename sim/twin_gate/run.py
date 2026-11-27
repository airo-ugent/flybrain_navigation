"""Twin-gate statistics on recorded episodes and the comparison of two episode sets; figures and MLflow.

    uv run --frozen --extra frontend python -m sim.twin_gate.run --a EP --b EP [--repeat EP]

``--a`` is the reference arm (the real recordings at D2), ``--b`` the simulated arm, ``--repeat`` a second
render of b's scene (the render-to-render distance reported beside, docs/04 1.10). Episodes are names under
data/derived/twin_episodes/. Outputs: data/derived/twin_gate/<hash>/ (per-episode samples, summary.csv,
gate.csv, manifest.yaml with source and file hashes and the thread cap), figures in
data/figures/wp2-twin-gate/<hash>/, MLflow experiment WP2-twin-gate with a run card.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

from flybrain.config import canonical_json, sha256_hex
from flybrain.connectome.sources import sha256_file
from flybrain.interfaces import input_map as im
from flybrain.provenance.run_card import (
    REPO_ROOT,
    default_tracking_uri,
    hardware,
    log,
    log_run_card,
    plain_run_card,
)
from flybrain.viz.figures import log_figures, new_figure, save_themed
from flybrain.viz.style import theme_context
from sim.twin_gate import gate, stats

EPISODES = REPO_ROOT / "data" / "derived" / "twin_episodes"
OUT_ROOT = REPO_ROOT / "data" / "derived" / "twin_gate"
INPUT_MAP = REPO_ROOT / "data" / "derived" / "input_map" / "68d9cf1e77830221"
EXPERIMENT, FIG_EXPERIMENT = "WP2-twin-gate", "wp2-twin-gate"
NOTE = (
    "stand-ins: all-visible body masks, zero arm pose, placeholder field set, "
    "walking speeds 0.8 to 1.5 m/s;\nthresholds only where docs/04 1.10 registers them"
)
UNITS = {
    "range": "m",
    "plane_nearest": "m",
    "reading": "m",
    "points": "returns per scan",
    "v_x": "m/s",
    "v_y": "m/s",
    "omega": "rad/s",
    "err_v_x": "m/s",
    "err_v_y": "m/s",
    "err_omega": "rad/s",
}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def quantiles(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ECDF as (values, probabilities) at 400 quantiles."""
    q = np.linspace(0, 1, 400)
    return np.quantile(np.asarray(x, dtype=np.float64).ravel(), q), q


def line_style(p, j: int) -> dict:
    """Arm j's line: a and b solid, the repeat render thinner and dashed."""
    return {"color": p.series[j], "lw": 2 if j < 2 else 1.2, "ls": "-" if j < 2 else "--"}


def sensor_figure(sensor: str, arms: dict[str, dict], rows: list[dict], *, theme: str):
    """One panel per statistic: ECDFs of each arm (band and spatial power: mean against band); the distance,
    threshold and verdict in the panel title."""
    tab = next(iter(arms.values()))[sensor]
    singles = [n for n in tab if gate.KIND[n] != "rel"]
    groups = [g for g in ("spatial_power", "band_power") if any(n.startswith(g) for n in tab)]
    n_pan = len(singles) + len(groups)
    cols = 3 if n_pan > 4 else 2
    by = {r["statistic"]: r for r in rows if r["sensor"] == sensor}
    with theme_context(theme) as p:
        fig = new_figure(theme, 4.0 * cols, 3.0 * -(-n_pan // cols) + 0.6)
        axs = np.atleast_1d(fig.subplots(-(-n_pan // cols), cols)).ravel()
        for ax, name in zip(axs, singles, strict=False):
            for j, (label, t) in enumerate(arms.items()):
                ax.plot(*quantiles(t[sensor][name]), label=label, **line_style(p, j))
            r = by[name]
            thr = (
                "no threshold" if r["threshold"] is None else f"≤ {r['threshold']:g}: {r['verdict'].upper()}"
            )
            ax.set_title(f"{name}\n{r['distance']} {r['value']:.3g} ({thr})", fontsize=9)
            ax.set_xlabel(UNITS.get(name, ""))
            ax.set_ylabel("cumulative share")
        for ax, g in zip(axs[len(singles) :], groups, strict=False):
            names = [n for n in tab if n.startswith(g)]
            for j, (label, t) in enumerate(arms.items()):
                means = [np.mean(t[sensor][n]) for n in names]
                ax.plot(range(len(names)), means, marker="o", label=label, **line_style(p, j))
            ax.set_yscale("log")
            ax.set_xticks(range(len(names)), [n.removeprefix(g + "_") for n in names], fontsize=8)
            thr = by[names[0]]["threshold"]
            vals = ", ".join(f"{by[n]['value']:.3g}" + (f" {by[n]['verdict']}" if thr else "") for n in names)
            ax.set_title(f"{g} (mean)\nrel. {vals}" + (f" (≤ {thr:g})" if thr else " (none set)"), fontsize=9)
        for ax in axs[n_pan:]:
            ax.set_visible(False)
        axs[0].legend(fontsize=8)
        fig.suptitle(f"Twin gate, {sensor}: reference a against simulated b\n{NOTE}", fontsize=9, color=p.ink)
    return fig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--repeat", nargs="*", default=[])
    args = ap.parse_args(argv)

    m = im.load(INPUT_MAP)
    sampler = m.sampler()
    names = list(dict.fromkeys(args.a + args.b + args.repeat))
    tables, files = {}, {}
    for e in names:
        log(f"statistics of {e}")
        tables[e], files[e] = stats.episode_stats(EPISODES / e, sampler)

    sources = {
        "episodes": files,
        "input_map": {"id": m.map_id, **m.hashes()},
        "sampler_W_sha256": sampler.sha256(),
    }
    config = {
        "run_id": "",
        "paper": "A",
        "experiment": EXPERIMENT,
        "a": args.a,
        "b": args.b,
        "repeat": args.repeat,
        "thresholds": gate.THRESHOLDS,
        "kinds": gate.KIND,
        "bands_hz": stats.BANDS_HZ,
        "spatial_cpc": stats.SPATIAL_CPC,
        "note": NOTE,
        "sources": sources,
    }
    config = json.loads(canonical_json(config))  # plain lists and dicts for YAML
    key = sha256_hex(canonical_json(config))[:16]
    config["run_id"] = f"twin-gate-{key}"
    out = OUT_ROOT / key
    if out.exists():
        log(f"{out} exists; it is not rewritten")
        return 0

    a = gate.pool([tables[e] for e in args.a])
    b = gate.pool([tables[e] for e in args.b])
    rows = gate.compare(a, b)
    if args.repeat:
        rep = gate.compare(b, gate.pool([tables[e] for e in args.repeat]))
        for r, rr in zip(rows, rep, strict=True):
            r["render_to_render"] = rr["value"]
    verdicts = gate.sensor_verdicts(rows)

    tmp = out.with_name(key + ".partial")
    tmp.mkdir(parents=True)
    for e in names:
        np.savez(
            tmp / f"stats_{e}.npz", **{f"{s}.{n}": x for s, t in tables[e].items() for n, x in t.items()}
        )
    write_csv(tmp / "summary.csv", [{"episode": e, **r} for e in names for r in stats.summary(tables[e])])
    write_csv(tmp / "gate.csv", rows)
    outputs = {f.name: sha256_file(f) for f in sorted(tmp.iterdir())}
    card = plain_run_card(config, engine="numpy", task="T1")
    # the w1 distances (scipy's wasserstein_distance reduces through BLAS) move in the last digits with
    # the thread count, so the manifest records the CPUs visible and the thread cap (polite_run sets it)
    cpus, threads = len(os.sched_getaffinity(0)), os.environ.get("OMP_NUM_THREADS")
    card.provenance.hardware = hardware(f"{cpus} CPUs visible, OMP_NUM_THREADS {threads}")
    manifest = {
        "built_by": "sim/twin_gate/run.py",
        "config": config,
        "sensor_verdicts": verdicts,
        "git_sha": card.provenance.git_sha,
        "git_dirty": card.provenance.git_dirty,
        "hardware": card.provenance.hardware,
        "files": outputs,
    }
    (tmp / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    tmp.rename(out)
    log(f"wrote {out}")

    run_id = log_run_card(card, experiment_name=EXPERIMENT)
    import mlflow

    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    for r in rows:
        client.log_metric(run_id, f"{r['sensor']}.{r['statistic']}.{r['distance']}", r["value"])
    for s, v in verdicts.items():
        client.log_param(run_id, f"verdict.{s}", v)
    for f in ("gate.csv", "summary.csv", "manifest.yaml"):
        client.log_artifact(run_id, str(out / f))
    arms = {f"a {'+'.join(args.a)}": a, f"b {'+'.join(args.b)}": b}
    if args.repeat:
        arms[f"repeat {'+'.join(args.repeat)}"] = gate.pool([tables[e] for e in args.repeat])
    paths = []
    for s in a:
        paths += save_themed(sensor_figure, s, arms, rows, experiment=FIG_EXPERIMENT, run=key, name=s)
    log_figures(paths, run_id)
    for r in rows:
        print(
            f"{r['sensor']:9s} {r['statistic']:26s} {r['distance']:9s} {r['value']:10.4g} "
            f"{r.get('render_to_render', float('nan')):10.4g} {r['verdict']}"
        )
    print(f"sensor verdicts {verdicts}; MLflow run {run_id}; {len(paths)} figure files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
