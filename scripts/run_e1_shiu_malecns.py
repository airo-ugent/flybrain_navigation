"""E1 male-CNS replication gate: Shiu et al. 2024's tested predictions on the male-cns v1.0 core, our engine.

PI decision 8 of 2026-10-12 (docs/decisions/pi-decisions-2026-10-12.md; a decision, not yet the OSF
registration, so every number here is a smoke until the registration note is filed): the predictions map
through ``flywireType`` and, where no male-cns neuron names the FlyWire type, the identical male-cns type
name (scripts/map_shiu_predictions_malecns.py --rule name-fallback; its key is the config's ``map_key``); the
0.8 bar is scored on the mapped set, the directional subset (expect up or down) reported beside it.

Protocol (Shiu's, as scripts/run_e1_shiu.py --predictions on FlyWire): each condition's activated sets get
independent Poisson kicks of ``w_syn x f_poi`` at the listed rate and no refractory period, nothing else is
driven (no background), every trial starts from rest and lasts ``t_run_ms``; a silenced set has its
outgoing synapses zeroed. Shiu's LIF constants, male-cns signs (docs/05 section 1.4 loader rule; male-cns has
no Shiu sign table), the core of docs/05 section 4.1. The drive form is the orchestrator's ruling of sprint
24 for the replication gate (the task runs use the registered Poisson background), flagged for the PI.

Engine: ``SyncFreeCSREngine`` on cuda with the deterministic uncompiled step (PI decision 3), dt 0.1 ms,
``batch`` trials per engine. The kicks are drawn per trial from the trial seed (``seed * 1000 + k``, as on
FlyWire), so a trial does not depend on the batch it ran in and the step is bit-identical at any batch shape:
a resumed run reruns only the missing trials. Every finished trial is written at once to
``<out>/trials/<condition>__trial<NNN>.npz`` (scripts/run_e1_shiu.py's format); results.yaml is rewritten
after each condition with the predictions whose conditions are complete (``--resume`` continues).
Scoring is flybrain.core.shiu_predictions, the rule of the FlyWire run.

    export PATH=$HOME/.local/bin:$PATH
    scripts/polite_run.sh -c 6 -m 48G -g 0 -t e1-shiu-malecns -- uv run --frozen --extra frontend python -I \\
        scripts/run_e1_shiu_malecns.py --config experiments/E1_engine_gate/shiu_malecns_gate.yaml

``--dry-run``: the first 3 mapped predictions, 1 trial each, batch 1 (give ``--out``).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import Field

from flybrain.config import RunConfig, ShiuPredictions
from flybrain.connectome.sources import sha256_file
from flybrain.core.engine import SpikeEvents
from flybrain.core.params import LIFParams, steps_for
from flybrain.core.shiu_predictions import reproduced_by_expect, score_predictions
from flybrain.provenance.run_card import REPO_ROOT, build_run_card, git_state, mlflow_run
from scripts import run_e1_shiu as e1

PREDICTIONS = REPO_ROOT / "experiments" / "E1_engine_gate" / "shiu_predictions.yaml"
MAP_ROOT = REPO_ROOT / "data" / "derived" / "shiu_malecns_map"
DERIVED = REPO_ROOT / "data" / "derived" / "E1_engine_gate"
STATUS = (
    "PI decision 8 of 2026-10-12 (mapping rule, bar on the mapped set) with the orchestrator's drive-form "
    "ruling (Shiu's drive, no background; for the PI): a decision, not yet the OSF registration. Every "
    "number is a smoke until the registration note is filed"
)
DRY_RUN_PREDICTIONS = 3


class ShiuMaleCNSGateConfig(RunConfig):
    """The male-CNS replication gate (docs/04 E1 "Male-CNS Shiu predictions", PI decision 8)."""

    dataset: Literal["male-cns_v1.0_core"] = "male-cns_v1.0_core"
    map_key: str = Field(pattern=r"^[0-9a-f]{16}$", description="shiu_malecns_map key (name-fallback rule)")
    t_run_ms: float = Field(gt=0, description="trial length in model ms (Shiu: 1000)")
    n_trials: int = Field(ge=1, description="trials per condition (docs/04: 30)")
    batch: int = Field(ge=1, description="trials per engine")
    max_spikes_per_trial: int = Field(
        ge=1, description="spike slots per step and trial (doubled on overflow)"
    )
    max_edges_per_trial: int = Field(ge=1, description="edge slots per step and trial (doubled on overflow)")
    fraction_min: float = Field(gt=0, le=1, description="the bar on the mapped set (docs/04: 0.8)")


# -- inputs ------------------------------------------------------------------------------------------------


def read_map(key: str, root: Path = MAP_ROOT) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """The map's predictions.csv and malecns_sets.csv, each checked against the map's manifest."""
    d = root / key
    man = yaml.safe_load((d / "manifest.yaml").read_text(encoding="utf-8"))
    if "side" not in man["rule"]:
        raise SystemExit(f"{d}: not a name-fallback map (no side rule, no malecns_sets.csv)")
    hashes = {}
    for name in ("predictions.csv", "malecns_sets.csv"):
        h = sha256_file(d / name)
        if h != man["outputs"][name]:
            raise SystemExit(f"{d / name}: SHA-256 {h} differs from its manifest")
        hashes[f"shiu_malecns_map/{key}/{name}"] = h
    return pd.read_csv(d / "predictions.csv"), pd.read_csv(d / "malecns_sets.csv"), hashes


def core_sets(members: pd.DataFrame, core_ids: np.ndarray) -> tuple[dict[str, e1.ResolvedSet], dict]:
    """Each set's male-cns members as core indices (``core_ids`` sorted); members outside the core are
    dropped and counted."""
    out, outside = {}, {}
    for name, d in members.groupby("set", sort=True):
        ids = np.unique(d["neuron_id"].to_numpy(np.int64))
        inside = np.isin(ids, core_ids)
        out[name] = e1.ResolvedSet(name, ids[inside].tolist(), np.searchsorted(core_ids, ids[inside]),
                                   ids[~inside].tolist())  # fmt: skip
        if (~inside).any():
            outside[name] = int((~inside).sum())
    return out, outside


def runnable(doc: ShiuPredictions, mapped: set[str], sets: dict[str, e1.ResolvedSet]) -> list:
    """Predictions fully mapped whose every set has at least one core neuron."""
    conds = {c.name: c for c in doc.conditions}
    keep = []
    for q in doc.predictions:
        used = {q.readout, q.base_readout}
        for c in (conds[q.condition], conds[q.baseline]):
            used |= {*c.stimulate, *c.silence}
        if q.id in mapped and all(s in sets and sets[s].index.size for s in used):
            keep.append(q)
    return keep


def condition_order(preds: list, conditions: list) -> list:
    """The conditions in the order the predictions first use them, so predictions complete early."""
    by = {c.name: c for c in conditions}
    names = dict.fromkeys(n for q in preds for n in (q.condition, q.baseline))
    return [by[n] for n in names]


# -- the engine --------------------------------------------------------------------------------------------


def trial_kicks(idx: np.ndarray, rate_hz: np.ndarray, n_steps: int, dt_ms: float, seed: int) -> tuple:
    """(step, neuron) of Poisson kicks on ``idx`` at ``rate_hz`` (per neuron) for one trial, from the trial
    seed only: the same draws for the same activated set, whatever the batch (common random numbers)."""
    rng = np.random.default_rng((seed, 24))
    s, j = np.nonzero(rng.random((n_steps, idx.size)) < rate_hz * dt_ms / 1000.0)
    return s.astype(np.int64), idx[j].astype(np.int64)


def run_batch(
    w, stim_idx, stim_hz, seeds: list[int], cfg: ShiuMaleCNSGateConfig, cap: int, device: str = "cuda"
) -> dict[str, Any]:
    """One engine of len(seeds) trials from rest: counts (B, n), wall times, peak GPU memory."""
    import torch

    from flybrain.core.torch_csr import SyncFreeCSREngine

    b, n_steps = len(seeds), steps_for(cfg.t_run_ms, cfg.dt)
    t0 = time.perf_counter()
    gpu = device == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    eng = SyncFreeCSREngine(
        w, LIFParams(), dt_ms=cfg.dt, batch=b, seed=seeds[0], device=device, cuda_graph=gpu,
        compile_step=False, deterministic=cfg.step == "deterministic",
        max_spikes=cfg.max_spikes_per_trial * b * cap, max_edges=cfg.max_edges_per_trial * b * cap,
        refractory_free=stim_idx,  # Shiu's Poisson targets have no refractory period (model.py line 92)
    )  # fmt: skip
    trial, step, neuron = [], [], []
    for t, seed in enumerate(seeds):
        s, j = trial_kicks(stim_idx, stim_hz, n_steps, cfg.dt, seed)
        trial.append(np.full(s.size, t, dtype=np.int64))
        step.append(s)
        neuron.append(j)
    eng.set_input(
        input_spikes=SpikeEvents(np.concatenate(trial), np.concatenate(neuron), np.concatenate(step))
    )
    build_s = time.perf_counter() - t0
    eng.step(n_steps)
    counts = eng.spike_counts().astype(np.int32)
    out = {"counts": counts, "build_s": build_s, "run_s": eng.wall_s, "qrtf": eng.qrtf(),
           "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if gpu else 0.0}  # fmt: skip
    del eng
    if gpu:
        torch.cuda.empty_cache()
    return out


def run_condition(
    cond, w_cond, sets, cfg, out: Path, trials: int, cap: list[int], device: str = "cuda"
) -> tuple[np.ndarray, list]:
    """Every trial of one condition: read from disk where present, the rest run in batches of ``cfg.batch``
    and saved one file per trial. ``cap`` (one-element list) is the capacity factor, doubled on overflow
    and kept for later conditions. Returns (trials, n) counts and the batch timings."""
    rate = e1.poisson_rates(w_cond.shape[0], cond, sets)
    stim_idx = np.flatnonzero(rate)
    counts: dict[int, np.ndarray] = {}
    todo = []
    for k in range(trials):
        path, seed = e1.trial_file(out, cond.name, k), cfg.seed * 1000 + k
        if path.exists():
            res = e1.load_trial(path)
            want = (cond.name, k, seed, cfg.t_run_ms)
            if (res["condition"], res["trial"], res["seed"], res["t_run_ms"]) != want:
                raise ValueError(f"{path}: holds another trial than {cond.name} trial {k} seed {seed}")
            counts[k] = res["counts"]
        else:
            todo.append((k, seed))
    timings = []
    for i in range(0, len(todo), cfg.batch):
        part = todo[i : i + cfg.batch]
        while True:
            try:
                res = run_batch(w_cond, stim_idx, rate[stim_idx], [s for _, s in part], cfg, cap[0], device)
                break
            except RuntimeError as exc:
                if "capacity exceeded" not in str(exc):
                    raise
                cap[0] *= 2
                print(f"{cond.name}: {exc}; capacity factor now {cap[0]}, batch rerun", flush=True)
        for row, (k, seed) in enumerate(part):
            counts[k] = res["counts"][row]
            e1.save_trial(e1.trial_file(out, cond.name, k), {"condition": cond.name, "trial": k, "seed": seed,
                          "counts": counts[k], "qrtf": res["qrtf"], "build_s": res["build_s"] / len(part),
                          "run_s": res["run_s"] / len(part)}, cfg.t_run_ms)  # fmt: skip
        timings.append({"condition": cond.name, "trials": len(part), "build_s": res["build_s"],
                        "run_s": res["run_s"], "peak_gb": res["peak_gb"], "cap": cap[0]})  # fmt: skip
        print(
            f"{cond.name}: {len(part)} trials in {res['build_s'] + res['run_s']:.1f} s "
            f"(run {res['run_s']:.1f} s, peak {res['peak_gb']:.2f} GB, cap x{cap[0]})",
            flush=True,
        )
    return np.stack([counts[k] for k in range(trials)]), timings


# -- scoring -----------------------------------------------------------------------------------------------


def score(
    preds: list, per: dict, alpha: float, n_total: int, n_mapped: int, fraction_min: float, complete: bool
):
    """Rows (flybrain.core.shiu_predictions) of the predictions whose two conditions are done, and the gate
    summary: the fraction on the mapped set against the bar, the directional subset beside it, and the
    fraction over all predictions with the unmapped counted as not reproduced (information)."""
    done = [q for q in preds if (q.condition, q.readout) in per and (q.baseline, q.base_readout) in per]
    rows = score_predictions(done, per, alpha)
    for r in rows:
        r.pop("note", None)
    n_rep = sum(r["reproduced"] for r in rows)
    frac = n_rep / len(rows) if rows else None
    verdict = ("pass" if frac >= fraction_min else "fail") if complete else "partial: no gate verdict"
    return rows, {
        "predictions_total": n_total,
        "predictions_mapped": n_mapped,
        "predictions_runnable": len(preds),
        "predictions_scored": len(rows),
        "reproduced": n_rep,
        "fraction_reproduced_mapped": frac,
        "gate_min": fraction_min,
        "verdict": verdict,
        "reproduced_by_expect": reproduced_by_expect(rows),
        "fraction_over_all_164_unmapped_not_reproduced": n_rep / n_total if complete else None,
        "fraction_agree_with_shiu_v630_calls": (
            sum(r["agrees_with_shiu_model"] for r in rows) / len(rows) if rows else None
        ),
    }


def write_results(out: Path, results: dict, rows: list, figure: bool) -> None:
    """results.yaml (atomic) and, when ``figure``, the predictions_reproduced figure (light and dark)."""
    if figure and any(r["call"] is not None for r in rows):
        from flybrain.viz.figures import save_themed

        s = results["summary"]
        split = ", ".join(f"{k} {v['reproduced']}/{v['n']}" for k, v in s["reproduced_by_expect"].items())
        frac = s["fraction_reproduced_mapped"]
        title = (
            f"Shiu predictions on the male-cns v1.0 core (map {results['map_key']}), "
            f"{results['trials']} trials, deterministic GPU step, dt {results['dt_ms']} ms\n"
            f"{s['reproduced']} of {s['predictions_scored']} scored reproduced ({frac:.2f}); "
            f"bar {s['gate_min']} on the mapped set: {s['verdict']}\n{split}\n"
            "PI decision 8, not yet registered: a smoke until the registration note is filed"
        )
        figs = save_themed(
            e1.prediction_figure, rows, title=title, experiment=e1.VIZ_EXPERIMENT, run=out.name,
            name="predictions_reproduced",
        )  # fmt: skip
        results["figures"] = [
            str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p) for p in figs
        ]
    tmp = out / "results.partial.yaml"
    e1.dump_yaml({**results, "rows": rows}, tmp)
    tmp.replace(out / "results.yaml")


# -- main --------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="output directory (default data/derived/...)")
    ap.add_argument("--resume", action="store_true", help="continue in the existing output directory")
    ap.add_argument("--dry-run", action="store_true", help="the first 3 mapped predictions, 1 trial, batch 1")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="cpu: with --dry-run only")
    args = ap.parse_args(argv)
    if args.device == "cpu" and not args.dry_run:
        ap.error("--device cpu is for a dry run only (the gate runs on the GPU step)")
    cfg = ShiuMaleCNSGateConfig.from_yaml(args.config)
    if args.dry_run:
        if args.out is None:
            ap.error("--dry-run needs --out (it is not a gate run)")
        cfg = ShiuMaleCNSGateConfig.model_validate({**cfg.model_dump(), "n_trials": 1, "batch": 1})
    out = args.out or DERIVED / f"{cfg.run_id}_{cfg.config_hash()[:16]}"
    if out.exists() and not args.resume:
        raise SystemExit(f"{out} exists: pass --resume to continue it (nothing is overwritten)")
    out.mkdir(parents=True, exist_ok=True)

    from flybrain.connectome.malecns import load_malecns
    from flybrain.core.operating_point import connectome_weights, core_neurons

    t0 = time.perf_counter()
    doc = ShiuPredictions.from_yaml(PREDICTIONS)
    map_preds, members, map_hashes = read_map(cfg.map_key)
    graph = load_malecns()
    core = core_neurons(graph)
    core_ids = core["neuron_id"].to_numpy(np.int64)
    if not (np.diff(core_ids) > 0).all():
        raise ValueError("core neuron ids are not sorted")
    w = connectome_weights(graph, core)
    sets, outside = core_sets(members, core_ids)
    mapped = set(map_preds.loc[map_preds["fully_mapped"], "id"])
    preds = runnable(doc, mapped, sets)
    if args.dry_run:
        preds = preds[:DRY_RUN_PREDICTIONS]
    conds = condition_order(preds, doc.conditions)
    n = w.shape[0]
    print(f"male-cns core {n:,} neurons, {w.nnz:,} edges; {len(mapped)} mapped, {len(preds)} runnable "
          f"predictions, {len(conds)} conditions x {cfg.n_trials} trials, batch {cfg.batch}; "
          f"{time.perf_counter() - t0:.0f} s; output {out}", flush=True)  # fmt: skip

    card = build_run_card(cfg)
    card_path = out / "run_card.yaml"
    if card_path.exists():
        card_path = out / f"run_card_resume_{time.strftime('%Y%m%dT%H%M%S')}.yaml"
    card.write(card_path)
    sha, dirty = git_state()
    manifest = {
        "status": STATUS,
        "config_hash": cfg.config_hash(),
        "inputs": {
            str(PREDICTIONS.relative_to(REPO_ROOT)): sha256_file(PREDICTIONS),
            **map_hashes,
            **{f"male-cns/{k}": v for k, v in graph.sources.items()},
        },
        "graph_content_hash": graph.content_hash(),
        "core_neurons": int(n),
        "core_edges": int(w.nnz),
        "git": {"git_sha": sha, "git_dirty": dirty},
    }
    man_path = out / "manifest.yaml"
    if man_path.exists():
        old = yaml.safe_load(man_path.read_text(encoding="utf-8"))
        if old["inputs"] != manifest["inputs"] or old["config_hash"] != manifest["config_hash"]:
            raise SystemExit(f"{man_path}: inputs or config differ from this run; not resuming")
    else:
        e1.dump_yaml(manifest, man_path)
    tags = {**card.tags(), "mode": "malecns-gate", "dry_run": str(args.dry_run)}
    tracker = e1.Tracker(mlflow_run("E1-dryrun" if args.dry_run else "E1", out.name, tags)[1])
    tracker.artifact(card_path)

    readouts: dict[str, set[str]] = {c.name: set() for c in conds}
    for q in preds:
        readouts[q.condition].add(q.readout)
        readouts[q.baseline].add(q.base_readout)
    results: dict[str, Any] = {
        "status": STATUS,
        "drive_form": "Shiu's (activated sets Poisson-driven, refractory-free, no background, from rest); "
        "orchestrator's ruling of sprint 24 for the replication gate, flagged for the PI",
        "mapping_rule": "PI decision 8: flywireType, else the identical male-cns type name; "
        "side rule [design]",
        "map_key": cfg.map_key,
        "config": str(args.config),
        "config_hash": cfg.config_hash(),
        "mlflow_run_id": tracker.run_id,
        "graph_content_hash": manifest["graph_content_hash"],
        "signs": "male-cns loader (docs/05 section 1.4); no Shiu sign table exists for male-cns",
        "engine": f"SyncFreeCSREngine, {args.device}, {cfg.step}",
        "dt_ms": cfg.dt,
        "t_run_ms": cfg.t_run_ms,
        "trials": cfg.n_trials,
        "batch": cfg.batch,
        "set_members_outside_core": outside,
        "set_sizes": {k: len(v.ids) for k, v in sets.items()},
        "not_runnable": sorted(mapped - {q.id for q in preds}) if not args.dry_run else [],
    }
    per: dict[tuple[str, str], np.ndarray] = {}
    timings: list[dict] = []
    cap = [1]
    status_end = "FAILED"
    try:
        t_all = time.perf_counter()
        for i, c in enumerate(conds, 1):
            silence = np.concatenate([sets[s].index for s in c.silence]) if c.silence else None
            counts, tm = run_condition(
                c, e1.silenced(w, silence), sets, cfg, out, cfg.n_trials, cap, args.device
            )
            timings += tm
            for r in readouts[c.name]:
                per[(c.name, r)] = e1.readout_trial_rates(counts, sets[r].index, cfg.t_run_ms)
            complete = i == len(conds) and not args.dry_run and cfg.n_trials >= 30
            rows, summary = score(preds, per, doc.scoring.alpha, len(doc.predictions), len(mapped),
                                  cfg.fraction_min, complete)  # fmt: skip
            run_trials = sum(t["trials"] for t in timings)
            gpu_s = sum(t["build_s"] + t["run_s"] for t in timings)
            results |= {
                "conditions_done": i,
                "conditions_total": len(conds),
                "summary": summary,
                "cost": {
                    "trials_run_here": run_trials,
                    "engine_s": gpu_s,
                    "engine_s_per_trial": gpu_s / run_trials if run_trials else None,
                    "wall_s": time.perf_counter() - t_all,
                    "peak_gpu_gb": max((t["peak_gb"] for t in timings), default=None),
                    "capacity_factor": cap[0],
                },
            }
            write_results(out, results, rows, figure=i == len(conds) or i % 20 == 0)
            print(f"[{i}/{len(conds)}] {c.name}: {summary['reproduced']} of {summary['predictions_scored']} "
                  f"scored reproduced", flush=True)  # fmt: skip
            tracker.metric("conditions_done", i, step=i)
        s = results["summary"]
        tracker.artifact(out / "results.yaml")
        tracker.metric("fraction_reproduced_mapped", s["fraction_reproduced_mapped"])
        d = s["reproduced_by_expect"]["directional"]
        if d["n"]:
            tracker.metric("fraction_reproduced_directional", d["fraction"])
        tracker.tag("verdict", s["verdict"])
        print(
            f"{s['reproduced']} of {s['predictions_scored']} reproduced "
            f"({s['fraction_reproduced_mapped']}); {s['verdict']}; {s['reproduced_by_expect']}",
            flush=True,
        )
        status_end = "FINISHED"
    finally:
        tracker.end(status_end)
    return 0


if __name__ == "__main__":
    sys.exit(main())
