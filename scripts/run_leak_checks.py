"""Leak checks of docs/04 1.9 item 7 on the sprint 8 GPU pilot: a smoke of the D2 shape on simulated replay.

    export PATH=$HOME/.local/bin:$PATH
    scripts/polite_run.sh -c 4 -m 16G -g 0 -t leak-t44 -- uv run --frozen --extra frontend python -I \\
        scripts/run_leak_checks.py --config experiments/E3_openloop/leak_checks.yaml

T4.4 DN states of every pilot instance per scene block, on the pilot's engine, seeds and g_fe, batched with
the nominal stream (common random numbers; the nominal row is compared with the stored one at rate level);
then (a) the refit R² on e_perp under T4.4, (b) goal decoding from the stored nominal states against the
confirmatory rung medians, with the extended basis as the second round, (c) I - I_ego from the stored
nominal and ego states, with the teacher noise ceiling and the R² of e on goal features (analysis/
leak_checks.py). Outputs: data/derived/leak_checks/<hash>/, data/figures/D2_pilot/<run>/, MLflow "D2-pilot".

On a pilot without ego streams (ego: []) (c) is not formed and the uncorrected I is reported instead;
grey_condition null skips (a) and the grey states; device overrides the pilot's for the grey states (grey
files already in the output directory are reused); figures names the figure folder. --root (default data/)
moves the outputs and figures, for a reproduction into scratch (MLflow follows MLFLOW_TRACKING_URI).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from analysis import leak_checks as lc
from flybrain.config import RunConfig, canonical_json
from flybrain.connectome.malecns import load_malecns
from flybrain.connectome.sources import sha256_file
from flybrain.core.operating_point import core_neurons, instance_weights
from flybrain.core.parity import rate_parity
from flybrain.interfaces import input_map as im
from flybrain.openloop import cache, figures, states
from flybrain.openloop.blocks import episode_blocks
from flybrain.openloop.conditions import CACHE_ROOT
from flybrain.provenance.run_card import REPO_ROOT, build_run_card, log, mlflow_run
from flybrain.readout.ridge import information_retained
from flybrain.viz.figures import log_figures, ref_line, save_themed
from flybrain.viz.style import palette
from scripts import run_openloop_pilot as pilot

DERIVED = REPO_ROOT / "data" / "derived" / "leak_checks"
FIG_EXPERIMENT, MLFLOW_EXPERIMENT = "D2_pilot", "D2-pilot"
SMOKE = "a smoke of the D2 shape on simulated replay only (no real pilot session exists), not a result"
CONFIRMATORY = ("N1", "N3c")  # N1 and the type-level rung (N3c stand-in), docs/04 H1
RUNGS = ("N5", "N1", "N3c")
CONDS = ("nominal", "T4.1")


class LeakConfig(RunConfig):
    """experiments/E3_openloop/leak_checks.yaml."""

    pilot: str
    grey_condition: str | None  # None: (a) not run, no grey states
    delta: float
    device: str | None = None  # grey states; None: the pilot's device
    figures: str | None = None  # figure folder under data/figures; None: D2_pilot


def pilot_notes(name: str) -> list[str]:
    """The Delta qualifier and the pilot stand-in for the pilot directory name (the sprint 11 wording kept
    verbatim for the sprint 8 pilot)."""
    if name == "5a875502d72c72ad":
        return ["(the sprint 11 SESOI output is 0.01, the floor binds)",
                "the 16-room batch 20261009T083448Z and the sprint 8 GPU pilot 5a875502d72c72ad as the pilot "
                "material and results"]  # fmt: skip
    return [
        "(a stand-in; the D2 stats output is not fed back)",
        f"the 16-room batch 20261009T083448Z and the pilot {name} as the pilot material and results",
    ]


def stored(pdir: Path, pman: dict, n: str, block: str) -> dict:
    """A pilot state file, checked against the pilot manifest."""
    rel = f"states/{n}/{block}.npz"
    if sha256_file(pdir / rel) != pman["outputs"][rel]:
        raise SystemExit(f"{rel}: SHA-256 differs from the pilot manifest")
    with np.load(pdir / rel) as f:
        return {k: f[k] for k in ("features", "dn_neuron_hz")}


def cache_dir(map_id: str, episode: str, condition: str) -> Path:
    """The front-end cache of one episode and condition (the pilot's rule, flybrain.openloop.conditions)."""
    return CACHE_ROOT / map_id / episode / condition


def grey_states(pcfg, m, eps: list[Path], names, g_fe: float, grey: dict, out: Path, device: str) -> dict:
    """[nominal, grey] DN states per instance and block on the pilot's engine (reused if present)."""
    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd

    op = im.VpnCurrentOperator.from_map(m, FlyvisFrontEnd.load().cell_types)
    vpn_sha = hashlib.sha256(op.vpn_ids.astype("<i8").tobytes()).hexdigest()
    cur = []
    for d in eps:
        held = []
        for path in (cache_dir(m.map_id, d.name, "nominal"), grey[d.name]):
            c, doc = cache.read(path, mmap=True)
            if doc["vpn_ids_sha256"] != vpn_sha:
                raise SystemExit(f"{path}: VPN order differs from the operator's")
            held.append(states.held(c["currents"], c["grey_current"]))
        cur.append(np.stack(held))
    core = core_neurons(load_malecns(variant=pcfg.weights_variant))
    ids = pd.Index(core["neuron_id"])
    vpn_idx, dn_idx = ids.get_indexer(op.vpn_ids), ids.get_indexer(m.table("dn_pool")["neuron_id"])
    recs = {}
    for p in pcfg.instances:
        t0 = time.perf_counter()
        w, _ = instance_weights(REPO_ROOT / p, core)
        n = names[p]
        recs[n] = [
            pilot.collect(out / "states_grey" / n / f"{d.name}.npz", w, c, vpn_idx, dn_idx, g_fe, pcfg,
                    pcfg.seed + i, device)
            for i, (d, c) in enumerate(zip(eps, cur, strict=True))
        ]  # fmt: skip
        log(f"{n}: grey states {time.perf_counter() - t0:.0f} s; block 0 DN {recs[n][0]['dn_rate_hz']} Hz")
    return recs


def instance_checks(pdir, pman, n, eps, rows, grey_recs, ep, phi, d, blocks) -> dict:
    """(a), (b) both rounds and (c) for one instance; rate parity of the recollected nominal row. (a) only
    with grey states, (c) only when the pilot stored the ego streams."""
    ego = all(f"ego/{c}" in rows[0] for c in CONDS)
    pos = {k: rows[0].index(k) for k in (*CONDS, *(f"ego/{c}" for c in CONDS if ego))}
    recs = [stored(pdir, pman, n, b.name) for b in eps]

    def x(key):
        return np.concatenate([r["features"][pos[key]] for r in recs]).astype(np.float64)

    out = {}
    if grey_recs:
        grey = np.concatenate([g["features"][1] for g in grey_recs]).astype(np.float64)
        out["a_r2_grey"] = information_retained(grey, ep, blocks)
    xn = x("nominal")
    out |= {"b_goal_r2": lc.goal_r2(xn, phi, d, blocks, extended=False),
            "b_goal_r2_extended": lc.goal_r2(xn, phi, d, blocks, extended=True),
            "I": {c: information_retained(x(c), ep, blocks) for c in CONDS}}  # fmt: skip
    if ego:
        out["I_ego"] = {c: information_retained(x(f"ego/{c}"), ep, blocks) for c in CONDS}
        out["I_minus_I_ego"] = {c: out["I"][c] - out["I_ego"][c] for c in CONDS}
    if grey_recs:
        par = rate_parity(np.concatenate([r["dn_neuron_hz"][0] for r in recs]),
                          np.concatenate([g["dn_neuron_hz"][0] for g in grey_recs]))  # fmt: skip
        out |= {
            "dn_rate_hz": {
                "nominal": float(np.mean([g["dn_rate_hz"][0] for g in grey_recs])),
                "grey": float(np.mean([g["dn_rate_hz"][1] for g in grey_recs])),
            },
            "nominal_rate_parity": {k: float(v) for k, v in vars(par).items()} | {"passed": par.passed},
        }
    return out


def decide(per: dict, delta: float) -> dict:
    """The three verdicts from the per-instance numbers (connectome against the rung instances)."""

    def rungs(key, which):
        return {r: np.array([v[key] for k, v in per.items() if k.startswith(f"{r}-")]) for r in which}

    def medians(key):
        return {r: float(np.median(v)) for r, v in rungs(key, CONFIRMATORY).items()}

    s0 = per["connectome"]
    present = tuple(r for r in RUNGS if any(k.startswith(f"{r}-") for k in per))
    first = lc.goal_leak(s0["b_goal_r2"], rungs("b_goal_r2", CONFIRMATORY), delta)
    second = lc.goal_leak(s0["b_goal_r2_extended"], rungs("b_goal_r2_extended", CONFIRMATORY), delta)
    a = (
        lc.pipeline_check(s0["a_r2_grey"], rungs("a_r2_grey", present))
        if "a_r2_grey" in s0
        else {"run": False, "why": "grey_condition null in the config: no grey states, (a) not run"}
    )
    c = ({"statistic": "I - I_ego per instance and condition is the H1 statistic; the uncorrected I is a "
          "secondary", "I_minus_I_ego": {k: dict(v["I_minus_I_ego"]) for k, v in per.items()}}
         if "I_minus_I_ego" in s0 else
         {"run": False, "why": "the pilot stored no ego streams (ego: []), so I_ego and I - I_ego cannot be "
          "formed; the uncorrected I per instance (a secondary) is in per_instance"})  # fmt: skip
    return {
        "a_pipeline": a,
        "b_goal_leak": {"delta": delta, "connectome": s0["b_goal_r2"],
                        "connectome_extended": s0["b_goal_r2_extended"],
                        "rung_medians": medians("b_goal_r2"),
                        "rung_medians_extended": medians("b_goal_r2_extended"),
                        "first_round_fails": first, "second_round_fails": second,
                        "verdicts": lc.goal_verdicts(first, second)},
        "c_ego": c,
    }  # fmt: skip


def figure_set(per: dict, decision: dict, run: str, client, run_id: str, folder: str, root: Path) -> None:
    """(a) R² under T4.4 with the 0.01 line; (b) goal R² in both rounds; (c) I - I_ego and I, or the
    uncorrected I when the pilot has no ego streams."""

    def with_line(info, labels, note, ylabel, title, line, *, theme):
        fig = figures.information(info, labels, note, ylabel, title, "", theme=theme)
        if line is not None:
            ref_line(fig.axes[0], line[0], palette(theme), line[1], "y")
        return fig

    def save(info, labels, note, ylabel, title, line, name):
        log_figures(save_themed(with_line, info, labels, note, ylabel, title, line, experiment=folder,
                                run=run, name=name, root=root), run_id, client=client)  # fmt: skip

    a, b = decision["a_pipeline"], decision["b_goal_leak"]
    k = max(sum(n.startswith(f"{r}-") for n in per) for r in RUNGS)
    verdicts = "; ".join(f"{r}: {v.split(' (')[0]}" for r, v in b["verdicts"].items())
    if "verdict" in a:
        med = ", ".join(f"{r} {v:.3f}" for r, v in a["rung_medians"].items())
        save({n: {"T4.4": v["a_r2_grey"]} for n, v in per.items()}, ["T4.4"],
             f"{SMOKE}\n(a) {a['verdict']}; K = {k} per rung, rung medians {med}",
             "refit DN-pool R² on e⊥ (all cameras grey)", "Leak check (a): pipeline under T4.4",
             (lc.PIPELINE_MAX, "0.01"), "leak_a_pipeline")  # fmt: skip
    save({n: {"f_c": v["b_goal_r2"], "f_c + basis": v["b_goal_r2_extended"]} for n, v in per.items()},
         ["f_c", "f_c + basis"], f"{SMOKE}\n(b) Δ {b['delta']} (stand-in); {verdicts}",
         "R² of the goal features decoded from nominal DN states", "Leak check (b): goal decoding",
         None, "leak_b_goal")  # fmt: skip
    if "I_minus_I_ego" in per["connectome"]:
        labels = ["I − I_ego nominal", "I − I_ego T4.1", "I nominal (secondary)"]
        save({n: dict(zip(labels, (v["I_minus_I_ego"]["nominal"], v["I_minus_I_ego"]["T4.1"],
                                   v["I"]["nominal"]), strict=True)) for n, v in per.items()},
             labels, f"{SMOKE}\n(c) the H1 statistic is I − I_ego per instance", "R² on e⊥",
             "Leak check (c): ego-motion correction", None, "leak_c_ego")  # fmt: skip
    else:
        labels = ["I nominal", "I T4.1"]
        save({n: {f"I {c}": v["I"][c] for c in CONDS} for n, v in per.items()}, labels,
             f"{SMOKE}\n(c) not formed: no ego streams in the pilot; uncorrected I (a secondary), K = {k}",
             "R² on e⊥", "Leak check (c) not supported: uncorrected I", None,
             "leak_c_uncorrected_I")  # fmt: skip


def checks(cfg: LeakConfig, pcfg, pres: dict, pman: dict, m, names, grey, out, run, client, run_id,
           root: Path) -> dict:  # fmt: skip
    """Labels and e_perp as in the pilot, grey states, the checks per instance, verdicts and figures."""
    pdir, timing = REPO_ROOT / cfg.pilot, {}
    eps = [REPO_ROOT / p for p in pcfg.episodes]
    zs = [pilot.streams(d) for d in eps]
    labs, _, near, ceiling, ceiling_ep = pilot.teacher_labels(eps, zs, pcfg, timing)
    n_t = [len(z["t"]) for z in zs]
    blocks = episode_blocks(n_t)
    ep, _, _, teacher = pilot.perpendicular_error(labs, np.concatenate(near), blocks)
    e, phi, d = (np.concatenate([lb[k] for lb in labs]) for k in ("e", "phi_c", "d_c"))
    teacher |= {"noise_ceiling_r2_e": ceiling.tolist(), "noise_ceiling_r2_e_lowest_episode":
                np.nanmin(ceiling_ep, 0).tolist(),
                "r2_e_on_f_extended": lc.e_on_goal_r2(e, phi, d, blocks, extended=True).tolist()}  # fmt: skip
    log(f"teacher: {teacher}")

    if grey:
        t0 = time.perf_counter()
        recs = grey_states(pcfg, m, eps, names, pres["g_fe"]["g_fe"], grey, out, cfg.device or pcfg.device)
        timing["grey_states"] = time.perf_counter() - t0
    else:
        recs = {n: [] for n in names.values()}
    rows = [pres["streams"][b.name] for b in eps]
    if any(r != rows[0] for r in rows):
        raise SystemExit("pilot blocks differ in their stream order")
    per = {}
    for n, g in recs.items():
        t0 = time.perf_counter()
        per[n] = instance_checks(pdir, pman, n, eps, rows, g, ep, phi, d, blocks)
        timing[f"checks_{n}"] = time.perf_counter() - t0
        log(f"{n}: {per[n]}")
    decision = decide(per, cfg.delta)
    stat = "I_minus_I_ego" if pres["I_minus_I_ego"] else "I"  # the pilot's stored value to reproduce
    stored_i = pres["I_minus_I_ego"] or pres["information_retained"]
    repro = max(abs(per[n][stat][c] - stored_i[n][c]) for n in per for c in CONDS)
    figure_set(per, decision, run, client, run_id, cfg.figures or FIG_EXPERIMENT, root / "figures")
    for n, v in per.items():
        for k in ("a_r2_grey", "b_goal_r2", "b_goal_r2_extended"):
            if k in v:
                client.log_metric(run_id, f"{k}.{n}", v[k])
        for c in CONDS:
            client.log_metric(run_id, f"{stat}.{n}.{c}", v[stat][c])
    if "passed" in decision["a_pipeline"]:
        client.log_metric(run_id, "a_passed", float(decision["a_pipeline"]["passed"]))
    return {"checks": decision, "per_instance": per, "teacher": teacher,
            f"{stat}_max_abs_diff_from_pilot": repro, "stage_wall_s": timing}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "experiments/E3_openloop/leak_checks.yaml")
    ap.add_argument("--root", type=Path, default=REPO_ROOT / "data", help="derived/ and figures/ go under it")
    args = ap.parse_args(argv)
    cfg = LeakConfig.from_yaml(args.config)
    pdir = REPO_ROOT / cfg.pilot
    pcfg = pilot.PilotConfig.model_validate(yaml.safe_load((pdir / "run_card.yaml").read_text())["config"])
    pres = yaml.safe_load((pdir / "results.yaml").read_text())
    pman = yaml.safe_load((pdir / "manifest.yaml").read_text())
    m = im.load(REPO_ROOT / pcfg.input_map, expect_anatomy=pcfg.input_map_anatomy,
                expect_calibration=pcfg.input_map_calibration)  # fmt: skip
    docs = {p: yaml.safe_load((REPO_ROOT / p / "manifest.yaml").read_text()) for p in pcfg.instances}
    names = pilot.roles(docs, pcfg.subject)
    eps = [Path(p).name for p in pcfg.episodes]
    grey = {e: cache_dir(m.map_id, e, cfg.grey_condition) for e in eps if cfg.grey_condition}
    sources = {
        "pilot": {"path": cfg.pilot, "manifest_sha256": sha256_file(pdir / "manifest.yaml"),
                  "results_sha256": sha256_file(pdir / "results.yaml")},
        "grey_cache_manifests": {k: sha256_file(v / "manifest.yaml") for k, v in grey.items()},
        "labels": pman["labels"],
    }  # fmt: skip
    card = build_run_card(cfg)
    h = hashlib.sha256(canonical_json({"config": cfg.model_dump(mode="json", exclude_none=True),
                                       "sources": sources}).encode()).hexdigest()[:16]  # fmt: skip
    run, out = f"{cfg.run_id}-{h}", args.root / DERIVED.relative_to(REPO_ROOT / "data") / h
    out.mkdir(parents=True, exist_ok=True)
    git = {"git_sha": card.provenance.git_sha, "git_dirty": card.provenance.git_dirty}
    manifest = {"config": str(args.config), "config_hash": card.provenance.config_hash, "git": git,
                "sources": sources}  # fmt: skip
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    card.write(out / "run_card.yaml")
    tags = {**card.tags(), "smoke": "true", "device": pcfg.device}
    client, run_id = mlflow_run(MLFLOW_EXPERIMENT, run, tags)
    for f in (out / "run_card.yaml", args.config):
        client.log_artifact(run_id, str(f))
    log(f"run {run}: {out}; MLflow run {run_id}")
    try:
        results = checks(cfg, pcfg, pres, pman, m, names, grey, out, run, client, run_id, args.root)
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    delta_note, pilot_note = pilot_notes(Path(cfg.pilot).name)
    device = [f"grey states computed here on {cfg.device} (files reused from the output directory keep "
              "their engine; rate-level parity of the nominal row)"] if cfg.device else []  # fmt: skip
    results |= {"run": run, "mlflow_run_id": run_id, "status": SMOKE,
                "stand_ins": [*pilot.STAND_INS, f"Delta {cfg.delta} from the config {delta_note}", pilot_note,
                              *device]}  # fmt: skip
    (out / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False), encoding="utf-8")
    outputs = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.yaml")
    manifest["outputs"] = {str(p.relative_to(out)): sha256_file(p) for p in outputs}
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    for f in ("manifest.yaml", "results.yaml"):
        client.log_artifact(run_id, str(out / f))
    client.set_terminated(run_id, status="FINISHED")
    log(f"done: {out / 'results.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
