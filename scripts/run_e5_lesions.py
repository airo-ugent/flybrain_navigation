"""E5 lesions for the H3 form through the D1 chain on CPU: a smoke, not a result (docs/04 E5).

    export PATH=$HOME/.local/bin:$PATH
    scripts/polite_run.sh -c 6 -m 48G -t e5-smoke -- uv run --frozen --extra frontend python -I \\
        scripts/run_e5_lesions.py --config experiments/E5_lesions/smoke.yaml

The D1 loom set (loom, recede, translate, dim) and the gate (d) panoramas with their static and
counterphase controls go through the chain of scripts/run_d1_gates.py: world render, eye sampler, flyvis,
VPN currents without the added units. Each instance (the connectome and pilot instances) runs intact and
under each lesion: the loom set, the LPTC set, and N8 random whole-VPN-type lesions matched to each set
(flybrain/ladder/lesion.py), drawn on the instance's own graph, outside both sets, in registered order
(the first draws of a generator seeded with the run seed). A lesion zeroes the lesioned neurons'
outgoing weights and their own spikes are discarded (clamped at rest, docs/04 E5). The core runs under
the Poisson background stand-in on torch CSR (CPU, dt 1 ms); g_fe is set once on the connectome's VPNs
alone (central-to-VPN edges cut; VPN-to-VPN edges are interface, the same in every instance). Every
condition of an instance shares the initial states and the Poisson events (common random numbers), and
trial i starts from the same state for every stimulus and lesion, so conditions are paired by trial.

Functions, proxies until the loom head and the TTC metric exist: loom = the DNp01 (R) response to the
loom minus its largest control response (docs/04 1.9 item 5); opt = DNa01 + DNa02 left minus right,
sign-corrected, mean over the six panoramas (docs/04 1.8 optomotor asymmetry). The E5 statistics are
analysis/dissociation.py. Model time throughout (s = 1).

Outputs: data/derived/E5_lesions/<hash>/, data/figures/E5_lesions/<run>/ and MLflow experiment "E5".
``--restat <run dir>`` recomputes a finished run's statistics and SI figure from its stored responses.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.figure import Figure
from pydantic import Field

from analysis import dissociation as ds
from analysis.rank_test import rank_p
from flybrain.config import RunConfig, canonical_json
from flybrain.connectome.malecns import load_malecns
from flybrain.connectome.sources import sha256_file
from flybrain.core import operating_point as op_point
from flybrain.frontend.eye_sampler import base_cameras, eye_tangent_frame, render
from flybrain.frontend.flyvis_wrapper.lattice import LATTICE
from flybrain.frontend.flyvis_wrapper.stimuli import GREY
from flybrain.frontend.stimuli import D1StimulusConfig, build_set
from flybrain.interfaces import input_map as im
from flybrain.ladder import instance, lesion
from flybrain.provenance.run_card import REPO_ROOT, build_run_card, log, mlflow_run
from flybrain.viz.figures import log_figures, new_figure, save_themed
from flybrain.viz.style import MARKERS, theme_context

_spec = importlib.util.spec_from_file_location("run_d1_gates", Path(__file__).with_name("run_d1_gates.py"))
d1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d1)

DERIVED = REPO_ROOT / "data" / "derived" / "E5_lesions"
FIG_EXPERIMENT = "E5_lesions"
SMOKE = "smoke, not a result"
STAND_INS = (
    "stand-ins for open PI decisions: Poisson background 2 Hz at gain 0.06875 mV, g_fe target 30 Hz, "
    "ties_fixed, no synapse threshold, s = 1, units off, N3c as the type-level rung, LPTC set illustrative"
)
LOOM_READOUTS = ("LPLC2_R", "LC4_R", "DNp01_R")
DN_ASYM = ("DNa01", "DNa02")


class E5Config(RunConfig):
    """experiments/E5_lesions/smoke.yaml."""

    trials: int = Field(ge=2)
    stimuli_config: str
    supersample: int = Field(ge=1)
    input_map: str
    input_map_anatomy: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_map_calibration: str = Field(pattern=r"^[0-9a-f]{64}$")
    weights_variant: str
    gain_mv: float = Field(gt=0)
    drive_hz: float = Field(gt=0)
    warmup_ms: float = Field(ge=0)
    baseline_ms: float = Field(gt=0)
    g_fe_target_hz: float = Field(gt=0)
    g_fe_grid: list[float] = Field(min_length=1)
    instances: list[str] = Field(min_length=1)
    lptc_set: list[str] = Field(min_length=1)
    random_lesions: int = Field(ge=2)
    bootstrap: int = Field(ge=1)


# -- core ---------------------------------------------------------------------------------------------------


def engine(w, batch: int, n_frames: int, cfg: E5Config):
    """Engine under the Poisson stand-in; row s x trials + t starts from trial t's state (rows: stimuli or
    grid points by trials)."""
    warm = round(cfg.warmup_ms / cfg.dt)
    n_steps = warm + n_frames * round(d1.FRAME_MS / cfg.dt)
    eng = op_point.driven_engine(
        w, cfg.gain_mv, "poisson", cfg.drive_hz, np.ones(w.shape[0], bool),
        dt_ms=cfg.dt, n_steps=n_steps, seed=cfg.seed, batch=batch,
    )  # fmt: skip
    eng.v.copy_(eng.v[: cfg.trials].repeat(batch // cfg.trials, 1))  # row s * trials + t starts as trial t
    return eng


def drive(eng, x: torch.Tensor, idx, warm: int) -> None:
    """Warm-up under frame 0, then every frame of ``x`` (T, batch, n_in; already dt / tau x g_fe x I)."""
    spf = round(d1.FRAME_MS / eng.dt_ms)
    for _ in range(warm):
        eng.g[:, idx] += x[0]
        eng.step(1)
    eng.reset_recording()
    for k in range(len(x) * spf):
        eng.g[:, idx] += x[k // spf]
        eng.step(1)


def calibrate_g_fe(w_vpn, currents: list[np.ndarray], cfg: E5Config) -> dict:
    """Mean VPN rate per g_fe on the grid over every stimulus, the VPNs alone (central-to-VPN edges cut)."""
    grid = np.asarray(cfg.g_fe_grid)
    spikes, model_s = np.zeros(len(grid)), 0.0
    for cur in currents:
        eng = engine(w_vpn, len(grid) * cfg.trials, len(cur), cfg)
        a = cfg.dt / eng.params.tau_ms
        x = (
            torch.as_tensor(cur)[:, None, :]
            * torch.as_tensor(np.repeat(a * grid, cfg.trials), dtype=eng.dtype)[None, :, None]
        )
        drive(eng, x, slice(None), round(cfg.warmup_ms / cfg.dt))
        spikes += eng.spike_counts().sum(axis=1).reshape(len(grid), cfg.trials).sum(axis=1)
        model_s += eng.recorded_ms / 1000.0 * cfg.trials
    rates = spikes / w_vpn.shape[0] / model_s
    i = int(np.argmin(np.abs(np.log(np.maximum(rates, 1e-9) / cfg.g_fe_target_hz))))
    return {"grid": cfg.g_fe_grid, "vpn_rate_hz": rates.tolist(), "g_fe": cfg.g_fe_grid[i],
            "vpn_rate_at_g_fe_hz": float(rates[i]), "target_hz": cfg.g_fe_target_hz}  # fmt: skip


def run_set(w, cur: dict, vpn_idx, alive, groups, g_fe: float, cfg: E5Config) -> dict:
    """stimulus -> group -> rates (Hz, trials x frames) for stimuli of equal length in one engine batch;
    spikes of lesioned neurons (``alive`` False) are discarded, so a lesioned neuron reads 0."""
    n_s, n_t = len(cur), len(next(iter(cur.values())))
    eng = engine(w, n_s * cfg.trials, n_t, cfg)
    k = cfg.dt / eng.params.tau_ms * g_fe
    x = (
        torch.as_tensor(np.repeat(np.stack(list(cur.values()), axis=1), cfg.trials, axis=1), dtype=eng.dtype)
        * k
    )
    drive(eng, x, torch.as_tensor(vpn_idx), round(cfg.warmup_ms / cfg.dt))
    spf = round(d1.FRAME_MS / cfg.dt)
    ev = eng.spike_events()
    keep = alive[ev.neuron]
    row, nrn = ev.trial[keep], ev.neuron[keep]
    frame = (ev.step[keep] - (eng.step_count - n_t * spf)) // spf
    out: dict = {n: {} for n in cur}
    for g, idx in groups.items():
        sel = np.isin(nrn, idx)
        c = np.zeros((eng.batch, n_t))
        np.add.at(c, (row[sel], frame[sel]), 1.0)
        c = (c / len(idx) / (d1.FRAME_MS / 1000.0)).reshape(n_s, cfg.trials, n_t)
        for s, n in enumerate(cur):
            out[n][g] = c[s]
    return out


# -- lesions and responses ----------------------------------------------------------------------------------


def lesions(path: Path, src, vpn_types: pd.Series, ids: np.ndarray, sets: dict, cfg: E5Config) -> dict:
    """name -> {types, neurons, mask_sha256, mask}: the targeted sets and their random lesions."""
    doc, edges = instance.read(path)
    table = lesion.vpn_types(src, lesion.stored(src, doc, edges))
    out: dict = {}
    for name, targets in sets.items():
        out[name] = {"types": list(targets)}
        other = next(v for k, v in sets.items() if k != name)
        rng = np.random.default_rng(cfg.seed)
        for k in range(cfg.random_lesions):
            picks, tries = lesion.sample(table, list(targets), rng, exclude=other)
            out[f"rand-{name}-{k}"] = {"types": sorted(picks), "draws": tries}
    for rec in out.values():
        m = lesion.mask(vpn_types, rec["types"])
        rec |= {"neurons": int(m.sum()), "mask_sha256": lesion.mask_sha256(ids, m), "mask": m}
    return out


def responses(r: dict, names: dict, stims: dict, base: int) -> dict:
    """Per-trial responses: loom readouts (test and largest control) and DNa01/DNa02 L-R asymmetry."""
    onset = stims[names["loom"]].onset_frame
    out = {}
    for g in LOOM_READOUTS:
        resp = {k: d1.response(r[n][g], onset, base) for k, n in names.items()}
        out[g] = resp["loom"]
        out[f"{g}_ctrl"] = np.max([v for k, v in resp.items() if k != "loom"], axis=0)
    pans = [n for n, s in stims.items() if s.params["kind"] == "panorama"]
    for t in DN_ASYM:
        out[t] = np.mean(
            [
                np.cos(np.radians(stims[n].params["direction_deg"]))
                * d1.response(r[n][f"{t}_L"] - r[n][f"{t}_R"], stims[n].onset_frame, base)
                for n in pans
            ],
            axis=0,
        )
    return out


def statistics(resp: dict, cfg: E5Config) -> dict:
    """SI_loom under the loom set and SI_opt under the LPTC set, with bootstrap intervals and ranks."""
    fn: dict = {"loom": {}, "opt": {}}
    for c, v in resp.items():
        c = "intact" if c == "none" else c
        fn["loom"][c] = v["DNp01_R"] - v["DNp01_R_ctrl"]
        fn["opt"][c] = v["DNa01"] + v["DNa02"]
    out = {}
    for own, target in (("loom", "loom"), ("opt", "lptc")):
        randoms = [c for c in fn[own] if c.startswith(f"rand-{target}-")]
        s = ds.scores(fn, target, randoms)
        b = ds.bootstrap_si(fn, target, randoms, own, cfg.bootstrap, np.random.default_rng(cfg.seed))
        own_i = s[own]["I"]
        out[f"SI_{own}"] = {
            "target": target,
            "SI": ds.si(fn, target, randoms, own),
            # None when a resample's intact mean falls within ds.INTACT_MIN of zero (I undefined)
            "ci95": list(ds.interval(b)) if np.isfinite(b).all() else None,
            "bootstrap_defined_share": float(np.isfinite(b).mean()),
            "I": {f: s[f]["I"] for f in s},
            "z": {f: s[f]["z"] for f in s},
            f"rank_p_I_{own}": rank_p(own_i[target], [own_i[c] for c in randoms])
            if np.isfinite(own_i[target])
            else None,
        }
    out["intact_mean"] = {f: float(np.mean(d["intact"])) for f, d in fn.items()}
    return out


# -- figures ------------------------------------------------------------------------------------------------


def lesion_slot(name: str) -> int:
    return {"none": 0, "loom": 1, "lptc": 2}.get(name, 3 if name.startswith("rand-loom") else 4)


def fig_responses(resp: dict, *, theme: str = "light") -> Figure:
    """Rows: instances; columns: readouts; per lesion the trial responses and their mean."""
    cols = [*LOOM_READOUTS, *DN_ASYM]
    with theme_context(theme) as p:
        fig = new_figure(theme, 3.2 * len(cols), 2.9 * len(resp) + 0.8)
        axs = fig.subplots(len(resp), len(cols), squeeze=False)
        for i, (inst, by) in enumerate(resp.items()):
            names = list(by)
            for j, g in enumerate(cols):
                ax = axs[i, j]
                ax.axhline(0.0, color=p.baseline, lw=0.8)
                for x, c in enumerate(names):
                    slot = lesion_slot(c)
                    y = by[c][g]
                    ax.plot([x] * len(y), y, ls="none", marker=MARKERS[slot], ms=3, color=p.series[slot],
                            alpha=0.5)  # fmt: skip
                    ax.plot(x, y.mean(), ls="none", marker=MARKERS[slot], ms=7, color=p.series[slot])
                    if f"{g}_ctrl" in by[c]:
                        ax.plot(x + 0.25, by[c][f"{g}_ctrl"].mean(), ls="none", marker=MARKERS[slot], ms=6,
                                mfc="none", color=p.series[slot])  # fmt: skip
                ax.set_xticks(range(len(names)), names, rotation=60, fontsize=7)
                what = "loom response (Hz)" if g in LOOM_READOUTS else "panorama L-R, sign-corrected (Hz)"
                ax.set_title(f"{inst}: {g.replace('_', ' ')}", fontsize=8)
                if j in (0, len(LOOM_READOUTS)):
                    ax.set_ylabel(what, fontsize=8)
        fig.suptitle(
            "Responses per readout and lesion (small: trials; large: mean; hollow: largest control)\n"
            f"{SMOKE}; {STAND_INS}",
            fontsize=9,
            color=p.ink,
        )
    return fig


def fig_si(stats: dict, *, theme: str = "light") -> Figure:
    """SI_loom (loom set) and SI_opt (LPTC set) per instance with 95% bootstrap intervals over trials."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 7.0, 4.8)
        ax = fig.subplots()
        ax.axhline(0.0, color=p.baseline, lw=0.8)
        for k, key in enumerate(("SI_loom", "SI_opt")):
            for i, s in enumerate(stats.values()):
                e = s[key]
                x = i + (k - 0.5) * 0.25
                if e["ci95"] is not None:
                    ax.plot([x, x], e["ci95"], color=p.series[k], lw=1.6)
                if not np.isfinite(e["SI"]):
                    ax.text(x, 0.03, "I undefined", rotation=90, ha="center", va="bottom", fontsize=7,
                            color=p.series[k], transform=ax.get_xaxis_transform())  # fmt: skip
                ax.plot(x, e["SI"], ls="none", marker=MARKERS[k], ms=7, color=p.series[k],
                        label=key if i == 0 else None)  # fmt: skip
        ax.set_xticks(range(len(stats)), list(stats))
        ax.set_xlim(-0.5, len(stats) - 0.5)
        ax.set_ylabel("SI (z own function - z other function)")
        ax.legend(fontsize=8, frameon=False)
        ax.set_title(
            "Dissociation indices, 95% bootstrap over trials\n"
            f"{SMOKE}; z against the few random lesions run here, SD floored at {ds.SD_FLOOR}\n"
            f"I undefined where |intact| < {ds.INTACT_MIN:g} Hz",
            fontsize=9,
        )
    return fig


# -- run ----------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "experiments/E5_lesions/smoke.yaml")
    ap.add_argument("--restat", type=Path, help="a finished run's directory: recompute its statistics only")
    args = ap.parse_args(argv)
    if args.restat:
        return restat(args.restat)
    cfg = E5Config.from_yaml(args.config)
    scfg = D1StimulusConfig.from_yaml(REPO_ROOT / cfg.stimuli_config)
    log(f"torch threads {torch.get_num_threads()}")

    m = im.load(
        REPO_ROOT / cfg.input_map,
        expect_anatomy=cfg.input_map_anatomy,
        expect_calibration=cfg.input_map_calibration,
    )
    cams = base_cameras()
    if canonical_json([c.calibration_dict() for c in cams]) != canonical_json(
        m.components["cameras"].record["cameras"]
    ):
        raise SystemExit("the base cameras differ from the input map's calibration")
    stims = {n: s for n, s in build_set(scfg).items() if s.params["gate"] in ("b", "d")}

    graph = load_malecns(variant=cfg.weights_variant)
    core = op_point.core_neurons(graph)
    sources: dict = {"male-cns": dict(graph.sources)}
    del graph
    core_ids = pd.Index(core["neuron_id"])

    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd

    fe = FlyvisFrontEnd.load()
    op = im.VpnCurrentOperator.from_map(m, fe.cell_types)
    vpn_idx = core_ids.get_indexer(op.vpn_ids)
    if (vpn_idx < 0).any():
        raise SystemExit(f"{(vpn_idx < 0).sum()} VPNs of the input map are not core neurons")
    is_vpn = np.zeros(len(core), bool)
    is_vpn[vpn_idx] = True
    vpn_types = core["type"].where(is_vpn)
    groups = d1.group_index(m, core_ids)

    docs = {p: yaml.safe_load((REPO_ROOT / p / "manifest.yaml").read_text()) for p in cfg.instances}
    sources |= {
        "input_map": {"path": cfg.input_map, **m.hashes()},
        "flyvis": im.flyvis_identity(),
        "stimuli_config_sha256": scfg.config_hash(),
        "instances": {
            p: {k: d[k] for k in ("rung", "seed", "generator", "source_sha256", "edges_content_sha256")}
            for p, d in docs.items()
        },
    }
    card = build_run_card(cfg)
    key = canonical_json({"config": cfg.model_dump(mode="json"), "sources": sources,
                          "git": [card.provenance.git_sha, card.provenance.git_dirty]})  # fmt: skip
    h = hashlib.sha256(key.encode()).hexdigest()[:16]
    run = f"{cfg.run_id}-{h}"
    out = DERIVED / h
    out.mkdir(parents=True, exist_ok=False)
    manifest = {"config": str(args.config), "config_hash": card.provenance.config_hash, "sources": sources}
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    card.write(out / "run_card.yaml")
    client, run_id = mlflow_run("E5", run, {**card.tags(), "smoke": "true", "s_applied": "false"})
    for f in (out / "manifest.yaml", out / "run_card.yaml", args.config):
        client.log_artifact(run_id, str(f))
    log(f"run {run}: {out}; MLflow run {run_id}")
    try:
        results = chain(cfg, stims, m, cams, fe, op, core, vpn_idx, vpn_types, groups, docs, run, out,
                        client, run_id)  # fmt: skip
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    results |= {"run": run, "mlflow_run_id": run_id, "status": SMOKE, "stand_ins": STAND_INS}
    (out / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False), encoding="utf-8")
    client.log_artifact(run_id, str(out / "results.yaml"))
    client.set_terminated(run_id, status="FINISHED")
    log(f"done: {out / 'results.yaml'}")
    return 0


def restat(src: Path) -> int:
    """The statistics and SI figure of a finished run recomputed from its stored per-trial responses
    (analysis/dissociation.py as now; no simulation). Output data/derived/E5_lesions/<hash>/ with the
    source hashes, MLflow E5."""
    src = src.resolve()
    cfg = E5Config.model_validate(yaml.safe_load((src / "run_card.yaml").read_text())["config"])
    doc = yaml.safe_load((src / "results.yaml").read_text())
    resp = {i: {c: {g: np.asarray(v) for g, v in d.items()} for c, d in by.items()}
            for i, by in doc["responses_hz"].items()}  # fmt: skip
    card = build_run_card(cfg)
    files = ("results.yaml", "run_card.yaml")
    sources = {"restat_of": doc["run"], **{f: sha256_file(src / f) for f in files}}
    key = canonical_json({"sources": sources, "git": [card.provenance.git_sha, card.provenance.git_dirty]})
    h = hashlib.sha256(key.encode()).hexdigest()[:16]
    run, out = f"{cfg.run_id}-restat-{h}", DERIVED / h
    out.mkdir(parents=True, exist_ok=False)
    card.write(out / "run_card.yaml")
    client, run_id = mlflow_run("E5", run, {**card.tags(), "smoke": "true", "restat_of": doc["run"]})
    stats = {i: statistics(by, cfg) for i, by in resp.items()}
    for i, st in stats.items():
        for k in ("SI_loom", "SI_opt"):
            log(f"{i} {k} {st[k]['SI']:+.2f} CI {st[k]['ci95']}; I {st[k]['I']}")
            if np.isfinite(st[k]["SI"]):
                client.log_metric(run_id, f"{i}.{k}", float(st[k]["SI"]))
    results = {"run": run, "restat_of": doc["run"], "mlflow_run_id": run_id, "status": SMOKE,
               "stand_ins": STAND_INS, "intact_min_hz": ds.INTACT_MIN, "statistics": stats}  # fmt: skip
    (out / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False), encoding="utf-8")
    manifest = {"sources": sources, "outputs": {"results.yaml": sha256_file(out / "results.yaml")}}
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    figs = save_themed(fig_si, stats, experiment=FIG_EXPERIMENT, run=run, name="dissociation_si")
    log_figures(figs, run_id, client=client)
    for f in ("results.yaml", "manifest.yaml", "run_card.yaml"):
        client.log_artifact(run_id, str(out / f))
    client.set_terminated(run_id, status="FINISHED")
    log(f"done: {out / 'results.yaml'}")
    return 0


def chain(cfg, stims, m, cams, fe, op, core, vpn_idx, vpn_types, groups, docs, run, out, client, run_id):
    """Stimuli -> sampler -> flyvis -> currents -> g_fe -> each instance under each lesion -> statistics."""
    t0 = time.perf_counter()
    frame = eye_tangent_frame(m.directions().dirs[0, LATTICE.central_index], "R")
    sm = m.sampler()
    cols, paths = d1.world_columns(stims, frame, lambda sc: sm.sample(render(sc, cams, cfg.supersample)))
    hyg = d1.hygiene(cols, stims)
    for name, rec in paths.items():
        hyg[name]["rematched_through_sampler"] = rec
    act0 = fe.run(np.full((2, 1, LATTICE.n_columns), GREY, dtype=np.float32)).data[:, 0]
    grey = d1.grey_current(op, None, act0)
    cur = {n: d1.held(d1.front_end(fe, op, {}, cols[n], act0)[0]["no-units"], grey) for n in stims}
    log(f"stimuli through the front end in {time.perf_counter() - t0:.0f} s; {d1.translate_note(hyg)}")

    ids = core["neuron_id"].to_numpy()
    sets = {"loom": list(lesion.LOOM_SET), "lptc": list(cfg.lptc_set)}
    loom_names = {k: next(n for n in stims if n.startswith(f"bc_{k}_")) for k in d1.LOOM_SET}
    pan_names = [n for n in stims if n.startswith("d_")]
    base = round(cfg.baseline_ms / d1.FRAME_MS)

    cal, records, resp, rates = None, {}, {}, {}
    for p in cfg.instances:
        w, doc = op_point.instance_weights(REPO_ROOT / p, core)
        name = f"{doc['rung']}-{Path(p).name[:8]}"
        if cal is None:
            t0 = time.perf_counter()
            cal = calibrate_g_fe(w[vpn_idx][:, vpn_idx], list(cur.values()), cfg)
            dt_s = time.perf_counter() - t0
            log(f"g_fe {cal['g_fe']:g}: VPN rate {cal['vpn_rate_at_g_fe_hz']:.1f} Hz ({dt_s:.0f} s)")
        src = op_point._ladder_source(doc["sources"]["tie_rule"])  # the source instance_weights just read
        les = lesions(REPO_ROOT / p, src, vpn_types, ids, sets, cfg)
        records[name] = {k: {a: b for a, b in v.items() if a != "mask"} for k, v in les.items()}
        resp[name] = {}
        for lname, rec in {"none": {"mask": np.zeros(len(core), bool)}, **les}.items():
            t0 = time.perf_counter()
            wl, alive = lesion.silence(w, rec["mask"]), ~rec["mask"]
            r = {}
            for names in (list(loom_names.values()), pan_names):
                r |= run_set(wl, {n: cur[n] for n in names}, vpn_idx, alive, groups, cal["g_fe"], cfg)
            rates[(name, lname)] = r
            resp[name][lname] = responses(r, loom_names, stims, base)
            means = ", ".join(f"{g} {v.mean():+.2f}" for g, v in resp[name][lname].items())
            secs = time.perf_counter() - t0
            log(f"{name} {lname} ({rec.get('neurons', 0)} silenced, {secs:.0f} s): {means}")
        del w

    stats = {}
    for name, by in resp.items():
        stats[name] = statistics(by, cfg)
        for k in ("SI_loom", "SI_opt"):
            e = stats[name][k]
            log(f"{name} {k} {e['SI']:+.2f} CI {e['ci95']}; z {e['z']}")
            client.log_metric(run_id, f"{name}.{k}", float(e["SI"]))
            for f, z in e["z"].items():
                client.log_metric(run_id, f"{name}.{k}.z_{f}", float(z))
    client.log_metric(run_id, "g_fe", cal["g_fe"])

    np.savez_compressed(
        out / "rates.npz",
        **{
            f"{i}__{lname}__{n}__{g}": x
            for (i, lname), r in rates.items()
            for n, gs in r.items()
            for g, x in gs.items()
        },
    )

    kw = {"experiment": FIG_EXPERIMENT, "run": run}
    log_figures(save_themed(fig_responses, resp, name="responses_per_readout", **kw), run_id, client=client)
    log_figures(save_themed(fig_si, stats, name="dissociation_si", **kw), run_id, client=client)
    tolist = {i: {c: {g: v.tolist() for g, v in d.items()} for c, d in by.items()} for i, by in resp.items()}
    return {
        "g_fe": cal,
        "hygiene_through_sampler": hyg,
        "lesion_form": "outgoing weights zeroed, own spikes discarded (clamped at rest, docs/04 E5)",
        "functions": {
            "loom": "DNp01 R loom response minus its largest control response (proxy; the loom head and TTC "
            "metric do not exist yet)",
            "opt": "DNa01 + DNa02 L-R, sign-corrected, mean over the six panoramas",
        },
        "lesions": records,
        "responses_hz": tolist,
        "statistics": stats,
    }


if __name__ == "__main__":
    sys.exit(main())
