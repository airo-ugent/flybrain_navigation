"""E2 descriptors: task-independent descriptors per ladder instance (docs/04 E2; docs/01 section 5).

    export PATH=$HOME/.local/bin:$PATH
    L=data/derived/ladder
    scripts/polite_run.sh -c 8 -m 48G -t descriptors -- uv run --frozen python -I scripts/run_descriptors.py \
        --instances $L/identity/<id> $L/N5/<id> ... --full-ipc $L/identity/<id> $L/N1/<id> $L/N5/<id>

Every instance directory (the connectome is the identity instance) gets the same treatment: raw spectral
radius, fewest-synapse profile from the VPN set to the DN pool, Laplacian spectral gap; then a 20 s run of
three trials under experiments/E2_ladder/descriptors.yaml (flybrain.descriptors.drive) giving held-out memory
and degree-3 capacities, kernel and generalisation rank, participation ratio, the echo-state check and a
conditional Lyapunov exponent. ``--full-ipc`` instances then get the full information processing capacity
from one long run. Outputs: data/derived/descriptors/<hash>/, data/figures/E2_descriptors/<run>/, MLflow
experiment "E2-descriptors".
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import Field

from flybrain.config import RunConfig, canonical_json
from flybrain.connectome.malecns import load_malecns
from flybrain.core.engine import SpikeEvents
from flybrain.core.operating_point import core_neurons, instance_weights
from flybrain.core.regime_check import spectral_radius
from flybrain.descriptors import capacity, figure, graph, states
from flybrain.descriptors.drive import calibrate_amplitude, rank_inputs, run_states
from flybrain.interfaces.input_map import load as load_input_map
from flybrain.provenance.run_card import REPO_ROOT, build_run_card, hardware, log, mlflow_run
from flybrain.readout.features import standardiser
from flybrain.viz.figures import log_figures, save_themed

DERIVED = REPO_ROOT / "data" / "derived" / "descriptors"
FIG_EXPERIMENT = "E2_descriptors"
STAND_INS = (
    "Poisson background 2 Hz at gain 0.06875 mV (regime-check stand-in), input amplitude by the 30 Hz g_fe "
    "stand-in, s = 1, ties_fixed instances, no synapse threshold, LPi/Li units off (not in the core)"
)


class DescriptorsConfig(RunConfig):
    """experiments/E2_ladder/descriptors.yaml (field notes there)."""

    weights_variant: str
    input_map: str
    input_map_anatomy: str = Field(pattern=r"^[0-9a-f]{64}$")
    gain_mv: float
    poisson_hz: float
    frame_ms: float
    chunk_frames: int
    vpn_target_hz: float
    amplitude_grid_mv: list[float]
    calibration_frames: int
    washout_frames: int
    iid_frames: int
    rank_trials: int
    rank_frames: int
    template_noise: float
    rank_tol: float
    null_delays: int
    short_max_delays: list[int]
    echo_window_ms: float
    lyapunov_window_ms: float
    power_iterations: int
    full_frames: int
    full_max_delays: list[int]
    full_p: float
    full_patience: int


def read_manifests(paths: list[Path]) -> tuple[list[tuple[str, str, Path]], dict[str, Any]]:
    """(name, rung, path) per instance directory and its provenance entry."""
    out, sources = [], {}
    for p in paths:
        doc = yaml.safe_load((p / "manifest.yaml").read_text(encoding="utf-8"))
        name = f"{doc['rung']}-{doc['id']}"
        out.append((name, doc["rung"], p))
        sources[f"instance:{name}"] = {
            "path": str(p.resolve()),
            "generator": doc["generator"],
            "seed": doc["seed"],
            "edges_content_sha256": doc["edges_content_sha256"],
            "source_sha256": doc["source_sha256"],
            "tie_rule": doc["sources"]["tie_rule"],
        }
    return out, sources


def short_terms(cfg: DescriptorsConfig) -> list[tuple[int, tuple]]:
    """(degree, terms) of the 20 s run: future inputs as degree 0 (the null), then degrees 1 to 3."""
    out = [(0, ((-k, 1),)) for k in range(cfg.null_delays, 0, -1)]
    for d, dmax in enumerate(cfg.short_max_delays, start=1):
        out += [(d, t) for k in range(dmax + 1) for t in capacity.basis(d, k)]
    return out


def short_descriptors(
    cfg: DescriptorsConfig, x: np.ndarray, xr: np.ndarray, u: np.ndarray
) -> tuple[dict, dict]:
    """Descriptors of the 20 s run's states x (3, frames, n_dn) under input u and of the rank run's xr
    (2 x rank_trials, frames, n_dn); scalars and arrays."""
    start, stop = cfg.washout_frames, cfg.washout_frames + cfg.iid_frames
    xs = x[0, start:stop].astype(np.float64)
    deg, terms = zip(*short_terms(cfg), strict=True)
    deg = np.array(deg)
    end = stop - cfg.null_delays  # room for the future-input targets
    y = capacity.targets(u, list(terms), start, end)
    c = capacity.capacity_cv(xs[: end - start], y, np.arange(end - start) // 50)
    mu, sd = standardiser(xs)
    z = (x[0] - mu) / sd
    d_pert = states.z_distance(x[0], x[2])
    zr = (xr[:, -1] - mu) / sd
    m = cfg.rank_trials
    out = {
        "memory_capacity": float(c[deg == 1].sum()),
        "capacity_by_degree": {int(d): float(c[deg == d].sum()) for d in np.unique(deg) if d > 0},
        "null_capacity": float(c[deg == 0].sum()),
        "null_targets": int((deg == 0).sum()),
        "participation_ratio": states.participation_ratio(z[start:stop]),
        "echo_state": states.echo_state(x[0], x[1], cfg.frame_ms, cfg.echo_window_ms),
        "lyapunov_per_s": states.lyapunov_exponent(d_pert[start:], cfg.frame_ms, cfg.lyapunov_window_ms),
        "perturbed_distance_before_kick": float(d_pert[:start].max()),
        "perturbed_distance_final": float(d_pert[-1]),
        "dn_mean_rate_hz": float(x[0, start:stop].mean()),
        "dn_silent": int((x[0].max(0) == 0).sum()),
    }
    out["kernel_rank"], out["generalisation_rank"] = states.ranks(zr[:m], zr[m:], cfg.rank_tol)
    out["spectrum_contrast"] = states.spectrum_contrast(zr[:m], zr[m:])
    out["ipc_short_total"] = float(sum(out["capacity_by_degree"].values()))
    arrays = {
        "states": x.astype(np.float32),
        "capacity": c,
        "capacity_degree": deg,
        "capacity_delay_max": np.array([max(k for k, _ in t) for t in terms]),
        "perturbed_distance": d_pert,
        "echo_distance": states.z_distance(x[0], x[1]),
        "kernel_singular": states.singular_values(zr[:m]),
        "generalisation_singular": states.singular_values(zr[m:]),
    }
    return out, arrays


def table_and_figures(
    cfg: DescriptorsConfig, out: Path, run_name: str, results: dict, full: list[tuple[str, str, Path]]
) -> list:
    """Write descriptors.csv (one row of scalars per instance) and draw the figures; returns them."""
    rows = [
        {
            "name": n,
            **{k: v for k, v in r.items() if not isinstance(v, (dict, list))},
            "spectral_gap": r["spectral_gap"]["gap"],
            "path_mean": r["path_length_vpn_to_dn"]["mean"],
            "echo_distance": r["echo_state"]["distance_median_last_half"],
        }
        for n, r in results["instances"].items()
    ]
    table = pd.DataFrame(rows)
    table.to_csv(out / "descriptors.csv", index=False)
    columns = {
        "memory_capacity": "memory capacity (held-out)",
        "ipc_short_total": "capacity, degrees 1 to 3 (held-out)",
        "kernel_rank": f"kernel rank (at most {cfg.rank_trials - 1})",
        "generalisation_rank": f"generalisation rank (at most {cfg.rank_trials - 1})",
        "spectrum_contrast": "kernel-minus-generalisation spectrum (share)",
        "participation_ratio": "participation ratio",
        "lyapunov_per_s": "conditional Lyapunov exponent (1/s)",
        "echo_distance": "echo-state distance (z, last half)",
        "spectral_radius_counts": "raw spectral radius (counts x sign)",
        "spectral_gap": "Laplacian spectral gap",
        "path_mean": "mean synapses VPN to DN",
        "dn_mean_rate_hz": "DN mean rate (Hz)",
    }
    figs = save_themed(
        figure.per_rung,
        table,
        columns,
        experiment=FIG_EXPERIMENT,
        run=run_name,
        name="descriptors_per_rung",
        title=f"E2 descriptors, 20 s per instance; stand-ins: {STAND_INS}",
    )
    curves = []
    for n, r in results["instances"].items():
        a = np.load(out / f"states_{n}.npz")
        m = a["capacity_degree"] <= 1
        curves.append((r["rung"], a["capacity_delay_max"][m] * cfg.frame_ms, a["capacity"][m]))
    figs += save_themed(
        figure.memory_curves,
        curves,
        experiment=FIG_EXPERIMENT,
        run=run_name,
        name="memory_curves",
        title="Held-out capacity per input delay (20 ms frames), one line per instance",
    )
    if results["full_ipc"]:
        rung_of = {n: rung for n, rung, _ in full}
        ipc_rows = [(rung_of[n], n, r) for n, r in results["full_ipc"].items()]
        figs += save_themed(
            figure.ipc_by_degree,
            ipc_rows,
            experiment=FIG_EXPERIMENT,
            run=run_name,
            name="ipc_full",
            title=f"Full information processing capacity, {cfg.full_frames} frames, p = {cfg.full_p:g}\n"
            "(≥: the last degree tried still holds capacity, so the total is a lower bound)",
        )
    return figs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "experiments/E2_ladder/descriptors.yaml")
    ap.add_argument("--instances", type=Path, nargs="+", required=True, help="ladder instance directories")
    ap.add_argument("--full-ipc", type=Path, nargs="*", default=[], help="instance directories for full IPC")
    args = ap.parse_args(argv)
    cfg = DescriptorsConfig.from_yaml(args.config)

    graph_ = load_malecns(variant=cfg.weights_variant)
    core = core_neurons(graph_)
    sources: dict[str, Any] = {"male-cns": dict(graph_.sources)}
    del graph_
    imap = load_input_map(REPO_ROOT / cfg.input_map, expect_anatomy=cfg.input_map_anatomy)
    ids = pd.Index(core["neuron_id"])
    vpn = ids.get_indexer(imap.table("vpn_neurons")["neuron_id"])
    dn = ids.get_indexer(imap.table("dn_pool")["neuron_id"])
    if (vpn < 0).any() or (dn < 0).any():
        raise SystemExit("VPN or DN-pool neurons outside the core")
    instances, inst_sources = read_manifests(args.instances)
    full, full_sources = read_manifests(args.full_ipc)
    sources |= {
        "input_map": cfg.input_map,
        "input_map_anatomy": cfg.input_map_anatomy,
        **inst_sources,
        "full_ipc": sorted(full_sources),
    }

    card = build_run_card(cfg)
    card.provenance.hardware = hardware("torch CPU")
    key = canonical_json(
        {
            "config": cfg.model_dump(mode="json"),
            "sources": sources,
            "git": [card.provenance.git_sha, card.provenance.git_dirty],
        }
    )
    run_hash = hashlib.sha256(key.encode()).hexdigest()[:16]
    run_name = f"{cfg.run_id}-{run_hash}"
    out = DERIVED / run_hash
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "config": str(args.config),
        "config_hash": card.provenance.config_hash,
        "sources": sources,
        "git_sha": card.provenance.git_sha,
        "git_dirty": card.provenance.git_dirty,
        "stand_ins": STAND_INS,
    }
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    card.write(out / "run_card.yaml")
    client, run_id = mlflow_run("E2-descriptors", run_name, card.tags())
    for f in (out / "manifest.yaml", out / "run_card.yaml", args.config):
        client.log_artifact(run_id, str(f))
    log(f"run {run_name}: {out}; MLflow run {run_id}; {len(vpn)} VPNs, {len(dn)} DNs")

    spf = round(cfg.frame_ms / cfg.dt)
    run_kw = dict(
        gain_mv=cfg.gain_mv,
        rate_hz=cfg.poisson_hz,
        dt_ms=cfg.dt,
        frame_ms=cfg.frame_ms,
        chunk_frames=cfg.chunk_frames,
        seed=cfg.seed,
    )
    u = np.random.default_rng((cfg.seed, 10)).uniform(-1.0, 1.0, cfg.washout_frames + cfg.iid_frames)
    u_rank = rank_inputs(
        u[: cfg.washout_frames],
        cfg.rank_trials,
        cfg.rank_frames,
        cfg.template_noise,
        np.random.default_rng((cfg.seed, 13)),
    )
    signs = np.random.default_rng((cfg.seed, 11)).choice([-1.0, 1.0], vpn.size)
    kicked = int(vpn[np.random.default_rng((cfg.seed, 12)).integers(vpn.size)])
    kick = SpikeEvents(np.array([2]), np.array([kicked]), np.array([cfg.washout_frames * spf]))
    results: dict[str, Any] = {
        "run": run_name,
        "mlflow_run_id": run_id,
        "stand_ins": STAND_INS,
        "vpn": int(vpn.size),
        "dn_pool": int(dn.size),
        "kicked_vpn_row": kicked,
        "instances": {},
        "full_ipc": {},
    }

    def finish(status: str) -> None:
        path = out / "results.yaml"
        path.write_text(yaml.safe_dump(results, sort_keys=False), encoding="utf-8")
        if status == "FINISHED":
            client.log_artifact(run_id, str(path))
            client.set_terminated(run_id, status=status)

    def calibrate(w: Any) -> tuple[float, list[float]]:
        return calibrate_amplitude(
            w[vpn][:, vpn],
            cfg.amplitude_grid_mv,
            cfg.vpn_target_hz,
            u[: cfg.calibration_frames],
            signs,
            **run_kw,
        )

    amps: dict[str, float] = {}
    for name, rung, path in instances:
        t0 = time.perf_counter()
        w, _ = instance_weights(path, core)
        res: dict[str, Any] = {
            "rung": rung,
            "spectral_radius_counts": spectral_radius(w, cfg.power_iterations, cfg.seed),
            "spectral_gap": graph.spectral_gap(w),
            "path_length_vpn_to_dn": graph.path_length_profile(w, vpn, dn),
        }
        amp, cal = calibrate(w)
        amps[name] = amp
        res |= {"amplitude_mv": amp, "calibration_vpn_rate_hz": cal}
        x, vrate = run_states(
            w,
            vpn,
            dn,
            np.repeat(u[:, None], 3, 1),
            np.array(amp),
            signs,
            copy_start=(2,),
            extra=kick,
            **run_kw,
        )
        res["vpn_rate_hz"] = vrate.tolist()
        t1 = time.perf_counter()
        same_start = tuple(range(1, u_rank.shape[1]))
        xr, _ = run_states(w, vpn, dn, u_rank, np.array(amp), signs, copy_start=same_start, **run_kw)
        res["rank_run_wall_s"] = time.perf_counter() - t1
        scalars, arrays = short_descriptors(cfg, x, xr, u)
        res |= scalars
        res["wall_s"] = time.perf_counter() - t0
        np.savez_compressed(out / f"states_{name}.npz", u=u, **arrays)
        results["instances"][name] = res
        log(f"{name}: {', '.join(f'{k} {v}' for k, v in res.items() if not isinstance(v, (dict, list)))}")
        log(f"{name}: echo {res['echo_state']}; gap {res['spectral_gap']}")
        for k in (
            "memory_capacity",
            "ipc_short_total",
            "kernel_rank",
            "generalisation_rank",
            "participation_ratio",
            "lyapunov_per_s",
            "spectral_radius_counts",
        ):
            if np.isfinite(res[k]):
                client.log_metric(run_id, f"{name}.{k}", float(res[k]))
        del w
        finish("RUNNING")
    results["amplitude_identical"] = len(set(amps.values())) == 1

    u_full = np.random.default_rng((cfg.seed, 30)).uniform(-1.0, 1.0, cfg.full_frames)
    start = max(cfg.full_max_delays)
    for name, _, path in full:
        t0 = time.perf_counter()
        w, _ = instance_weights(path, core)
        amp = amps.get(name) or calibrate(w)[0]
        x, _ = run_states(w, vpn, dn, u_full[:, None], np.array(amp), signs, **run_kw)
        del w
        t_run = time.perf_counter() - t0
        r = capacity.ipc(
            x[0, start:].astype(np.float64), u_full, start, cfg.full_max_delays, cfg.full_p, cfg.full_patience
        )
        r |= {"run_wall_s": t_run, "ipc_wall_s": time.perf_counter() - t0 - t_run, "amplitude_mv": amp}
        results["full_ipc"][name] = r
        log(
            f"{name}: full IPC {r['total']:.2f} of rank {r['rank']} (threshold {r['threshold']:.4f}), "
            f"by degree {r['by_degree']}, run {t_run:.0f} s, IPC {r['ipc_wall_s']:.0f} s"
        )
        client.log_metric(run_id, f"{name}.ipc_full_total", r["total"])
        finish("RUNNING")

    figs = table_and_figures(cfg, out, run_name, results, full)
    log_figures(figs, run_id, client=client)
    finish("FINISHED")
    log(f"done: {out / 'results.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
