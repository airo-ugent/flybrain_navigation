"""E1 items 4 and 5: benchmark the male-cns core, the regime check over the gain-drive grid, the GPU qRTF.

    export PATH=$HOME/.local/bin:$PATH
    scripts/polite_run.sh -c 16 -m 64G -- uv run --frozen python -I scripts/run_regime_check.py bench
    scripts/polite_run.sh -c 8 -m 48G -t regime-fallback -- \
        uv run --frozen python -I scripts/run_regime_check.py grid \
        --config experiments/E1_engine_gate/regime_check_fallback.yaml \
        --instances data/derived/ladder/identity/<id> [data/derived/ladder/N1/<id> ...]
    scripts/polite_run.sh -c 8 -m 48G -t regime-19 -- uv run --frozen python -I scripts/run_regime_check.py \
        grid --config experiments/E1_engine_gate/regime_check_19.yaml
    scripts/polite_run.sh -c 4 -m 16G -g 0 -- uv run --frozen python -I scripts/run_regime_check.py qrtf
    scripts/polite_run.sh -c 4 -m 16G -g 0 -t regime-fe -- uv run --frozen --extra frontend python -I \
        scripts/run_regime_check.py frontend --config experiments/E1_engine_gate/regime_frontend.yaml

``bench`` times the build and runs ``bench_ms`` at each of ``bench_dts`` on CPU (qRTF against the docs/04
E1 threshold of 0.1). ``grid`` runs every (gain, drive) point of each drive in the config (the constant
current of regime_check.yaml, or the fallback drives of regime_check_fallback.yaml) on each ladder
instance directory (``flybrain.core.operating_point.instance_weights``; from ``--instances`` or the
config's ``instances`` selection), the connectome among them as the rung ``identity``, with the spectral
radius and the echo-state check at each network's best point, and the share of passing instances per
rung and tie rule (docs/04 E1 item 4: the connectome and at least 90% of each rung's pilot instances).
Each drive value also runs once without recurrence (``drive_alone``), and each network's best point
reports the share of neurons firing exactly at that drive-alone rate. ``qrtf`` times the full core on
``device`` (regime_check_qrtf.yaml) per operating point, dt, batch and with or without the front-end
current through the 5 ms synaptic filter. ``frontend`` reruns the Poisson grid with cached nominal VPN
currents into the VPNs at a fixed g_fe, on the GPU step, with the echo-state check at every point under
that input (regime_frontend.yaml); its optional ``kick_fracs`` axis scales the kicks below threshold (PI
decision 58; experiments/E1_engine_gate/subthreshold/). Outputs go to data/derived/E1_regime_check/<hash>/,
data/figures/E1_regime/<run>/ and MLflow experiment "E1-regime".
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import math
import os
import resource
import subprocess
import sys
import time
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import yaml
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

from flybrain.config import RunConfig, canonical_json
from flybrain.connectome.malecns import load_malecns
from flybrain.connectome.sources import sha256_file
from flybrain.core.criteria import QRTF_MAX, REGIME_MAX_FRAC_ABOVE, REGIME_MIN_FRAC_IN_BAND
from flybrain.core.engine import as_signed_csr
from flybrain.core.operating_point import (
    DRIVE_UNITS,
    connectome_weights,
    core_neurons,
    drive_targets,
    driven_engine,
    instance_weights,
    run_point,
)
from flybrain.core.params import LIFParams
from flybrain.core.parity import rate_parity
from flybrain.core.rate_shadow import RateShadow
from flybrain.core.regime_check import (
    ECHO_SD_FLOOR_HZ,
    ECHO_TOL,
    best_point,
    echo_state,
    point_summary,
    spectral_radius,
    superclass_rates,
)
from flybrain.core.torch_csr import SyncFreeCSREngine, TorchCSREngine
from flybrain.interfaces.input_map import load as load_input_map
from flybrain.ladder.instance import ROOT as LADDER_ROOT
from flybrain.ladder.rewire import generator_version
from flybrain.openloop import states
from flybrain.provenance.run_card import REPO_ROOT, build_run_card, log, mlflow_run
from flybrain.provenance.run_card import hardware as cpu_hardware
from flybrain.viz.figures import (
    log_figures,
    new_figure,
    parity_scatter,
    rate_histogram,
    rates_by_group,
    save_themed,
)
from flybrain.viz.style import MARKERS, series_color, theme_context

DERIVED = REPO_ROOT / "data" / "derived" / "E1_regime_check"
MLFLOW_EXPERIMENT = "E1-regime"
FIG_EXPERIMENT = "E1_regime"
DECISION_20_BAND_HZ = (0.5, 10.0)  # PI decision 20 (2026-10-13); the docs/04 design band was 0.5 to 5 Hz
RUNG_MIN_SHARE = 0.9  # docs/04 E1 item 4: at least 90% of each rung's pilot instances


def band_label(band: tuple[float, float]) -> str:
    """The configured band as titles and stand-in lists print it; PI decision 20 named for its band."""
    lo, hi = band
    return f"band {lo:g} to {hi:g} Hz" + (" (PI decision 20)" if (lo, hi) == DECISION_20_BAND_HZ else "")


def band_note(band: tuple[float, float]) -> str:
    """The note figures and results.yaml carry: the configured band and the bar."""
    return f"{band_label(band)}, bar {100 * REGIME_MAX_FRAC_ABOVE:g}% above 100 Hz"


def _no_deterministic_step(cfg: RunConfig) -> RunConfig:
    """Refuse ``step: deterministic`` on a path that builds its engine with ``driven_engine`` (the default
    torch CSR step) or from its throughput options, and would ignore it (wp1-deterministic-step.md)."""
    if cfg.step == "deterministic":
        raise ValueError(f"{type(cfg).__name__} does not honour step: deterministic (its engine ignores it)")
    return cfg


class GridConfig(RunConfig):
    """What every regime-check config holds: network, band, gain grid, run lengths and the echo check."""

    weights_variant: str
    input_map: str
    input_map_anatomy: str = Field(pattern=r"^[0-9a-f]{64}$")
    band_hz: tuple[float, float]
    gains_mv: list[float] = Field(min_length=1)
    warmup_ms: float = Field(ge=0)
    record_ms: float = Field(gt=0)
    echo_run_ms: float = Field(gt=0)
    echo_window_ms: float = Field(gt=0)
    power_iterations: int = Field(ge=10)

    _step = model_validator(mode="after")(_no_deterministic_step)


class RegimeCheckConfig(GridConfig):
    """experiments/E1_engine_gate/regime_check.yaml: the constant-current grid and the CPU bench."""

    drives_mv: list[float] = Field(min_length=1)
    bench_gain_mv: float
    bench_drive_mv: float
    bench_ms: float = Field(gt=0)
    bench_dts: list[float] = Field(min_length=1)

    def drives(self) -> dict[str, list[float]]:
        return {"constant": self.drives_mv}


class InstanceSet(BaseModel):
    """Ladder instances by tie rule, rung and seed (current generator version; seedless rungs seed 0)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tie_rule: str
    rungs: list[str] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)


class FallbackConfig(GridConfig):
    """experiments/E1_engine_gate/regime_check_fallback.yaml: the docs/04 E1 item 4 fallback drives,
    each with its own grid of Poisson rates (Hz) against the same gains."""

    drive_rates_hz: dict[Literal["poisson", "afferent"], list[float]] = Field(min_length=1)

    def drives(self) -> dict[str, list[float]]:
        return dict(self.drive_rates_hz)


class InstanceGridConfig(FallbackConfig):
    """experiments/E1_engine_gate/regime_check_19.yaml: a fallback grid on a named set of instances."""

    instances: InstanceSet


class QrtfPoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    drive: Literal["constant", "poisson", "afferent"]
    gain_mv: float
    value: float


class QrtfConfig(RunConfig):
    """experiments/E1_engine_gate/regime_check_qrtf.yaml: qRTF of the full core on one device."""

    weights_variant: str
    device: str
    points: list[QrtfPoint] = Field(min_length=1)
    dts: list[float] = Field(min_length=1)
    batches: list[int] = Field(min_length=1)
    warmup_ms: float = Field(ge=0)
    model_ms: float = Field(gt=0)
    frame_ms: float = Field(gt=0)
    fe_current_sd_mv: float = Field(ge=0)

    _step = model_validator(mode="after")(_no_deterministic_step)


class ThroughputOption(BaseModel):
    """One engine option: the default torch CSR step, the sync-free step (graph-captured, compiled, half
    weights) or the rate shadow at its own step ``step_ms``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    engine: Literal["torch_csr", "syncfree", "rate_shadow"]
    cuda_graph: bool = False
    compile_step: bool = False
    weight_dtype: Literal["float32", "bfloat16", "float16"] = "float32"
    step_ms: float = Field(default=20.0, gt=0)


class ThroughputConfig(QrtfConfig):
    """experiments/E1_engine_gate/engine_throughput.yaml: the throughput options on one device, their
    qRTF (``QrtfConfig`` grid) and their parity on the male-cns fixture and on the full core."""

    options: list[ThroughputOption] = Field(min_length=1)
    max_spikes: int = Field(gt=0)  # starting capacity per trial at dt 1 ms, doubled on overflow
    max_edges: int = Field(gt=0)
    fixture_trials: int = Field(gt=0)
    fixture_ms: float = Field(gt=0)
    fixture_current_mv: tuple[float, float]
    parity_point: QrtfPoint
    parity_batch: int = Field(gt=0)
    parity_record_ms: float = Field(gt=0)
    shadow_settle_ms: float = Field(gt=0)
    repeats: int = Field(ge=1)  # timed windows per engine (median reported): the GPU is shared


def load_config(mode: str, path: Path) -> RunConfig:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if mode == "qrtf":
        return (ThroughputConfig if "options" in doc else QrtfConfig).from_yaml(path)
    if mode == "frontend":
        return FrontendGridConfig.from_yaml(path)
    if mode == "grid" and "instances" in doc:
        return InstanceGridConfig.from_yaml(path)
    if mode == "grid" and "drive_rates_hz" in doc:
        return FallbackConfig.from_yaml(path)
    return RegimeCheckConfig.from_yaml(path)


def hardware(device: str) -> str:
    """Run-card hardware field: the CPU model and torch threads, and the GPU when one is used."""
    note = f"torch {torch.__version__}, {torch.get_num_threads()} threads"
    if device.startswith("cuda"):
        prop = torch.cuda.get_device_properties(torch.device(device))
        note += f"; {prop.name}, {prop.total_memory / 2**30:.0f} GiB, CUDA {torch.version.cuda}"
    return cpu_hardware(note)


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


DRIVE_LABEL = {
    "constant": "constant drive (mV)",
    "poisson": "Poisson background into every core neuron (Hz)",
    "afferent": "Poisson input onto the sensory afferents (Hz)",
}


def in_band_heatmap(
    name: str,
    net: dict[str, Any],
    gains: list[float],
    drives: list[float],
    drive: str,
    *,
    band: tuple[float, float],
    theme: str,
):
    """In-band share of superclasses per (gain, drive) point of one network; passing cells boxed."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 7.0, 4.8)
        ax = fig.subplots()
        cmap = LinearSegmentedColormap.from_list("share", [p.surface_alt, p.series[0]])
        share = np.array([[pt["frac_in_band"] for pt in row] for row in net["grid"]])
        im = ax.imshow(share, cmap=cmap, vmin=0, vmax=1, origin="lower", aspect="auto")
        for i, row in enumerate(net["grid"]):
            for j, pt in enumerate(row):
                ink = p.surface if pt["frac_in_band"] > 0.6 else p.ink
                txt = f"{100 * pt['frac_in_band']:.0f}%\n{100 * pt['frac_above_100hz']:.1f}%"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=ink)
                if pt["passes"]:
                    ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, ec=p.ink, lw=2))
        ax.set_xticks(range(len(drives)), [f"{d:g}" for d in drives])
        ax.set_yticks(range(len(gains)), [f"{g:g}" for g in gains])
        ax.set_xlabel(DRIVE_LABEL[drive])
        ax.set_ylabel("gain (mV per synapse)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, label="superclasses in band")
        ax.set_title(
            f"Regime check, {name}: {'PASS' if net['passes'] else 'FAIL'} (docs/04 E1 item 4)\n"
            "cell: superclasses in band, then neurons above 100 Hz; pass (boxed): "
            f"≥ {100 * REGIME_MIN_FRAC_IN_BAND:.0f}% and < {100 * REGIME_MAX_FRAC_ABOVE:g}%\n"
            + band_note(band),
            fontsize=9,
        )
    return fig


def rung_summary(
    nets: dict[str, Any],
    groups: dict[str, list[str]],
    alone: dict[str, float],
    drive: str,
    *,
    band: tuple[float, float],
    theme: str,
):
    """Per rung: superclasses in band at each instance's best point against ``alone`` (the drive
    alone at that point, per network), and the share of neurons firing exactly at the drive-alone rate."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 9.0, 4.6)
        ax1, ax2 = fig.subplots(1, 2)
        jitter = np.random.default_rng(0)
        for k, names in enumerate(groups.values()):
            best = [nets[n]["best"] for n in names]
            x = k + jitter.uniform(-0.15, 0.15, len(names))
            ax1.scatter(x, [100 * b["frac_in_band"] for b in best], color=p.series[0], marker=MARKERS[0])
            ax1.scatter(
                x,
                [100 * alone[n] for n in names],
                facecolors="none",
                edgecolors=p.ink_secondary,
                linewidths=1.2,
                marker=MARKERS[1],
            )
            at = [100 * nets[n]["best_vs_drive_alone"]["frac_neurons_at_drive_alone_rate"] for n in names]
            ax2.scatter(x, at, color=p.series[0], marker=MARKERS[0])
        labels = [
            f"{g.split('/')[0]}\n{sum(nets[n]['passes'] for n in ns)}/{len(ns)} pass\n"
            f"echo {sum(nets[n]['echo_state']['passes'] for n in ns)}/{len(ns)}"
            for g, ns in groups.items()
        ]
        for ax in (ax1, ax2):
            ax.set_xticks(range(len(groups)), labels, fontsize=8)
            ax.set_xlim(-0.5, len(groups) - 0.5)
        ax1.axhline(100 * REGIME_MIN_FRAC_IN_BAND, color=p.ink, lw=0.8, ls="--")
        ax1.set_ylabel("superclasses in band at the best point (%)")
        ax1.set_title("filled: network; open: drive alone at that gain and rate", fontsize=9)
        ax2.set_ylabel("neurons at the drive-alone rate (%)")
        ax2.set_title("best point: neurons whose rate equals the drive alone", fontsize=9)
        fig.suptitle(f"Regime check per rung, {DRIVE_LABEL[drive]}; {band_note(band)}", fontsize=9)
    return fig


class Run:
    """Output directory, MLflow run and figure location of one invocation."""

    def __init__(self, cfg: RunConfig, mode: str, config_path: Path, sources: dict[str, Any], device: str):
        self.card = build_run_card(cfg)
        self.card.provenance.hardware = hardware(device)
        key = canonical_json(
            {
                "mode": mode,
                "config": cfg.model_dump(mode="json"),
                "sources": sources,
                "git": [self.card.provenance.git_sha, self.card.provenance.git_dirty],
            }
        )
        self.hash = hashlib.sha256(key.encode()).hexdigest()[:16]
        self.name = f"{cfg.run_id}-{mode}-{self.hash}"
        self.out = DERIVED / self.hash
        self.out.mkdir(parents=True, exist_ok=False)
        manifest = {
            "mode": mode,
            "config": str(config_path),
            "config_hash": self.card.provenance.config_hash,
            "sources": sources,
            "git_sha": self.card.provenance.git_sha,
            "git_dirty": self.card.provenance.git_dirty,
        }
        (self.out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
        self.card.write(self.out / "run_card.yaml")
        self.client, self.run_id = mlflow_run(
            MLFLOW_EXPERIMENT, self.name, {**self.card.tags(), "mode": mode}
        )
        for f in ("manifest.yaml", "run_card.yaml"):
            self.client.log_artifact(self.run_id, str(self.out / f))
        self.client.log_artifact(self.run_id, str(config_path))
        log(f"run {self.name}: {self.out}; MLflow run {self.run_id}")

    def metric(self, key: str, value: float) -> None:
        if np.isfinite(value):
            self.client.log_metric(self.run_id, key, float(value))

    def figure(self, builder: Any, *args: Any, name: str, **kwargs: Any) -> None:
        paths = save_themed(builder, *args, experiment=FIG_EXPERIMENT, run=self.name, name=name, **kwargs)
        log_figures(paths, self.run_id, client=self.client)

    def finish(self, results: dict[str, Any]) -> None:
        path = self.out / "results.yaml"
        path.write_text(yaml.safe_dump(results, sort_keys=False), encoding="utf-8")
        self.client.log_artifact(self.run_id, str(path))
        self.client.set_terminated(self.run_id, status="FINISHED")


def bench(cfg: RegimeCheckConfig, run: Run, core, w, build: dict[str, float]) -> dict[str, Any]:
    sc = core["superclass"]
    out: dict[str, Any] = {"build": build, "dt": {}}
    for dt in cfg.bench_dts:
        t0 = time.perf_counter()
        rates, q = run_point(
            w,
            cfg.bench_gain_mv,
            cfg.bench_drive_mv,
            dt_ms=dt,
            warmup_ms=0.0,
            record_ms=cfg.bench_ms,
            seed=cfg.seed,
        )
        wall = time.perf_counter() - t0
        summ = point_summary(rates, sc, cfg.band_hz)
        by_sc = superclass_rates(rates, sc)
        out["dt"][f"{dt:g}"] = {
            "qrtf": q,
            "qrtf_passes": bool(q <= QRTF_MAX),
            "wall_s_with_engine_build": wall,
            "peak_rss_gb": peak_rss_gb(),
            **summ,
            "superclass_rates_hz": {k: float(v) for k, v in by_sc["mean"].items()},
        }
        log(
            f"bench dt {dt:g} ms: qRTF {q:.2f} (threshold {QRTF_MAX}), mean {summ['mean_rate_hz']:.2f} Hz, "
            f"{100 * summ['frac_above_100hz']:.2f}% above 100 Hz, peak RSS {peak_rss_gb():.1f} GB"
        )
        tag = f"dt{dt:g}".replace(".", "p")
        run.metric(f"qrtf_{tag}", q)
        run.metric(f"mean_rate_hz_{tag}", summ["mean_rate_hz"])
        title = f"male-cns core, bench, dt {dt:g} ms, {cfg.bench_ms:g} ms"
        run.figure(
            rates_by_group,
            by_sc,
            band=cfg.band_hz,
            criterion=False,
            title=title,
            name=f"rates_by_superclass_{tag}",
        )
        run.figure(rate_histogram, rates, criterion=False, title=title, name=f"rate_histogram_{tag}")
    for k, v in build.items():
        run.metric(k, v)
    return out


def sweep(cfg: GridConfig, w, sc, name: str, drive: str, values: list[float], targets):
    """Rates (gain x value x neuron) and point summaries (rows by gain) of one drive's grid on one network."""
    rates = np.zeros((len(cfg.gains_mv), len(values), w.shape[0]), dtype=np.float32)
    rows = []
    for i, g in enumerate(cfg.gains_mv):
        row = []
        for j, d in enumerate(values):
            r, q = run_point(
                w,
                g,
                d,
                dt_ms=cfg.dt,
                warmup_ms=cfg.warmup_ms,
                record_ms=cfg.record_ms,
                drive=drive,
                targets=targets,
                seed=cfg.seed,
            )
            rates[i, j] = r
            pt = {"gain_mv": g, "drive": d, "qrtf": q, **point_summary(r, sc, cfg.band_hz)}
            row.append(pt)
            log(
                f"{drive} {name} gain {g:g} drive {d:g} {DRIVE_UNITS[drive]}: {pt['n_in_band']}/"
                f"{pt['n_superclasses']} in band, {100 * pt['frac_above_100hz']:.2f}% > 100 Hz, mean "
                f"{pt['mean_rate_hz']:.2f} Hz, silent {100 * pt['frac_silent']:.1f}%, qRTF {q:.2f}"
            )
        rows.append(row)
    return rates, rows


def grid_network(
    cfg: GridConfig,
    run: Run,
    core,
    w,
    name: str,
    drive: str,
    values: list[float],
    dn_index,
    rho: float,
    alone,
) -> dict[str, Any]:
    """Every (gain, value) point of one drive on one network, then the echo-state check at its best point
    and its rates against ``alone`` (rates per drive value without recurrence)."""
    sc = core["superclass"]
    targets = drive_targets(drive, sc)
    unit = DRIVE_UNITS[drive]
    rates, rows = sweep(cfg, w, sc, name, drive, values, targets)
    tag = f"{drive}_{name}"
    np.savez_compressed(
        run.out / f"rates_{tag}.npz",
        rates=rates,
        gains_mv=cfg.gains_mv,
        drives=values,
        neuron_id=core["neuron_id"].to_numpy(),
    )
    best = best_point([pt for row in rows for pt in row])
    i, j = cfg.gains_mv.index(best["gain_mv"]), values.index(best["drive"])
    echo = echo_state(
        w,
        best["gain_mv"],
        best["drive"],
        dn_index,
        dt_ms=cfg.dt,
        run_ms=cfg.echo_run_ms,
        window_ms=cfg.echo_window_ms,
        drive=drive,
        targets=targets,
        seed=cfg.seed,
    )
    rms = echo.pop("rms")
    np.save(run.out / f"echo_rms_{tag}.npy", rms.astype(np.float32))
    log(
        f"{drive} {name} best point gain {best['gain_mv']:g} drive {best['drive']:g} {unit}: "
        f"echo state {echo}"
    )
    r, a = rates[i, j], alone[j]
    at_drive = {
        "frac_neurons_at_drive_alone_rate": float((r == a).mean()),
        "frac_neurons_above_drive_alone_rate": float((r > a).mean()),
    }
    net = {
        "spectral_radius_counts": rho,
        "spectral_radius_mv": {f"{g:g}": rho * g for g in cfg.gains_mv},
        "drive_unit": unit,
        "driven_neurons": int(targets.sum()),
        "passes": any(pt["passes"] for row in rows for pt in row),
        "best": best,
        "best_vs_drive_alone": at_drive,
        "echo_state": echo,
        "grid": rows,
    }
    for k, v in (
        ("passes", float(net["passes"])),
        ("best_frac_in_band", best["frac_in_band"]),
        ("best_frac_above_100hz", best["frac_above_100hz"]),
        ("spectral_radius_counts", rho),
        ("echo_passes", float(echo["passes"])),
        ("best_frac_at_drive_alone_rate", at_drive["frac_neurons_at_drive_alone_rate"]),
    ):
        run.metric(f"{drive}.{name}.{k}", v)
    driven = targets if drive == "afferent" else None
    rb = superclass_rates(rates[i, j], sc)
    title = f"{name}, {drive} drive, best point ({band_label(cfg.band_hz)})"
    run.figure(rates_by_group, rb, band=cfg.band_hz, title=title, name=f"rates_by_superclass_{tag}")
    title = f"{name}, {drive} drive, best point ({best['gain_mv']:g} mV, {best['drive']:g} {unit})"
    run.figure(rate_histogram, rates[i, j], driven=driven, title=title, name=f"rate_histogram_{tag}")
    run.figure(
        in_band_heatmap, name, net, cfg.gains_mv, values, drive, band=cfg.band_hz, name=f"grid_in_band_{tag}"
    )
    return net


def drive_alone(cfg: GridConfig, core) -> tuple[dict[str, np.ndarray], dict[str, list[dict]]]:
    """Rates (value x neuron) and point summaries of each drive value with no recurrent input: the rate
    the drive alone sets (every grid gain gives a suprathreshold kick, so the lowest is used)."""
    n, sc, g = len(core), core["superclass"], cfg.gains_mv[0]
    w0 = as_signed_csr(sp.csr_matrix((n, n)))
    rates, rows = {}, {}
    for drive, values in cfg.drives().items():
        targets = drive_targets(drive, sc)
        rs = [
            run_point(
                w0,
                g,
                d,
                dt_ms=cfg.dt,
                warmup_ms=cfg.warmup_ms,
                record_ms=cfg.record_ms,
                drive=drive,
                targets=targets,
                seed=cfg.seed,
            )[0]
            for d in values
        ]
        rates[drive] = np.array(rs, dtype=np.float32)
        rows[drive] = [
            {"drive": d, **point_summary(r, sc, cfg.band_hz)} for d, r in zip(values, rs, strict=True)
        ]
        for pt in rows[drive]:
            log(f"{drive} alone {pt['drive']:g}: {pt['n_in_band']}/{pt['n_superclasses']} in band")
    return rates, rows


def grid(
    cfg: GridConfig, run: Run, core, instances: list[tuple[str, Path]], dn_index, alone
) -> dict[str, Any]:
    """Each drive's grid on each instance, loaded one at a time (instances grouped by tie rule)."""
    out: dict[str, Any] = {drive: {} for drive in cfg.drives()}
    for name, path in instances:
        t0 = time.perf_counter()
        w, _ = instance_weights(path, core)
        rho = spectral_radius(w, cfg.power_iterations, cfg.seed)
        log(f"{name}: loaded, spectral radius of count x sign {rho:.2f} ({time.perf_counter() - t0:.0f} s)")
        for drive, values in cfg.drives().items():
            out[drive][name] = grid_network(
                cfg, run, core, w, name, drive, values, dn_index, rho, alone[drive]
            )
        del w
    return out


def verdict(nets: dict[str, Any], groups: dict[str, list[str]], alone: list[dict]) -> dict[str, Any]:
    """docs/04 E1 item 4 per rung and tie rule: every identity instance passes, 90% of any other rung's.
    Carries beside it whether the drive alone (no recurrence) meets the same criterion at each value."""
    identity = [g for g in groups if g.startswith("identity/")]
    per = {}
    for group, names in groups.items():
        k = sum(nets[n]["passes"] for n in names)
        need = len(names) if group in identity else RUNG_MIN_SHARE * len(names)
        echo = sum(nets[n]["echo_state"]["passes"] for n in names)
        per[group] = {"instances": len(names), "passing": k, "passes": k >= need, "echo_passing": echo}
    return {
        "connectome_passes": all(per[g]["passes"] for g in identity),
        "rungs": per,
        "passes": all(v["passes"] for v in per.values()),
        "drive_alone_passes": {point_label(pt): pt["passes"] for pt in alone},
        "connectome_best_drive": {n: point_label(nets[n]["best"]) for g in identity for n in groups[g]},
        "note": f"groups (rung/tie rule): {', '.join(groups)}",
    }


def point_label(pt: dict, unit: str = "") -> str:
    """A grid point's drive value, with its kick fraction when it has one (the ``frontend`` kick axis)."""
    return f"{pt['drive']:g}{unit}" + (f" kick {pt['kick_frac']:g}" if "kick_frac" in pt else "")


def timed_run(cfg: QrtfConfig, w, pt: QrtfPoint, targets, vpn, dt: float, batch: int, filt: bool):
    """The engine at ``pt`` and the wall time (s) of its ``model_ms`` after ``warmup_ms`` untimed.

    With ``filt``, a held random current (SD ``fe_current_sd_mv``, a new frame every ``frame_ms``, copied
    from the host as the D1 chain does) enters g of every VPN through the 5 ms synaptic filter each step
    (``scripts/run_d1_gates.py`` ``run_core``); without it the core steps alone.
    """
    dev = torch.device(cfg.device)
    cuda = dev.type == "cuda"
    n_warm, n = round(cfg.warmup_ms / dt), round(cfg.model_ms / dt)
    spf = round(cfg.frame_ms / dt)
    eng = driven_engine(
        w,
        pt.gain_mv,
        pt.drive,
        pt.value,
        targets,
        dt_ms=dt,
        n_steps=n_warm + n,
        batch=batch,
        seed=cfg.seed,
        device=cfg.device,
    )
    a = dt / eng.params.tau_ms
    n_frames = -(-(n_warm + n) // spf)
    rng = np.random.default_rng(cfg.seed)
    frames = rng.normal(0.0, cfg.fe_current_sd_mv, (n_frames, batch, vpn.numel())).astype(np.float32)
    if cuda:
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = 0.0
    for k in range(n_warm + n):
        if k == n_warm:
            if cuda:
                torch.cuda.synchronize(dev)
            eng.reset_recording()
            t0 = time.perf_counter()
        if filt:
            if k % spf == 0:
                x = torch.as_tensor(frames[k // spf], device=dev) * a
            eng.g[:, vpn] += x
        eng.step(1)
    if cuda:
        torch.cuda.synchronize(dev)
    return eng, time.perf_counter() - t0


def qrtf(cfg: QrtfConfig, run: Run, core, w) -> dict[str, Any]:
    """qRTF of the core per operating point, dt, batch and front-end filter off or on (``timed_run``)."""
    dev = torch.device(cfg.device)
    vpn_mask = core["superclass"].fillna("").str.removesuffix("_tbc").eq("visual_projection").to_numpy()
    vpn = torch.as_tensor(np.flatnonzero(vpn_mask), device=dev)
    out = []
    for pt, dt, batch, filt in itertools.product(cfg.points, cfg.dts, cfg.batches, (False, True)):
        eng, wall = timed_run(cfg, w, pt, drive_targets(pt.drive, core["superclass"]), vpn, dt, batch, filt)
        n = round(cfg.model_ms / dt)
        q = wall / (cfg.model_ms / 1000.0)
        rate = float(eng.rates_hz().mean())
        peak = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else float("nan")
        del eng
        out.append(
            {
                "drive": pt.drive,
                "gain_mv": pt.gain_mv,
                "value": pt.value,
                "dt_ms": dt,
                "batch": batch,
                "filter": filt,
                "qrtf": q,
                "qrtf_passes": bool(q <= QRTF_MAX),
                "ms_per_step": 1000.0 * wall / n,
                "mean_rate_hz": rate,
                "gpu_peak_gb": peak,
            }
        )
        log(
            f"qrtf {pt.drive} {pt.gain_mv:g}/{pt.value:g} dt {dt:g} batch {batch} filter {filt}: "
            f"qRTF {q:.3f} ({1000 * wall / n:.3f} ms/step), mean {rate:.2f} Hz, GPU peak {peak:.2f} GB"
        )
        key = f"{pt.drive}_{pt.gain_mv:g}_{pt.value:g}_dt{dt:g}_b{batch}_{'filter' if filt else 'core'}"
        run.metric("qrtf." + key.replace(".", "p"), q)
    return {"device": cfg.device, "rows": out}


WEIGHT_DTYPES = {"float32": None, "bfloat16": torch.bfloat16, "float16": torch.float16}


def option_engine(
    cfg: ThroughputConfig,
    opt: ThroughputOption,
    w,
    pt: QrtfPoint,
    targets,
    dt,
    batch,
    n_steps,
    cap,
    chunk=100,
):
    """The spiking engine of ``opt`` at ``pt`` (``driven_engine``); ``cap`` = (max_spikes, max_edges)."""
    kw: dict[str, Any] = {}
    if opt.engine == "syncfree":
        if opt.compile_step:
            torch._dynamo.reset()  # a fresh compile per engine; the cache limit would fall back to eager
        kw = {
            "cls": SyncFreeCSREngine,
            "max_spikes": cap[0],
            "max_edges": cap[1],
            "chunk_steps": chunk,
            "cuda_graph": opt.cuda_graph,
            "compile_step": opt.compile_step,
            "weight_dtype": WEIGHT_DTYPES[opt.weight_dtype],
        }
    return driven_engine(
        w,
        pt.gain_mv,
        pt.drive,
        pt.value,
        targets,
        dt_ms=dt,
        n_steps=n_steps,
        batch=batch,
        seed=cfg.seed,
        device=cfg.device,
        **kw,
    )


def with_capacity(cfg: ThroughputConfig, dt: float, batch: int, run_fn):
    """``run_fn(cap)`` from the configured capacity (per trial at dt 1 ms, scaled by dt and batch),
    doubled until no step overflows; returns its result and the capacity used."""
    scale = batch * max(dt, 0.1)
    cap = (max(64, round(cfg.max_spikes * scale)), max(1024, round(cfg.max_edges * scale)))
    while True:
        try:
            return run_fn(cap), cap
        except RuntimeError as err:
            if "capacity" not in str(err):
                raise
            log(f"capacity {cap} exceeded; doubling")
            cap = (2 * cap[0], 2 * cap[1])


def timed_option(cfg: ThroughputConfig, eng, dt: float, filt: bool, vpn) -> list[float]:
    """Wall times (s) of ``repeats`` consecutive windows of ``model_ms`` after ``warmup_ms`` untimed, as
    ``timed_run``; the sync-free engine steps a chunk at a time and takes the front-end current through
    ``g_drive``."""
    dev = torch.device(cfg.device)
    n_warm, n = round(cfg.warmup_ms / dt), round(cfg.model_ms / dt)
    spf = round(cfg.frame_ms / dt)
    chunked = isinstance(eng, SyncFreeCSREngine)
    step = eng.chunk_steps if chunked else 1
    a = dt / eng.params.tau_ms
    rng = np.random.default_rng(cfg.seed)
    total = n_warm + cfg.repeats * n
    frames = rng.normal(0.0, cfg.fe_current_sd_mv, (-(-total // spf), eng.batch, vpn.numel()))
    walls, t0 = [], 0.0
    for k in range(0, total + 1, step):
        if k >= n_warm and (k - n_warm) % n == 0:
            eng.spike_counts()  # the last read-back of the window
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            if k > n_warm:
                walls.append(time.perf_counter() - t0)
            else:
                eng.reset_recording()
            t0 = time.perf_counter()
        if k == total:
            break
        if filt and k % spf == 0:
            x = torch.as_tensor(frames[k // spf], dtype=eng.dtype, device=dev) * a
            if chunked:
                eng.g_drive[:, vpn] = x
        if filt and not chunked:
            eng.g[:, vpn] += x
        eng.step(step)
    return walls


def timed_point(cfg, opt, w, pt, targets, dt, batch, filt, vpn, cap) -> tuple[list[float], float]:
    """Wall times of ``timed_option`` and the mean rate for one engine of ``opt`` at capacity ``cap``."""
    n_steps = round((cfg.warmup_ms + cfg.repeats * cfg.model_ms) / dt)
    chunk = math.gcd(100, round(cfg.frame_ms / dt)) if filt else 100  # a frame holds whole chunks
    eng = option_engine(cfg, opt, w, pt, targets, dt, batch, n_steps, cap, chunk)
    return timed_option(cfg, eng, dt, filt, vpn), float(eng.rates_hz().mean())


def gpu_busy_pct() -> float:
    """Utilisation of the visible GPU by every process, from nvidia-smi (the other users' load)."""
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
    q = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-i", gpu]
    try:
        return float(subprocess.run(q, capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, ValueError, subprocess.CalledProcessError):
        return float("nan")


def shadow_for(cfg: ThroughputConfig, w, pt: QrtfPoint, targets, step_ms: float, batch: int) -> RateShadow:
    """The rate shadow at ``pt``: the constant drive as current, the Poisson drives as kick rates."""
    rs = RateShadow(
        w, replace(LIFParams(), w_syn_mv=pt.gain_mv), dt_ms=step_ms, batch=batch, device=cfg.device
    )
    x = pt.value * targets.astype(np.float64)
    rs.set_input(**({"current_mv": x} if pt.drive == "constant" else {"kick_rate_hz": x}))
    return rs


def throughput_rows(cfg: ThroughputConfig, run: Run, core, w, vpn) -> list[dict[str, Any]]:
    """qRTF per option, point, dt (the shadow: its own step), batch and front-end filter off or on."""
    dev = torch.device(cfg.device)
    rows = []
    for opt, pt, batch in itertools.product(cfg.options, cfg.points, cfg.batches):
        targets = drive_targets(pt.drive, core["superclass"])
        if opt.engine == "rate_shadow":
            combos = [(opt.step_ms, False)]
        else:
            combos = list(itertools.product(cfg.dts, (False, True)))
        for dt, filt in combos:
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            cap, busy = None, gpu_busy_pct()
            if opt.engine == "rate_shadow":
                rs = shadow_for(cfg, w, pt, targets, dt, batch)
                rs.step(round(cfg.warmup_ms / dt))
                walls = []
                for _ in range(cfg.repeats):
                    rs.wall_s = 0.0
                    rs.step(round(cfg.model_ms / dt))
                    walls.append(rs.wall_s)
                rate = float(rs.rates_hz().mean())
            else:
                go = partial(timed_point, cfg, opt, w, pt, targets, dt, batch, filt, vpn)
                (walls, rate), cap = with_capacity(cfg, dt, batch, go)
            wall = float(np.median(walls))
            q = wall / (cfg.model_ms / 1000.0)
            n = round(cfg.model_ms / dt)
            peak = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else float("nan")
            row = {
                "option": opt.name,
                "drive": pt.drive,
                "gain_mv": pt.gain_mv,
                "value": pt.value,
                "dt_ms": dt,
                "batch": batch,
                "filter": filt,
                "qrtf_s1": q,
                "qrtf_s1_windows": [x / (cfg.model_ms / 1000.0) for x in walls],
                "qrtf_s3": q / 3.0,
                "passes_s1": bool(q <= QRTF_MAX),
                "passes_s3": bool(q / 3.0 <= QRTF_MAX),
                "ms_per_step": 1000.0 * wall / n,
                "mean_rate_hz": rate,
                "gpu_peak_gb": peak,
                "capacity": list(cap) if cap and opt.engine == "syncfree" else None,  # the others ignore it
                "gpu_busy_before_pct": busy,
            }
            rows.append(row)
            windows = ", ".join(f"{x:.3f}" for x in row["qrtf_s1_windows"])
            log(
                f"{opt.name} {pt.drive} {pt.gain_mv:g}/{pt.value:g} dt {dt:g} batch {batch} filter {filt}: "
                f"qRTF {q:.3f} ({row['ms_per_step']:.4f} ms/step; windows {windows}), "
                f"mean {rate:.2f} Hz, GPU peak {peak:.2f} GB, GPU busy before {busy:g}%"
            )
            key = f"{opt.name}_{pt.drive}_{pt.value:g}_dt{dt:g}_b{batch}_{'filter' if filt else 'core'}"
            run.metric("qrtf." + key.replace(".", "p"), q)
    return rows


def fixture_parity(cfg: ThroughputConfig) -> list[dict[str, Any]]:
    """Each option on the committed male-cns fixture against Brian2 at 0.1 ms (docs/04 E1 table), under
    the tests' heterogeneous constant current (``fixture_trials`` trials of ``fixture_ms``)."""
    from flybrain.connectome.fixture import FIXTURE_DIR, FIXTURE_MANIFEST
    from flybrain.core.brian2_reference import Brian2ReferenceEngine

    w = as_signed_csr(load_malecns(FIXTURE_DIR, manifest=FIXTURE_MANIFEST, verify=True))
    b, n = cfg.fixture_trials, w.shape[0]
    cur = np.random.default_rng(3).uniform(*cfg.fixture_current_mv, size=(b, n))
    ref = Brian2ReferenceEngine(w, LIFParams(), dt_ms=0.1, batch=b, seed=1)
    ref.set_input(current_mv=cur)
    ref.step(round(cfg.fixture_ms / 0.1))
    out = []
    for opt in cfg.options:
        for dt in [opt.step_ms] if opt.engine == "rate_shadow" else cfg.dts:
            if opt.engine == "rate_shadow":
                rs = RateShadow(w, LIFParams(), dt_ms=dt, batch=b, device=cfg.device)
                rs.set_input(current_mv=cur)
                rs.step(round(cfg.shadow_settle_ms / rs.dt_ms))
                rates = rs.rates_hz()
            else:
                kw = {}
                if opt.engine == "syncfree":
                    kw = {
                        "max_spikes": 64 * b,
                        "max_edges": 1 << 16,
                        "cuda_graph": opt.cuda_graph,
                        "compile_step": opt.compile_step,
                        "weight_dtype": WEIGHT_DTYPES[opt.weight_dtype],
                    }
                    torch._dynamo.reset()
                cls = SyncFreeCSREngine if opt.engine == "syncfree" else TorchCSREngine
                eng = cls(w, LIFParams(), dt_ms=dt, batch=b, seed=1, device=cfg.device, **kw)
                eng.set_input(current_mv=cur)
                eng.step(round(cfg.fixture_ms / dt))
                rates = eng.rates_hz()
            res = rate_parity(ref.rates_hz(), rates)
            out.append({"option": opt.name, "dt_ms": dt, **asdict(res), "passed": res.passed})
            log(f"fixture parity {opt.name} dt {dt:g}: {res.summary()}")
    return out


def core_parity(cfg: ThroughputConfig, run: Run, core, w) -> dict[str, Any]:
    """Every option on the full core at ``parity_point`` against the default engine at dt 0.1 ms (rates
    over ``parity_record_ms`` after ``warmup_ms``, ``parity_batch`` trials), with per-superclass rate
    correlation and means for the rate shadow."""
    pt, b = cfg.parity_point, cfg.parity_batch
    targets = drive_targets(pt.drive, core["superclass"])
    sc = core["superclass"].fillna("unknown").to_numpy()

    def spiking(opt, dt):
        n_warm, n_rec = round(cfg.warmup_ms / dt), round(cfg.parity_record_ms / dt)

        def go(cap):
            eng = option_engine(cfg, opt, w, pt, targets, dt, b, n_warm + n_rec, cap)
            eng.step(n_warm)
            eng.reset_recording()
            eng.step(n_rec)
            return eng.rates_hz().mean(axis=0)

        return with_capacity(cfg, dt, b, go)[0]

    default = next(o for o in cfg.options if o.engine == "torch_csr")
    ref = spiking(default, 0.1)
    out: dict[str, Any] = {"reference": f"{default.name} dt 0.1 ms", "rows": [], "shadow_superclasses": {}}
    for opt in cfg.options:
        if opt.engine == "rate_shadow":
            rs = shadow_for(cfg, w, pt, targets, opt.step_ms, 1)
            rs.step(round(cfg.shadow_settle_ms / rs.dt_ms))
            tests = {opt.step_ms: rs.rates_hz()[0]}
        else:
            tests = {dt: ref if (opt is default and dt == 0.1) else spiking(opt, dt) for dt in cfg.dts}
        for dt, rates in tests.items():
            res = rate_parity(ref, rates)
            out["rows"].append({"option": opt.name, "dt_ms": dt, **asdict(res), "passed": res.passed})
            log(f"core parity {opt.name} dt {dt:g}: {res.summary()}")
            if opt.engine == "rate_shadow":
                out["shadow_superclasses"][f"{opt.name}"] = per_superclass(ref, rates, sc)
                run.figure(parity_scatter, ref, rates, name=f"core-parity-{opt.name}")
    return out


def per_superclass(ref: np.ndarray, test: np.ndarray, sc: np.ndarray) -> dict[str, Any]:
    """Per superclass: neurons, mean rates and Pearson r over its neurons (NaN if either is constant)."""
    out = {}
    for name in sorted(set(sc)):
        m = sc == name
        a, b = ref[m], test[m]
        r = float(np.corrcoef(a, b)[0, 1]) if m.sum() > 1 and a.std() > 0 and b.std() > 0 else float("nan")
        out[name] = {"n": int(m.sum()), "ref_hz": float(a.mean()), "test_hz": float(b.mean()), "r": r}
    return out


def qrtf_options(rows: list[dict[str, Any]], *, theme: str):
    """qRTF at s = 1 per option (batch 1, core only, first point), dt 1 and 0.1 ms; the shadow at its step."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 7.0, 4.6)
        ax = fig.subplots()
        first = (rows[0]["drive"], rows[0]["value"])
        sel = [r for r in rows if r["batch"] == 1 and not r["filter"] and (r["drive"], r["value"]) == first]
        names = list(dict.fromkeys(r["option"] for r in sel))
        dts = sorted({r["dt_ms"] for r in sel})
        for i, dt in enumerate(dts):
            pts = [(names.index(r["option"]), r["qrtf_s1"]) for r in sel if r["dt_ms"] == dt]
            ys, xs = zip(*pts, strict=True)
            ax.scatter(
                xs,
                ys,
                color=series_color(i, theme),
                marker=MARKERS[i],
                s=60,
                label=f"dt {dt:g} ms",
                zorder=3,
                edgecolors=p.surface,
            )
        ax.set_xscale("log")
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
        for v, label in (
            (QRTF_MAX, "0.1 at s = 1"),
            (3 * QRTF_MAX, "0.1 at s = 3"),
        ):  # labels in the top margin
            ax.axvline(v, color=p.ink, lw=1.0, ls=(0, (5, 3)), zorder=4)
            ax.text(v, 1.01, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
        ax.set_xlabel("qRTF, wall-clock s per model s (core only; s = 1)")
        ax.legend(loc="lower right")
        ax.set_title(
            f"Core throughput options, {first[0]} {first[1]:g}, batch 1 (docs/04 E1 item 5)",
            fontsize=10,
            pad=16,
        )
    return fig


def throughput(cfg: ThroughputConfig, run: Run, core, w) -> dict[str, Any]:
    vpn_mask = core["superclass"].fillna("").str.removesuffix("_tbc").eq("visual_projection").to_numpy()
    vpn = torch.as_tensor(np.flatnonzero(vpn_mask), device=torch.device(cfg.device))
    out: dict[str, Any] = {"device": cfg.device, "fixture": fixture_parity(cfg)}
    out["core_parity"] = core_parity(cfg, run, core, w)
    out["rows"] = throughput_rows(cfg, run, core, w, vpn)
    run.figure(qrtf_options, out["rows"], name="qrtf-options")
    return out


def core_summary(core, w=None) -> dict[str, Any]:
    """Neuron, edge and superclass counts of the core (edges only when its weights are given)."""
    out: dict[str, Any] = {
        "neurons": len(core),
        "inhibitory_neurons": int((core["sign"] < 0).sum()),
        "histamine_neurons": int((core["nt"] == "histamine").sum()),
        "superclasses": {k: int(v) for k, v in core["superclass"].value_counts().items()},
    }
    if w is not None:
        out |= {"edges": int(w.nnz), "synapses": int(abs(w.data).sum())}
    return out


def select_instances(sel: InstanceSet) -> list[Path]:
    """The male-cns instance directory of each (rung, seed) in ``sel`` (seed 0 only for the identity);
    exactly one must exist per pair."""
    found: dict[tuple[str, int], list[Path]] = {}
    for rung in sel.rungs:
        for m in sorted((LADDER_ROOT / rung).glob("*/manifest.yaml")):
            doc = yaml.safe_load(m.read_text(encoding="utf-8"))
            male_cns = "dataset" not in doc["sources"]  # FlyWire instances name their dataset
            if (
                male_cns
                and doc["sources"]["tie_rule"] == sel.tie_rule
                and doc["generator"] == generator_version(rung)
            ):
                found.setdefault((rung, doc["seed"]), []).append(m.parent)
    want = [(r, s) for r in sel.rungs for s in ([0] if r == "identity" else sel.seeds)]
    bad = [k for k in want if len(found.get(k, [])) != 1]
    if bad:
        raise SystemExit(f"grid: not exactly one instance for (rung, seed) {bad}")
    return [found[k][0] for k in want]


def read_instances(paths: list[Path]) -> tuple[list[tuple[str, Path]], dict[str, list[str]], dict[str, Any]]:
    """Instance names and paths grouped by tie rule (identity first), their rung/tie-rule groups and their
    provenance entries for the run's sources; the identity instance (the connectome) is required."""
    docs = [(p, yaml.safe_load((p / "manifest.yaml").read_text(encoding="utf-8"))) for p in paths]
    docs.sort(key=lambda item: (item[1]["sources"]["tie_rule"], item[1]["rung"] != "identity"))
    instances: list[tuple[str, Path]] = []
    groups: dict[str, list[str]] = {}
    sources: dict[str, Any] = {}
    for p, doc in docs:
        tie = doc["sources"]["tie_rule"]
        name = f"{doc['rung']}-{doc['id']}"
        instances.append((name, p))
        groups.setdefault(f"{doc['rung']}/{tie}", []).append(name)
        sources[f"instance:{name}"] = {
            "path": str(p.resolve()),
            "generator": doc["generator"],
            "edges_content_sha256": doc["edges_content_sha256"],
            "source_sha256": doc["source_sha256"],
            "tie_rule": tie,
        }
    if not any(g.startswith("identity/") for g in groups):
        raise SystemExit("grid: give the identity instance (the connectome) among --instances")
    return instances, groups, sources


# -- the grid with the front end on (mode ``frontend``) --------------------------------------------------


class FrontendGridConfig(RunConfig):
    """experiments/E1_engine_gate/regime_frontend.yaml: the Poisson grid with cached nominal VPN currents
    into the VPNs at a fixed g_fe, on the GPU engine step."""

    weights_variant: str
    input_map: str
    input_map_anatomy: str = Field(pattern=r"^[0-9a-f]{64}$")
    band_hz: tuple[float, float]
    gains_mv: list[float] = Field(min_length=1)
    rates_hz: list[float] = Field(min_length=1)
    warmup_ms: float = Field(ge=0)
    record_ms: float = Field(gt=0)
    echo_window_ms: float = Field(gt=0)
    instances: InstanceSet
    caches: list[str] = Field(min_length=1)  # front-end cache directories, one per episode
    first_frame: int = Field(ge=1)
    g_fe: float = Field(gt=0)
    drive_only_results: str  # the drive-only grid of the same instances (results.yaml)
    # Poisson kicks as fractions of rest to threshold (PI decision 58), an axis beside gain and rate; None:
    # Shiu's kick only
    kick_fracs: list[PositiveFloat] | None = Field(default=None, min_length=1)


def fe_columns(cfg: FrontendGridConfig) -> list[tuple[float | None, float]]:
    """The grid's (kick fraction, rate) columns, kick-major: rate 0 has no kicks, so it runs once, with no
    fraction (None); without ``kick_fracs`` every rate has None (Shiu's kick), as before the axis."""
    return list(
        dict.fromkeys((None if r == 0 else k, r) for k in cfg.kick_fracs or [None] for r in cfg.rates_hz)
    )


def fe_stand_ins(cfg: FrontendGridConfig) -> list[str]:
    """The stand-ins of a front-end grid run, naming the config's g_fe and GPU step (not part of the key)."""
    kicks = (
        []
        if cfg.kick_fracs is None
        else [f"Poisson kicks of {', '.join(f'{k:g}' for k in cfg.kick_fracs)} of rest to threshold (7 mV; "
              "a sub-threshold background, PI decision 58)"]
    )  # fmt: skip
    return [
        "Poisson background (rate on the grid; the pilot's 2 Hz at gain 0.06875 mV calibrated g_fe)",
        *kicks,
        band_label(cfg.band_hz),
        f"g_fe {cfg.g_fe:g} from the config (PI decision 20: 0.05, the sprint 8 GPU pilot's 30 Hz target)",
        "tie rule ties_fixed", "no synapse threshold", "histamine excitatory", "s = 1", "units off",
        "N3c as the type-level rung (change share 0.82)",
        f"the {cfg.step} GPU engine step with rate-level parity",
        "16-room batch 20261009T083448Z as pilot material (nominal currents of e00 and e01)",
    ]  # fmt: skip


def fe_currents(cfg: FrontendGridConfig, vpn_ids: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Held currents (episodes, frames, n_vpn) of the recorded window, frame k - 1 applied in frame k (the
    warm-up holds the frame before it), and the cache provenance."""
    from flybrain.openloop import cache

    n = round(cfg.record_ms / states.FRAME_MS)
    out, src = [], {}
    for p in cfg.caches:
        arrays, doc = cache.read(REPO_ROOT / p, mmap=True)
        if doc["vpn_ids_sha256"] != hashlib.sha256(vpn_ids.astype("<i8").tobytes()).hexdigest():
            raise SystemExit(f"{p}: VPN order differs from the input map")
        held = states.held(arrays["currents"], arrays["grey_current"])
        out.append(held[cfg.first_frame : cfg.first_frame + n])
        src[f"cache:{p}"] = {"files": doc["files"], "condition": doc["sources"]["condition"]}
    return np.stack(out), src


def fe_point(
    w, gain: float, kick, rate: float, cur: np.ndarray, vpn_idx, dn_idx, cfg, **kw
) -> dict[str, Any]:
    """One grid point (kicks of fraction ``kick``, None: Shiu's): rows (episode, initial state a or b), the
    same Poisson events in every row and the same pair of initial states for every episode. Returns
    per-neuron counts and DN features per row."""
    n_ep, n_t = cur.shape[:2]
    warm = round(cfg.warmup_ms / cfg.dt)
    n_steps = warm + n_t * round(states.FRAME_MS / cfg.dt)
    targets = np.ones(w.shape[0], dtype=bool)
    eng = driven_engine(
        w, gain, "poisson", rate, targets, dt_ms=cfg.dt, n_steps=n_steps, seed=cfg.seed, batch=2 * n_ep,
        kick_frac=kick, **kw,
    )  # fmt: skip
    eng.v[2:] = eng.v[:2].repeat(n_ep - 1, 1)
    feats, counts = states.run_frames(eng, np.repeat(cur, 2, axis=0), vpn_idx, dn_idx, cfg.g_fe, warm)
    return {"counts": counts, "feats": feats}


def gpu_point(w, gain, kick, rate, cur, vpn_idx, dn_idx, cfg, cap: list[int]) -> dict[str, Any]:
    """``fe_point`` on the graph-captured GPU step of ``cfg.step``; ``cap`` (one item, kept between calls)
    doubles until no step overflows."""
    import torch._inductor.config

    while True:
        gc.collect()  # the compiled step holds its engine in a cycle: free the last one's GPU memory now
        torch._dynamo.reset()  # a fresh compile per engine, as the open-loop pilot
        torch._inductor.config.compile_threads = 1
        kw = states.gpu_step(2 * len(cur), cfg.dt, cap[0], cfg.step)
        try:
            return fe_point(w, gain, kick, rate, cur, vpn_idx, dn_idx, cfg, **kw)
        except RuntimeError as err:
            if "capacity" not in str(err) or cap[0] >= 64:
                raise
            cap[0] *= 2
            log(f"capacity x{cap[0] // 2} exceeded; doubling")


def fe_echo(feats: np.ndarray, warmup_ms: float, window_ms: float) -> dict[str, Any]:
    """docs/04 1.9 item 4 per episode on the frame-sampled DN features of its rows a and b (z-scored per DN
    over both, SD floored at 1 Hz): passes if the RMS difference falls below 5% of the SD by ``window_ms``
    from the start (warm-up included) and stays there; it passes only if every episode passes."""
    rows = []
    for a, b in zip(feats[0::2], feats[1::2], strict=True):
        r = np.stack([a, b]).astype(np.float64)
        z = (r - r.mean(axis=(0, 1))) / np.maximum(r.std(axis=(0, 1)), ECHO_SD_FLOOR_HZ)
        rms = np.sqrt(((z[0] - z[1]) ** 2).mean(axis=1))
        above = np.flatnonzero(rms >= ECHO_TOL)
        converged = above.size == 0 or above[-1] < rms.size - 1
        settle = warmup_ms + (0.0 if above.size == 0 else float((above[-1] + 1) * states.FRAME_MS))
        rows.append(
            {
                "settle_ms": settle if converged else None,
                "passes": bool(converged and settle <= window_ms),
                "rms_final": float(rms[-1]),
                "rms_median_last_half": float(np.median(rms[rms.size // 2 :])),
            }
        )
    return {"passes": all(r["passes"] for r in rows), "episodes": rows}


def fe_summary(rec: dict[str, Any], cfg, sc, vpn_idx, dn_idx) -> tuple[np.ndarray, dict[str, Any]]:
    """Rates (Hz) of the state-a rows pooled over episodes, their point summary, the DN-pool and VPN rates
    and the echo-state outcome."""
    counts = rec["counts"][0::2]
    rates = counts.sum(0) / (len(counts) * cfg.record_ms / 1000.0)
    return rates, {
        **point_summary(rates, sc, cfg.band_hz),
        "dn_rate_hz": float(rates[dn_idx].mean()),
        "vpn_rate_hz": float(rates[vpn_idx].mean()),
        "echo_state": fe_echo(rec["feats"], cfg.warmup_ms, cfg.echo_window_ms),
    }


def fe_sweep(cfg, w, name: str, cur, sc, vpn_idx, dn_idx, cap) -> tuple[np.ndarray, list[list[dict]]]:
    """Every (gain, column) point on ``w`` with the currents (``fe_columns``): rates (gains, columns,
    neurons) and point summaries in rows by gain."""
    cols = fe_columns(cfg)
    rates = np.zeros((len(cfg.gains_mv), len(cols), len(sc)), dtype=np.float32)
    rows = []
    for i, g in enumerate(cfg.gains_mv):
        row = []
        for j, (k, d) in enumerate(cols):
            t0 = time.perf_counter()
            rates[i, j], pt = fe_summary(
                gpu_point(w, g, k, d, cur, vpn_idx, dn_idx, cfg, cap), cfg, sc, vpn_idx, dn_idx
            )
            kick = {} if k is None else {"kick_frac": k}  # none for Shiu's kick: results keep their keys
            row.append({"gain_mv": g, "drive": d, **kick, "wall_s": time.perf_counter() - t0, **pt})
            log(
                f"{name} gain {g:g} rate {point_label(row[-1], ' Hz')}: {pt['n_in_band']}/"
                f"{pt['n_superclasses']} in band, "
                f"{100 * pt['frac_above_100hz']:.2f}% > 100 Hz, mean {pt['mean_rate_hz']:.2f} Hz, DN "
                f"{pt['dn_rate_hz']:.2f} Hz, VPN {pt['vpn_rate_hz']:.1f} Hz, "
                f"echo {pt['echo_state']['passes']} ({time.perf_counter() - t0:.0f} s, cap x{cap[0]})"
            )
        rows.append(row)
    return rates, rows


def fe_drive_alone(cfg, cur, sc, vpn_idx, dn_idx, cap) -> tuple[np.ndarray, list[dict]]:
    """``fe_sweep`` with no recurrence: the rate per neuron that the Poisson kicks and the front end set
    alone at every gain, and flat rows with gain_mv. The compiled step needs an edge: one of 1e-30
    synapses."""
    n = len(sc)
    w0 = as_signed_csr(sp.csr_matrix(([1e-30], ([0], [1])), shape=(n, n)))
    rates, rows = fe_sweep(cfg, w0, "alone", cur, sc, vpn_idx, dn_idx, cap)
    return rates, [{k: v for k, v in pt.items() if k != "wall_s"} for row in rows for pt in row]


def alone_at_best(nets: dict[str, Any], alone_rows: list[dict]) -> dict[str, float]:
    """Superclasses in band with the drive alone at each network's best gain, rate and kick."""
    by_point = {point_key(pt): pt["frac_in_band"] for pt in alone_rows}
    return {n: by_point[point_key(net["best"])] for n, net in nets.items()}


def point_key(pt: dict) -> tuple:
    return pt["gain_mv"], pt["drive"], pt.get("kick_frac")


def fe_network(cfg, run: Run, core, w, name: str, cur, vpn_idx, dn_idx, alone, drive_only) -> dict[str, Any]:
    """Every (gain, rate) point on one network with the front end on, its best point against the drive alone
    with the currents, and against the best point of the drive-only grid."""
    sc = core["superclass"]
    rates, rows = fe_sweep(cfg, w, name, cur, sc, vpn_idx, dn_idx, [1])
    cols = fe_columns(cfg)
    kicks = {} if cfg.kick_fracs is None else {"kick_frac": [np.nan if k is None else k for k, _ in cols]}
    np.savez_compressed(
        run.out / f"rates_frontend_{name}.npz", rates=rates, gains_mv=cfg.gains_mv,
        rates_hz=[d for _, d in cols], **kicks, neuron_id=core["neuron_id"].to_numpy(),
    )  # fmt: skip
    best = best_point([pt for row in rows for pt in row])
    i, j = cfg.gains_mv.index(best["gain_mv"]), cols.index((best.get("kick_frac"), best["drive"]))
    r, a = rates[i, j], alone[i, j]  # the drive alone at the best point's gain and rate
    net = {
        "passes": any(pt["passes"] for row in rows for pt in row),
        "best": best,
        "echo_state": best["echo_state"],
        "echo_points_passing": sum(pt["echo_state"]["passes"] for row in rows for pt in row),
        "best_vs_drive_alone": {
            "frac_neurons_at_drive_alone_rate": float((r == a).mean()),
            "frac_neurons_above_drive_alone_rate": float((r > a).mean()),
        },
        "drive_only": drive_only,
        "grid": rows,
    }
    for k, v in (
        ("passes", float(net["passes"])),
        ("best_frac_in_band", best["frac_in_band"]),
        ("best_frac_above_100hz", best["frac_above_100hz"]),
        ("best_dn_rate_hz", best["dn_rate_hz"]),
        ("echo_passes", float(best["echo_state"]["passes"])),
        ("best_frac_at_drive_alone_rate", net["best_vs_drive_alone"]["frac_neurons_at_drive_alone_rate"]),
    ):
        run.metric(f"frontend.{name}.{k}", v)
    title = (
        f"{name}, front end on, best point ({best['gain_mv']:g} mV, {point_label(best, ' Hz')}; "
        f"{band_label(cfg.band_hz)})"
    )
    run.figure(
        rates_by_group,
        superclass_rates(r, sc),
        band=cfg.band_hz,
        title=title,
        name=f"rates_by_superclass_{name}",
    )
    for k in cfg.kick_fracs or [None]:  # one map per kick fraction, rate 0 in each
        mine = [j for j, (kk, d) in enumerate(cols) if kk == k or d == 0]
        sub = [[row[j] for j in mine] for row in rows]  # this fraction's verdict, not the network's
        run.figure(
            in_band_heatmap,
            f"{name}, front end on" + ("" if k is None else f", kicks {k:g} of rest to threshold"),
            {**net, "grid": sub, "passes": any(pt["passes"] for r in sub for pt in r)},
            cfg.gains_mv,
            [cols[j][1] for j in mine],
            "poisson",
            band=cfg.band_hz,
            name=f"grid_in_band_{name}" + ("" if k is None else f"_kick{k:g}"),
        )
    return net


def drive_only_best(path: Path) -> dict[str, dict[str, Any]]:
    """Best point, its DN rate and echo state per network of a drive-only grid (``grid`` mode results),
    with the band that grid was scored at (its in-band counts are on that band, not the caller's)."""
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    keys = ("gain_mv", "drive", "n_in_band", "frac_in_band", "frac_above_100hz", "mean_rate_hz")
    band = [float(b) for b in doc["band_hz"]]
    return {
        n: {
            "band_hz": band,
            **{k: net["best"][k] for k in keys},
            "dn_rate_hz": net["echo_state"]["dn_rate_hz"],  # two runs of echo_run_ms at the best point
            "echo_passes": net["echo_state"]["passes"],
        }
        for n, net in doc["grid"]["poisson"].items()
    }


def best_shift(nets: dict[str, Any], groups: dict[str, list[str]], *, band: tuple[float, float], theme: str):
    """Per rung: superclasses in band and neurons above 100 Hz at the best point, front end on (filled, at
    ``band``) against the drive-only grid (open, at the band that grid was scored at)."""
    off_band = {tuple(nets[n]["drive_only"]["band_hz"]) for ns in groups.values() for n in ns}
    with theme_context(theme) as p:
        fig = new_figure(theme, 9.0, 4.6)
        axes = fig.subplots(1, 2)
        jitter = np.random.default_rng(0)
        for k, names in enumerate(groups.values()):
            x = k + jitter.uniform(-0.15, 0.15, len(names))
            for ax, key in zip(axes, ("frac_in_band", "frac_above_100hz"), strict=True):
                on = [100 * nets[n]["best"][key] for n in names]
                off = [100 * nets[n]["drive_only"][key] for n in names]
                ax.scatter(
                    x, off, facecolors="none", edgecolors=p.ink_secondary, linewidths=1.2, marker=MARKERS[1]
                )
                ax.scatter(x, on, color=p.series[0], marker=MARKERS[0])
        labels = [
            f"{g.split('/')[0]}\n{sum(nets[n]['passes'] for n in ns)}/{len(ns)} pass\n"
            f"echo {sum(nets[n]['echo_state']['passes'] for n in ns)}/{len(ns)}"
            for g, ns in groups.items()
        ]
        for ax in axes:
            ax.set_xticks(range(len(groups)), labels, fontsize=8)
            ax.set_xlim(-0.5, len(groups) - 0.5)
        axes[0].axhline(100 * REGIME_MIN_FRAC_IN_BAND, color=p.ink, lw=0.8, ls="--")
        axes[0].set_ylabel("superclasses in band at the best point (%)")
        axes[1].axhline(100 * REGIME_MAX_FRAC_ABOVE, color=p.ink, lw=0.8, ls="--")
        axes[1].set_ylabel("neurons above 100 Hz at the best point (%)")
        off = "; ".join(band_label(b) for b in sorted(off_band))
        same = off_band == {tuple(band)}
        axes[0].set_title(
            f"filled: front end on ({band_label(band)}); open: drive only ({off})"
            + ("" if same else "\nin-band shares on different bands, not comparable"),
            fontsize=9,
        )
        fig.suptitle(
            f"Best point with the cached VPN currents against the drive-only grid; {band_note(band)}",
            fontsize=9,
        )
    return fig


def frontend(
    cfg: FrontendGridConfig, run: Run, core, instances, groups, cur, vpn_idx, dn_idx
) -> dict[str, Any]:
    """The drive alone with the currents, then every instance's grid, the verdict per rung and the
    drive-only comparison."""
    sc = core["superclass"]
    torch.cuda.reset_peak_memory_stats()
    alone, alone_rows = fe_drive_alone(cfg, cur, sc, vpn_idx, dn_idx, [1])
    low = [pt for pt in alone_rows if pt["gain_mv"] == cfg.gains_mv[0]]  # the verdict's table: lowest gain
    drive_only = drive_only_best(REPO_ROOT / cfg.drive_only_results)
    nets = {}
    for name, path in instances:
        t0 = time.perf_counter()
        w, _ = instance_weights(path, core)
        log(f"{name}: loaded ({time.perf_counter() - t0:.0f} s)")
        nets[name] = fe_network(cfg, run, core, w, name, cur, vpn_idx, dn_idx, alone, drive_only[name])
        del w
    out = {
        "verdict": verdict(nets, groups, low),
        "drive_alone": alone_rows,
        "gpu_peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        "grid": nets,
    }
    for v, ok in out["verdict"]["drive_alone_passes"].items():
        run.metric(f"frontend.drive_alone.{v}.passes", float(ok))
    at_best = alone_at_best(nets, alone_rows)
    run.figure(rung_summary, nets, groups, at_best, "poisson", band=cfg.band_hz, name="rungs_frontend")
    run.figure(best_shift, nets, groups, band=cfg.band_hz, name="best_shift")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("bench", "grid", "qrtf", "frontend"))
    ap.add_argument(
        "--config", type=Path, help="default: regime_check.yaml (regime_check_qrtf.yaml for qrtf)"
    )
    ap.add_argument(
        "--instances", type=Path, nargs="*", default=[], help="ladder instance directories (grid)"
    )
    args = ap.parse_args(argv)
    name = "regime_check_qrtf.yaml" if args.mode == "qrtf" else "regime_check.yaml"
    config_path = args.config or REPO_ROOT / "experiments/E1_engine_gate" / name
    cfg = load_config(args.mode, config_path)
    device = cfg.device if isinstance(cfg, QrtfConfig) else "cuda" if args.mode == "frontend" else "cpu"
    log(f"torch threads {torch.get_num_threads()}, device {device}")

    t0 = time.perf_counter()
    graph = load_malecns(variant=cfg.weights_variant)
    t_load = time.perf_counter() - t0
    rss_load = peak_rss_gb()
    t0 = time.perf_counter()
    core = core_neurons(graph)
    w = connectome_weights(graph, core) if args.mode in ("bench", "qrtf") else None
    t_core = time.perf_counter() - t0
    log(f"loaded male-cns in {t_load:.0f} s; core {len(core):,} neurons; peak RSS {peak_rss_gb():.1f} GB")
    sources: dict[str, Any] = {"male-cns": dict(graph.sources)}
    del graph

    if args.mode == "grid":
        imap = load_input_map(REPO_ROOT / cfg.input_map, expect_anatomy=cfg.input_map_anatomy)
        dn_index = pd.Index(core["neuron_id"]).get_indexer(imap.table("dn_pool")["neuron_id"])
        if (dn_index < 0).any():
            raise SystemExit(f"{(dn_index < 0).sum()} DN-pool neurons are not core neurons")
        sources |= {"input_map": cfg.input_map, "input_map_anatomy": cfg.input_map_anatomy}
        paths = args.instances
        if not paths and isinstance(cfg, InstanceGridConfig):
            paths = select_instances(cfg.instances)
        instances, groups, instance_sources = read_instances(paths)
        sources |= instance_sources
    if args.mode == "frontend":
        imap = load_input_map(REPO_ROOT / cfg.input_map, expect_anatomy=cfg.input_map_anatomy)
        ids = pd.Index(core["neuron_id"])
        vpn_ids = np.sort(imap.table("vpn_neurons")["neuron_id"].to_numpy(np.int64))
        vpn_idx, dn_idx = ids.get_indexer(vpn_ids), ids.get_indexer(imap.table("dn_pool")["neuron_id"])
        if (vpn_idx < 0).any() or (dn_idx < 0).any():
            raise SystemExit("VPNs or DN-pool neurons outside the core")
        cur, cache_sources = fe_currents(cfg, vpn_ids)
        instances, groups, instance_sources = read_instances(select_instances(cfg.instances))
        drive_only = REPO_ROOT / cfg.drive_only_results
        sources |= {"input_map": cfg.input_map, "input_map_anatomy": cfg.input_map_anatomy, **cache_sources}
        sources |= {"drive_only_results": {"path": str(drive_only), "sha256": sha256_file(drive_only)}}
        sources |= instance_sources
    run = Run(cfg, args.mode, config_path, sources, device)

    results: dict[str, Any] = {
        "run": run.name,
        "mlflow_run_id": run.run_id,
        "hardware": run.card.provenance.hardware,
    }
    if args.mode == "bench":
        # engine tensors: float32 values, int64 indices
        csr_bytes = w.data.size * 4 + w.indices.size * 8 + w.indptr.size * 8
        build = {
            "load_s": t_load,
            "core_csr_s": t_core,
            "peak_rss_after_load_gb": rss_load,
            "peak_rss_after_core_gb": peak_rss_gb(),
            "engine_csr_gb": csr_bytes / 1e9,
        }
        results["core"] = core_summary(core, w)
        results["bench"] = bench(cfg, run, core, w, build)
    elif isinstance(cfg, ThroughputConfig):
        results["core"] = core_summary(core, w)
        results["throughput"] = throughput(cfg, run, core, w)
    elif args.mode == "qrtf":
        results["core"] = core_summary(core, w)
        results["qrtf"] = qrtf(cfg, run, core, w)
    elif args.mode == "frontend":
        results |= {
            "band_hz": list(cfg.band_hz),
            "band_note": band_note(cfg.band_hz),
            "stand_ins": fe_stand_ins(cfg),
        }
        results["core"] = core_summary(core)
        results |= frontend(cfg, run, core, instances, groups, cur, vpn_idx, dn_idx)
    else:
        results |= {
            "band_hz": list(cfg.band_hz),
            "band_note": band_note(cfg.band_hz),
            "dn_pool": int(dn_index.size),
        }
        results["core"] = core_summary(core)
        alone, alone_rows = drive_alone(cfg, core)
        nets = grid(cfg, run, core, instances, dn_index, alone)
        results["verdict"] = {drive: verdict(n, groups, alone_rows[drive]) for drive, n in nets.items()}
        results["drive_alone"] = alone_rows
        results["grid"] = nets
        for drive, n in nets.items():
            for v, ok in results["verdict"][drive]["drive_alone_passes"].items():
                run.metric(f"{drive}.drive_alone.{v}.passes", float(ok))
            by_value = {pt["drive"]: pt["frac_in_band"] for pt in alone_rows[drive]}
            at_best = {k: by_value[net["best"]["drive"]] for k, net in n.items()}
            run.figure(rung_summary, n, groups, at_best, drive, band=cfg.band_hz, name=f"rungs_{drive}")
    run.finish(results)
    log(f"done: {run.out / 'results.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
