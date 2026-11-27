"""D1 gates (b) to (d) through the whole chain: a smoke, not a gate decision (docs/04 E1).

    export PATH=$HOME/.local/bin:$PATH
    scripts/polite_run.sh -c 16 -m 64G -t d1-chain -- uv run --frozen --extra frontend python -I \\
        scripts/run_d1_gates.py --config experiments/D1_gates/gates_bcd.yaml

The gate (b)/(c) loom set and the gate (d) panoramas of ``experiments/D1_gates/stimuli.yaml`` are laid in
the world, rendered through the four fisheye models and sampled with the frozen input map's W, run through
the pinned flyvis member and turned into VPN currents I_k (column_to_vpn; then also with the LPi and Li
units). g_fe is set with every central-to-VPN edge cut (the VPNs alone, docs/05 2.5). The currents drive
the male-cns core (torch CSR, dt 1 ms; the connectome or the ``instances`` of the ladder; constant drive or
Poisson background) through its 5 ms synaptic filter, one 20 ms frame late, and the readouts are scored
against the docs/04 E1 rows with the docs/04 1.9 item 5 rule (a response counts only if it exceeds the
matched controls). Trials differ only in the core's initial state.
Model time throughout: the time-scaling factor s is not applied. With ``device: cuda`` flyvis runs on the GPU
and the core steps with the graph-captured sync-free step (flybrain.openloop.states.gpu_step; compiled, or
deterministic with ``step: deterministic``),
the frame's current in ``g_drive``; the stimuli of a set run as one batch (rows stimulus x trial), each
trial's initial state shared by every stimulus.

World stimuli: a disc is placed in eye R's azimuthal equidistant frame around its central column (lattice
+x anterior, +y dorsal), inside the registered grey-surround aperture; the dimming disc is matched in
luminance to the loom on the sampled columns, frame by frame; the translating and the receding disc are
re-matched to the loom's motion energy on the sampled columns (the translating disc frame by frame, the
receding disc in its sum over the trial by its starting size, PI decision 7 of 2026-10-12). Panoramas are
full-field gratings in azimuth (lattice x -> azimuth): direction 0 moves anterior on eye R, a
counter-clockwise (leftward) yaw of the panorama, for which the optomotor turn is leftward and the
expected DNa01 + DNa02 asymmetry left minus right is positive (docs/05 6.2, sign [verify]).

Gate (c) scoring (PI decisions 7 and 22): the giant fibre (DNp01 R) and MDN are each scored on their
population mean rate change over each trial's own grey lead-in, by one rule (:func:`baseline_raised`: a
2 SD margin, no one-spike floor); the raw spike-count reading of docs/04 and the paired "above every
control" reading are reported beside it. Gates (b) and (d) are scored as before.

Scale factors (PI decision 27; docs/01 5.9): with ``scale_factors`` (a directory written by
scripts/fit_d1_scale_factors.py) each instance's fitted per-type factors multiply every synaptic input onto
the core neurons of those types (:func:`type_gain`: incoming core weights and, for VPNs, the front-end
current) before the gates run; g_fe is set on the unscaled currents. The factors are refused when fitted at
another point. Beside the gates on every trial, the gates are scored on the verdict half, the trials the fit
did not use (its fitting half is trials 0 to ``fit_trials`` - 1).

Outputs: data/derived/D1_gates_bcd/<hash>/, data/figures/D1_gates/<run>/,
data/animations/D1_gates/<run>/ and MLflow experiment "D1-gates".
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from pydantic import Field

from flybrain.config import RunConfig, canonical_json
from flybrain.connectome.malecns import load_malecns
from flybrain.core.engine import as_signed_csr
from flybrain.core.operating_point import connectome_weights, core_neurons, driven_engine, instance_weights
from flybrain.core.torch_csr import SyncFreeCSREngine
from flybrain.frontend.eye_sampler import base_cameras, eye_tangent_frame, render, tangent_deg
from flybrain.frontend.flyvis_wrapper.lattice import LATTICE
from flybrain.frontend.flyvis_wrapper.stimuli import GREY, LatticeStimulus
from flybrain.frontend.ol_units import OlUnits
from flybrain.frontend.ol_units import load as load_units
from flybrain.frontend.stimuli import (
    ENERGY_MATCH_TOL,
    D1StimulusConfig,
    build_set,
    luminance,
    match_recede,
    motion_energy,
)
from flybrain.interfaces import input_map as im
from flybrain.openloop.states import gpu_step
from flybrain.provenance.run_card import REPO_ROOT, build_run_card, log, mlflow_run
from flybrain.viz import animate as vanim
from flybrain.viz.figures import figure_dir, log_figures, new_figure, save_themed
from flybrain.viz.style import palette, theme_context

DERIVED = REPO_ROOT / "data" / "derived" / "D1_gates_bcd"
FIG_EXPERIMENT = "D1_gates"
MLFLOW_EXPERIMENT = "D1-gates"
SMOKE = "smoke, not a gate decision; PI decisions of 2026-10-12, not yet the OSF registration"
S_NOTE = "model time; time scaling s not applied (s = 1)"
STAND_IN = "stand-in: operating point, g_fe target and the units are placeholders or open"
FRAME_MS = 20.0  # flyvis native step; currents are held for one frame
# docs/04 E1 gate rows, the fractions of trials
GATE_B_MIN = 0.8
GATE_C_LOOM_MIN, GATE_C_CTRL_MAX = 0.8, 0.1
GATE_D_MIN = 0.9
# Gate (c) over the baseline (PI decisions 7 and 22; for the registration note, smoke until it is filed): a
# trial counts as raised when its response (window mean minus its own lead-in mean) exceeds this many SDs
# of the lead-in mean across the trials of the loom set. Decision 22 dropped the one-spike floor.
BASELINE_MARGIN_SD = 2.0
BASELINE_CRITERION = f"over own lead-in by > {BASELINE_MARGIN_SD:g} SD: >= 80% loom, <= 10% control trials"
DS_TYPES = ("T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d")
# readout groups: (table, type, side or None for both)
GROUPS = {
    "LPLC2_R": ("vpn_neurons", "LPLC2", "R"),
    "LPLC2_L": ("vpn_neurons", "LPLC2", "L"),
    "LC4_R": ("vpn_neurons", "LC4", "R"),
    "LC4_L": ("vpn_neurons", "LC4", "L"),
    "DNp01_R": ("dn_pool", "DNp01", "R"),
    "DNp01_L": ("dn_pool", "DNp01", "L"),
    "MDN": ("dn_pool", "MDN", None),
    "DNa01_L": ("dn_pool", "DNa01", "L"),
    "DNa01_R": ("dn_pool", "DNa01", "R"),
    "DNa02_L": ("dn_pool", "DNa02", "L"),
    "DNa02_R": ("dn_pool", "DNa02", "R"),
}
LOOM_SET = ("loom", "recede", "translate", "dim")
PENDING = "PENDING"  # scale_factors before the fit has run
# fields a scale-factor fit and the gate run that applies it must share (and a one-point g_fe_grid)
POINT_FIELDS = (
    "seed", "step", "dt", "device", "stimuli_config", "supersample", "input_map", "weights_variant",
    "gain_mv", "drive", "drive_mv", "drive_hz", "kick_frac", "warmup_ms", "baseline_ms",
)  # fmt: skip


class GatesConfig(RunConfig):
    """experiments/D1_gates/gates_bcd.yaml."""

    trials: int = Field(ge=1)
    stimuli_config: str
    supersample: int = Field(ge=1)
    input_map: str
    input_map_anatomy: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_map_calibration: str = Field(pattern=r"^[0-9a-f]{64}$")
    ol_units: str
    ol_units_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    unit_multiples: list[float]
    weights_variant: str
    instances: list[str] = Field(default_factory=list)  # ladder instances; empty: male-cns connectome
    device: Literal["cpu", "cuda"] = "cpu"  # flyvis and the core; cuda: the GPU engine step
    max_rows: int = Field(default=120, ge=1)  # engine batch rows (stimuli x trials) on cuda
    gain_mv: float = Field(gt=0)
    drive: Literal["constant", "poisson"] = "constant"
    drive_mv: float = 0.0  # constant drive into every core neuron
    drive_hz: float = Field(default=0.0, ge=0)  # Poisson background into every core neuron
    # its kick as a fraction of rest to threshold (PI decision 58); None: Shiu's w_syn x f_poi
    kick_frac: float | None = Field(default=None, gt=0)
    warmup_ms: float = Field(ge=0)
    baseline_ms: float = Field(gt=0)
    g_fe_target_hz: float = Field(gt=0)
    g_fe_grid: list[float] = Field(min_length=1)
    movie_fps: float = Field(gt=0)
    movie_size: tuple[int, int]
    movies: list[str]
    # data/derived/D1_scale_factors/<hash> (PI decision 27), or PENDING; left out of the dump when unset
    scale_factors: str | None = None


def point_note(config: Path) -> str:
    """The operating point's status from the config's comment header: the decided point when the header
    names the PI decision that set it ("operating point of PI decision N of DATE"), the stand-in otherwise."""
    lines = config.read_text(encoding="utf-8").splitlines()
    head = " ".join(
        ln.lstrip("#").strip() for ln in itertools.takewhile(lambda ln: ln.startswith("#"), lines)
    )
    hit = re.search(r"operating point of PI decision (\d+) of (\d{4}-\d{2}-\d{2})", head)
    if hit is None:
        return STAND_IN
    return f"decided point (PI decision {hit[1]} of {hit[2]}), not yet the OSF registration"


# -- stimuli in the world -----------------------------------------------------------------------------------


def azimuth_deg(d: np.ndarray) -> np.ndarray:
    """Azimuth in eye_origin axes, positive to the left (REP 103)."""
    return np.degrees(np.arctan2(d[:, 1], d[:, 0]))


def disc_scene(frame: np.ndarray, centre: Any, diameter: float, level: float, aperture: float):
    def scene(d: np.ndarray) -> np.ndarray:
        xy = tangent_deg(d, frame)
        on = (np.hypot(*(xy - np.asarray(centre)).T) <= diameter / 2) & (np.hypot(*xy.T) <= aperture)
        return np.where(on, level, GREY)

    return scene


def world_scene(p: dict[str, Any], frame: np.ndarray, k: int, t: float, dt: float):
    """Frame k (time t after onset) of a loom, receding disc or panorama stimulus; None is uniform grey."""
    kind = p["kind"]
    if kind in ("looming_disc_loom", "looming_disc_recede"):
        size = p["size_deg"][k]
        if size is None:
            return None
        return disc_scene(frame, p["centre_deg"], size, p["disc_level"], p["aperture_deg"])
    if kind not in ("panorama", "static_grating", "counterphase_grating"):
        raise ValueError(f"no world version of {kind}")
    if not 0.0 <= t < p["n_stim_frames"] * dt - 1e-9:
        return None
    a = np.cos(np.radians(p.get("direction_deg", p.get("orientation_deg"))))
    if abs(abs(a) - 1.0) > 1e-9:
        raise ValueError("full-field gratings run along the horizontal lattice axis only (0 or 180 deg)")
    if 360.0 % p["period_deg"]:
        raise ValueError("the period must divide 360 deg")
    kk, amp = 2.0 * np.pi / p["period_deg"], GREY * p["contrast"]
    if kind == "counterphase_grating":
        m, shift = np.cos(2.0 * np.pi * p["temporal_frequency_hz"] * t), 0.0
    else:
        m, shift = 1.0, p.get("speed_deg_s", 0.0) * t
    return lambda d: GREY + amp * m * np.sin(kk * (a * azimuth_deg(d) - shift))


def translate_columns(
    st: LatticeStimulus, loom: np.ndarray, frame: np.ndarray, columns: Any
) -> tuple[np.ndarray, dict[str, Any]]:
    """The translating disc re-matched to the loom's motion energy on the sampled columns (both eyes).

    As on the lattice (flybrain.frontend.stimuli.translating_disc): the disc enters with its leading edge
    on the aperture and each frame advances by the smallest step (bisection over 0 to one diameter, to
    1e-3 of a diameter) whose sampled energy reaches the loom's; a frame one diameter cannot match is
    capped and counted. ``columns(scene)`` renders and samples a scene.
    """
    p = st.params
    diam = p["diameter_deg"]
    u = np.array([np.cos(np.radians(p["direction_deg"])), np.sin(np.radians(p["direction_deg"]))])

    def at(s: float) -> np.ndarray:
        return columns(disc_scene(frame, s * u, diam, p["disc_level"], p["aperture_deg"]))

    target = motion_energy(loom.reshape(len(loom), -1))
    s = -(p["aperture_deg"] + diam / 2)
    out = np.repeat(at(s)[None], len(loom), axis=0)  # the disc outside the aperture: grey
    prev, path, capped = out[0], [None] * len(loom), 0
    for k in range(st.onset_frame, len(loom)):
        if target[k] > 0:
            lo, hi = 0.0, diam
            if np.abs(at(s + hi) - prev).sum() < target[k]:
                capped += 1
            else:
                while hi - lo > 1e-3 * diam:
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if np.abs(at(s + mid) - prev).sum() < target[k] else (lo, mid)
            s += hi
        out[k] = prev = at(s)
        path[k] = float(s)
    return out, {"path_deg": path, "n_energy_capped": capped}


def recede_columns(
    st: LatticeStimulus, loom: np.ndarray, loom_st: LatticeStimulus, frame: np.ndarray, columns: Any
) -> tuple[np.ndarray, dict[str, Any]]:
    """The receding disc re-matched to the loom's summed motion energy on the sampled columns (both eyes).

    As on the lattice (flybrain.frontend.stimuli.receding_disc, :func:`match_recede`): the loom's sampled
    frames played backwards from a starting size D, the disc held at D until the reversed course falls
    below it; D by bisection on the sampled energy summed over the trial.
    """
    p = st.params
    on = loom_st.onset_frame
    sizes = [float(x) for x in loom_st.params["size_deg"][on:]]
    return match_recede(
        loom, on, sizes,
        lambda d: columns(disc_scene(frame, p["centre_deg"], d, p["disc_level"], p["aperture_deg"])),
    )  # fmt: skip


def world_columns(
    stims: dict[str, LatticeStimulus], frame: np.ndarray, columns: Any
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """name -> (n_frames, 2, 721) sampled columns, and the re-matched translating discs' paths.

    The dimming disc comes from its loom's sampled deficit (luminance matched frame by frame), the
    translating disc is re-matched to its loom's sampled motion energy (:func:`translate_columns`) and
    the receding disc to its loom's summed sampled energy (:func:`recede_columns`).
    """
    grey = columns(lambda d: np.full(len(d), GREY))
    out: dict[str, np.ndarray] = {}
    paths: dict[str, Any] = {}
    for name, st in stims.items():
        p = st.params
        if p["kind"] == "looming_disc_dim":
            loom = out[name.replace("_dim_", "_loom_")]
            full = columns(
                disc_scene(frame, p["centre_deg"], p["max_deg"], p["disc_level"], p["aperture_deg"])
            )
            frac = (GREY - loom).sum(axis=(1, 2)) / (GREY - full).sum()
            out[name] = GREY + frac[:, None, None] * (full - GREY)[None]
            continue
        if p["kind"] == "looming_disc_recede":
            loom_name = name.replace("_recede_", "_loom_")
            out[name], paths[name] = recede_columns(st, out[loom_name], stims[loom_name], frame, columns)
            log(
                f"  re-matched {name} through the sampler: start {paths[name]['start_deg']:.2f} deg, "
                f"energy ratio {paths[name]['energy_total_ratio']:.3f}"
            )
            continue
        if p["kind"] == "translating_disc":
            out[name], paths[name] = translate_columns(
                st, out[name.replace("_translate_", "_loom_")], frame, columns
            )
            log(f"  re-matched {name} through the sampler: {paths[name]['n_energy_capped']} frames capped")
            continue
        cols = []
        for k, t in enumerate(st.time):
            sc = world_scene(p, frame, k, float(t), st.dt)
            cols.append(grey if sc is None else columns(sc))
        out[name] = np.stack(cols)
        log(f"  rendered {name}: {st.n_frames} frames")
    return out, paths


def hygiene(cols: dict[str, np.ndarray], stims: dict[str, LatticeStimulus]) -> dict[str, Any]:
    """Luminance and motion energy of each control against its test, on the sampled columns (both eyes)."""

    def lum(x: np.ndarray) -> np.ndarray:
        return luminance(x.reshape(len(x), -1))

    def energy(x: np.ndarray) -> float:
        return float(motion_energy(x.reshape(len(x), -1))[1:].mean())

    out: dict[str, Any] = {}
    for name in stims:
        test = test_of(name, stims)
        if test is None:
            continue
        lt, lc = lum(cols[test]), lum(cols[name])
        out[name] = {
            "against": test,
            "energy_mean_ratio": energy(cols[name]) / energy(cols[test]),
            "luminance_max_abs_diff_over_test_peak": float(np.abs(lc - lt).max() / np.abs(lt).max()),
        }
        out[name]["motion_energy_matched"] = abs(out[name]["energy_mean_ratio"] - 1) <= ENERGY_MATCH_TOL
    return out


def test_of(name: str, stims: dict[str, LatticeStimulus]) -> str | None:
    """The test stimulus a control is matched to (looms: the loom; panoramas: drifting d0 at the speed)."""
    p = stims[name].params
    if p["role"] != "control":
        return None
    if p["gate"] == "b":
        return p["controls"]
    speed = name.rsplit("_v", 1)[1] if p["kind"] == "counterphase_grating" else None
    return next(
        n
        for n, s in stims.items()
        if s.params.get("kind") == "panorama" and (speed is None or n.endswith(f"_v{speed}"))
    )


# -- front end ----------------------------------------------------------------------------------------------


def front_end(
    fe: Any, op: im.VpnCurrentOperator, units: dict[str, OlUnits], cols: np.ndarray, act0: np.ndarray
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Columns (T, 2, 721) -> I_k / g_fe per variant (T, n_vpn), eye R T4/T5 change from grey (T, 8, 721)."""
    act = np.transpose(fe.run(np.transpose(cols, (1, 0, 2))).data, (1, 0, 2, 3))  # (T, eyes, types, 721)
    base = op(act)
    cur = {"no-units": base}
    for name, u in units.items():
        cur[name] = base + u.run(act, act0)[1]
    ds = [fe.cell_types.index(t) for t in DS_TYPES]
    return cur, (act[:, 0, ds] - act0[0, ds]).astype(np.float32)


def grey_current(op: im.VpnCurrentOperator, u: OlUnits | None, act0: np.ndarray) -> np.ndarray:
    """I_k / g_fe at the grey steady state (warm-up and the frame before the first)."""
    i = op(act0)
    if u is not None:
        u.reset(act0)
        i = i + u.O @ np.maximum(u.v, 0.0)
    return i


def held(cur: np.ndarray, grey: np.ndarray) -> np.ndarray:
    """Currents applied during frame k: those computed after frame k - 1 (grey before frame 0)."""
    return np.vstack([grey[None], cur[:-1]]).astype(np.float32)


# -- core ---------------------------------------------------------------------------------------------------


def run_core(eng: Any, cur: np.ndarray, idx: Any, scale: torch.Tensor, warmup_steps: int) -> None:
    """Step ``eng`` through the warm-up (frame 0's currents) and every frame of ``cur`` (T, batch, n_in);
    ``scale`` is (batch, 1).

    Each step adds dt / tau x scale x I to g of the neurons ``idx``: a held input through the core's 5 ms
    synaptic filter, whose time-averaged g is scale x I. The recording window opens after the warm-up. On
    the sync-free step the frame's term goes to ``g_drive`` (added to g every step, the same update).
    """
    spf = round(FRAME_MS / eng.dt_ms)
    a = eng.dt_ms / eng.params.tau_ms
    x = torch.as_tensor(cur, dtype=eng.dtype, device=eng.device) * (a * scale.to(eng.device, eng.dtype))[None]
    if isinstance(eng, SyncFreeCSREngine):
        idx = idx.to(eng.device) if torch.is_tensor(idx) else idx
        eng.g_drive[:, idx] = x[0]
        eng.step(warmup_steps)
        eng.reset_recording()
        for k in range(len(x)):
            eng.g_drive[:, idx] = x[k]
            eng.step(spf)
        return
    for _ in range(warmup_steps):
        eng.g[:, idx] += x[0]
        eng.step(1)
    eng.reset_recording()
    for k in range(len(x) * spf):
        eng.g[:, idx] += x[k // spf]
        eng.step(1)


def engine(w: Any, cfg: GatesConfig, batch: int, n_frames: int, states: int | None, cap: int) -> Any:
    """Core engine under the configured drive for the warm-up and ``n_frames`` frames; row r starts as
    row r % ``states`` (None: every row its own state). On cuda the GPU step of ``cfg.step``,
    capacities x ``cap``."""
    kw: dict[str, Any] = {}
    if cfg.device == "cuda":
        import torch._inductor.config

        torch._dynamo.reset()  # a fresh compile per engine; the recompile limit would fall back to eager
        torch._inductor.config.compile_threads = 1  # no compile worker pool: host memory stays in its cap
        kw = gpu_step(batch, cfg.dt, cap, cfg.step)
    n_steps = round(cfg.warmup_ms / cfg.dt) + n_frames * round(FRAME_MS / cfg.dt)
    value = cfg.drive_mv if cfg.drive == "constant" else cfg.drive_hz
    eng = driven_engine(
        w, cfg.gain_mv, cfg.drive, value, np.ones(w.shape[0], bool),
        dt_ms=cfg.dt, n_steps=n_steps, seed=cfg.seed, batch=batch, kick_frac=cfg.kick_frac, **kw,
    )  # fmt: skip
    if states is not None and states < batch:
        eng.v.copy_(eng.v[:states].repeat(batch // states, 1))
    return eng


def release() -> None:
    """Collect engines dropped with ``del``: their compiled step and CUDA graph hold reference cycles that
    keep device memory alive until the next collection (the GPU peak grew with the number of engines)."""
    gc.collect()
    torch.cuda.empty_cache()  # a no-op when CUDA was never initialised


def run_rows(w: Any, cur: np.ndarray, idx: Any, scale: np.ndarray, cfg: GatesConfig, states: int | None):
    """A finished engine driven by ``cur`` (T, rows, n_in) at g_fe ``scale`` (rows,); on cuda the
    capacities double until no step overflows. Returns the engine and its wall time (s)."""
    for cap in (1, 2, 4, 8, 16):
        t0 = time.perf_counter()
        eng = engine(w, cfg, cur.shape[1], len(cur), states, cap)
        try:
            run_core(eng, cur, idx, torch.as_tensor(scale)[:, None], round(cfg.warmup_ms / cfg.dt))
            return eng, time.perf_counter() - t0
        except RuntimeError as err:
            if cfg.device == "cpu" or "capacity" not in str(err):
                raise
            log(f"capacity x{cap} exceeded; doubling")
            del eng
            release()
    raise RuntimeError("capacity x16 exceeded")


def by_length(names: list[str], length: dict[str, int], per: int) -> list[list[str]]:
    """Stimuli of equal length in batches of at most ``per`` (one engine each)."""
    out = []
    for n_t in sorted(set(length[n] for n in names)):
        same = [n for n in names if length[n] == n_t]
        out += [same[i : i + per] for i in range(0, len(same), per)]
    return out


def run_set(
    w: Any, currents: dict[str, np.ndarray], names: list[str], g_fe: float, groups: dict[str, np.ndarray],
    vpn_idx: np.ndarray, cfg: GatesConfig, key: str,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any], float]:  # fmt: skip
    """One gate set through the core ``w`` at ``g_fe``: per stimulus the readout rates (trials, frames) and
    the core activity, and the set's engine wall time (s)."""
    per = max(1, cfg.max_rows // cfg.trials) if cfg.device == "cuda" else 1
    rates: dict[str, dict[str, np.ndarray]] = {}
    stats: dict[str, Any] = {}
    wall = 0.0
    for batch in by_length(names, {n: len(currents[n]) for n in names}, per):
        x = np.repeat(np.stack([currents[n] for n in batch], axis=1), cfg.trials, axis=1)
        g = np.full(x.shape[1], g_fe, np.float32)
        eng, secs = run_rows(w, x, torch.as_tensor(vpn_idx), g, cfg, cfg.trials)
        wall += secs
        r = binned_rates(eng, groups, len(x))
        cnt = eng.spike_counts()
        sec = eng.recorded_ms / 1000.0
        for i, name in enumerate(batch):
            rows = slice(i * cfg.trials, (i + 1) * cfg.trials)
            rates[name] = {gr: v[rows] for gr, v in r.items()}
            c = cnt[rows]
            cs = stats[name] = {
                "core_mean_rate_hz": float(c.mean() / sec),
                "vpn_mean_rate_hz": float(c[:, vpn_idx].mean() / sec),
                "frac_above_100hz": float((c / sec > 100).mean()),
            }
            log(
                f"{key} {name}: core {cs['core_mean_rate_hz']:.1f} Hz, "
                f"VPN {cs['vpn_mean_rate_hz']:.1f} Hz, "
                f">100 Hz {100 * cs['frac_above_100hz']:.1f}%"
            )
        log(f"{key} {len(batch)} x {cfg.trials} rows, {len(x)} frames: {secs:.0f} s")
        if cfg.device == "cuda":
            log(f"GPU allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB before freeing")
        del eng
        release()
    return rates, stats, wall


def calibrate_g_fe(w_vpn: Any, currents: dict[str, np.ndarray], cfg: GatesConfig) -> dict[str, Any]:
    """Mean VPN rate over every stimulus per g_fe on the grid (VPNs alone: central-to-VPN edges cut)."""
    grid = np.asarray(cfg.g_fe_grid, np.float32)
    spikes, model_s = np.zeros(len(grid)), 0.0
    per = max(1, cfg.max_rows // len(grid)) if cfg.device == "cuda" else 1
    for names in by_length(list(currents), {n: len(c) for n, c in currents.items()}, per):
        x = np.repeat(np.stack([currents[n] for n in names], axis=1), len(grid), axis=1)
        eng, _ = run_rows(w_vpn, x, slice(None), np.tile(grid, len(names)), cfg, None)
        spikes += eng.spike_counts().sum(axis=1).reshape(len(names), len(grid)).sum(axis=0)
        model_s += eng.recorded_ms / 1000.0 * len(names)
        del eng
        release()
    rates = spikes / w_vpn.shape[0] / model_s
    i = int(np.argmin(np.abs(np.log(np.maximum(rates, 1e-9) / cfg.g_fe_target_hz))))
    return {
        "grid": list(cfg.g_fe_grid),
        "vpn_rate_hz": rates.tolist(),
        "g_fe": cfg.g_fe_grid[i],
        "vpn_rate_at_g_fe_hz": float(rates[i]),
        "target_hz": cfg.g_fe_target_hz,
    }


def group_index(m: im.InputMap, core_ids: pd.Index) -> dict[str, np.ndarray]:
    """Core row indices of each readout group."""
    out = {}
    for g, (table, typ, side) in GROUPS.items():
        t = m.table(table)
        sel = (t["type"] == typ) & (True if side is None else t["side"] == side)
        idx = core_ids.get_indexer(t.loc[sel, "neuron_id"])
        if len(idx) == 0 or (idx < 0).any():
            raise ValueError(f"readout {g}: {len(idx)} neurons, {(idx < 0).sum()} outside the core")
        out[g] = idx
    return out


def binned_rates(eng: Any, groups: dict[str, np.ndarray], n_frames: int) -> dict[str, np.ndarray]:
    """Group-mean rate (Hz) per trial and frame over the recording window: (trials, n_frames)."""
    spf = round(FRAME_MS / eng.dt_ms)
    lab = np.full(eng.n_neurons, -1)
    for i, idx in enumerate(groups.values()):
        if (lab[idx] >= 0).any():
            raise ValueError("readout groups overlap")
        lab[idx] = i
    ev = eng.spike_events()
    gi = lab[ev.neuron]
    keep = gi >= 0
    frame = (ev.step[keep] - (eng.step_count - n_frames * spf)) // spf
    c = np.zeros((len(groups), eng.batch, n_frames))
    np.add.at(c, (gi[keep], ev.trial[keep], frame), 1.0)
    return {g: c[i] / len(idx) / (FRAME_MS / 1000.0) for i, (g, idx) in enumerate(groups.items())}


def type_gain(types: pd.Series, factors: dict[str, float]) -> np.ndarray:
    """Per core neuron input gain: ``factors[t]`` on the neurons of type t, 1 elsewhere (PI decision 27)."""
    gain = np.ones(len(types))
    for t, f in factors.items():
        sel = (types == t).to_numpy()
        if not sel.any() or not f > 0:
            raise ValueError(f"scale factor {t}: {sel.sum()} core neurons, factor {f}")
        gain[sel] = f
    return gain


def scaled_weights(w: Any, gain: np.ndarray) -> Any:
    """Pre x post weights with every input onto neuron j (column j) times ``gain[j]``."""
    w = w.copy()
    w.data *= gain[w.indices]
    return w


def load_factors(cfg: GatesConfig) -> tuple[dict[str, Any], str]:
    """A scale-factor fit's factors.yaml and its sha256, refused unless fitted at this run's point and
    instances with trials left over for the verdict half."""
    if cfg.scale_factors == PENDING:
        raise SystemExit("scale_factors is PENDING: run scripts/fit_d1_scale_factors.py first")
    raw = (REPO_ROOT / cfg.scale_factors / "factors.yaml").read_bytes()
    doc = yaml.safe_load(raw)
    point = {k: getattr(cfg, k) for k in (*POINT_FIELDS, "g_fe_grid")}
    bad = [k for k, v in point.items() if doc["point"].get(k) != v]
    missing = [p for p in cfg.instances if p not in doc["factors"]]
    if bad or missing or not cfg.instances or cfg.trials <= doc["fit_trials"]:
        raise SystemExit(
            f"{cfg.scale_factors}: fitted at another point ({bad}), without instances {missing}, or on "
            f"{doc['fit_trials']} trials, leaving no verdict half of {cfg.trials}"
        )
    return doc, hashlib.sha256(raw).hexdigest()


def trials_from(r: dict[str, dict[str, np.ndarray]], start: int) -> dict[str, dict[str, np.ndarray]]:
    """The readout rates of trials ``start`` onwards (the verdict half)."""
    return {n: {g: x[start:] for g, x in gs.items()} for n, gs in r.items()}


# -- gate readouts (pure) -----------------------------------------------------------------------------------


def response(r: np.ndarray, onset: int, base: int) -> np.ndarray:
    """(trials, frames) -> (trials,): mean from onset to the end minus the mean of ``base`` frames before."""
    return r[:, onset:].mean(axis=1) - r[:, onset - base : onset].mean(axis=1)


def spiked(r: np.ndarray, onset: int) -> np.ndarray:
    """(trials,) True where the group fired at least once from onset to the end."""
    return r[:, onset:].sum(axis=1) > 0


def baseline_raised(rates: dict[str, np.ndarray], onset: int, base: int) -> dict[str, Any]:
    """Gate (c) over each trial's own baseline: stimulus name -> (trials, frames) rates of one group.

    The response of a trial is its window mean (onset to the end) minus its own lead-in mean (the last
    ``base`` grey frames). The margin is ``BASELINE_MARGIN_SD`` x the SD (ddof 1) across trials of the
    lead-in mean (per trial, averaged over the stimuli given: the loom set, whose lead-ins are the same
    grey from the same trial state). There is no floor (PI decision 22): with a silent lead-in the margin
    is 0 and any rise counts, so a stimulus-independent rise is caught by the control half of the gate.
    Returns the margin and, per stimulus, the share of trials raised above it.
    """
    lead = np.mean([r[:, onset - base : onset].mean(axis=1) for r in rates.values()], axis=0)
    sd = float(lead.std(ddof=1)) if len(lead) > 1 else 0.0
    margin = BASELINE_MARGIN_SD * sd
    resp = {n: response(r, onset, base) for n, r in rates.items()}
    return {
        "lead_in_mean_hz": float(lead.mean()),
        "lead_in_sd_hz": sd,
        "margin_hz": margin,
        "raised_fraction": {n: float((v > margin).mean()) for n, v in resp.items()},
        "response_hz": {n: v.tolist() for n, v in resp.items()},
    }


def beats(test: np.ndarray, controls: dict[str, np.ndarray]) -> dict[str, Any]:
    """Share of trials whose test response exceeds each control's, and all of them (paired by trial)."""
    each = {c: float((test > v).mean()) for c, v in controls.items()}
    every = np.all([test > v for v in controls.values()], axis=0)
    return {"each": each, "all": float(every.mean())}


def asymmetry(r: dict[str, np.ndarray]) -> np.ndarray:
    """DNa01 + DNa02, left minus right (docs/05 6.2 omega_bio up to its gain), per trial and frame."""
    return r["DNa01_L"] + r["DNa02_L"] - r["DNa01_R"] - r["DNa02_R"]


def loom_and_controls(frac: dict[str, float], loom: str, ctrls: list[str]) -> bool:
    """The gate (c) shape: the loom in >= 80% of its trials, every control in <= 10% of its trials."""
    return frac[loom] >= GATE_C_LOOM_MIN and all(frac[n] <= GATE_C_CTRL_MAX for n in ctrls)


def gate_b_c(r: dict[str, dict[str, np.ndarray]], names: dict[str, str], onset: int, base: int) -> dict:
    """Gate (b) LPLC2 and LC4 (eye R side) above every control, paired by trial; gate (c) GF (DNp01 R)
    and MDN raised over their own lead-in (:func:`baseline_raised`; ``meets``), with the raw spike count
    (``spikes``) and the paired reading (``paired``) reported beside it."""
    loom, ctrls = names["loom"], [names[k] for k in LOOM_SET[1:]]
    out: dict[str, Any] = {}
    for g in ("LPLC2_R", "LC4_R"):
        resp = {n: response(r[n][g], onset, base) for n in names.values()}
        b = beats(resp[loom], {n: resp[n] for n in ctrls})
        out[g] = {**b, "response_hz": {n: v.tolist() for n, v in resp.items()}}
        out[g]["meets"] = b["all"] >= GATE_B_MIN
    for g in ("DNp01_R", "MDN"):
        bl = baseline_raised({n: r[n][g] for n in names.values()}, onset, base)
        spikes = {n: float(spiked(r[n][g], onset).mean()) for n in names.values()}
        resp = {n: np.asarray(v) for n, v in bl["response_hz"].items()}
        out[g] = {
            "baseline": {**bl, "meets": loom_and_controls(bl["raised_fraction"], loom, ctrls)},
            "spikes": {"spike_fraction": spikes, "meets": loom_and_controls(spikes, loom, ctrls)},
            "paired": beats(resp[loom], {n: resp[n] for n in ctrls}),
        }
        out[g]["meets"] = out[g]["baseline"]["meets"]
    return out


def gate_d(r: dict[str, dict[str, np.ndarray]], stims: dict[str, LatticeStimulus], base: int) -> dict:
    """Per speed: share of trials (both directions) with the expected sign that also exceeds both controls."""
    static = next(n for n, s in stims.items() if s.params["kind"] == "static_grating")
    out: dict[str, Any] = {}
    for name, st in stims.items():
        if st.params["kind"] != "panorama":
            continue
        v = name.rsplit("_v", 1)[1]
        cp = next(
            n for n, s in stims.items() if s.params["kind"] == "counterphase_grating" and n.endswith(f"_v{v}")
        )
        sgn = float(np.cos(np.radians(st.params["direction_deg"])))  # +1: counter-clockwise, left > right
        a = {n: sgn * response(asymmetry(r[n]), st.onset_frame, base) for n in (name, static, cp)}
        e = out.setdefault(f"v{v}", {"sign_ok": [], "beats_controls": [], "asymmetry_hz": {}})
        e["sign_ok"] += (a[name] > 0).tolist()
        e["beats_controls"] += ((a[name] > 0) & (a[name] > a[static]) & (a[name] > a[cp])).tolist()
        e["asymmetry_hz"][name] = (sgn * a[name]).tolist()
    for e in out.values():
        e["sign_fraction"] = float(np.mean(e.pop("sign_ok")))
        e["fraction"] = float(np.mean(e.pop("beats_controls")))
        e["meets"] = e["fraction"] >= GATE_D_MIN
    return out


# -- figures ------------------------------------------------------------------------------------------------


def fig_timecourses(
    series: dict[str, dict[str, np.ndarray]],
    t: np.ndarray,
    panels: list[tuple[str, Any]],
    title: str,
    *,
    theme: str = "light",
) -> Figure:
    """One panel per readout: trial-mean rate of each stimulus (test first, then its controls)."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 12.0, 3.2 * math.ceil(len(panels) / 2))
        axs = fig.subplots(math.ceil(len(panels) / 2), 2, squeeze=False).ravel()
        for ax, (label, fn) in zip(axs, panels, strict=False):
            for i, (name, r) in enumerate(series.items()):
                ax.plot(t, fn(r).mean(axis=0), color=p.series[i], lw=1.4 if i else 2.2, label=name)
            ax.axvline(0.0, color=p.baseline, lw=0.8)
            ax.set_title(label, fontsize=9)
            ax.set_xlabel("time from onset (s, model time)")
            ax.set_ylabel("rate (Hz), trial mean")
        axs[0].legend(fontsize=7, frameon=False)
        for ax in axs[len(panels) :]:
            ax.set_visible(False)
        fig.suptitle(f"{title}\n{SMOKE}; {S_NOTE}", fontsize=10, color=p.ink)
    return fig


def fig_g_fe(cal: dict[str, Any], *, theme: str = "light") -> Figure:
    with theme_context(theme) as p:
        fig = new_figure(theme, 6.5, 4.8)
        ax = fig.subplots()
        ax.plot(cal["grid"], cal["vpn_rate_hz"], color=p.series[0], lw=2, marker="o", ms=4)
        ax.axhline(cal["target_hz"], color=p.ink, lw=1.1, ls=(0, (5, 3)))
        ax.axvline(cal["g_fe"], color=p.series[1], lw=1.1)
        ax.set_xscale("log")
        ax.set_xlabel("g_fe (mV per synapse per unit f(V))")
        ax.set_ylabel("mean VPN rate under the D1 stimuli (Hz)")
        ax.set_title(
            f"g_fe with central-to-VPN edges cut: {cal['g_fe']:g}\n{S_NOTE}\n"
            f"target {cal['target_hz']:g} Hz not registered: set after a first run, not a priori (PI)\n"
            f"at g_fe -> 0 the VPNs fire {cal['vpn_rate_hz'][0]:.1f} Hz on the drive alone",
            fontsize=9,
        )
    return fig


def gate_rows(res: dict[str, Any]) -> list[list[str]]:
    """Gate table rows: gate, readout, docs/04 criterion, then the measured value per variant."""
    rows = [
        ["(b)", "LPLC2 (R)", "above recede, translate, dim in >= 80% of trials", "LPLC2_R"],
        ["(b)", "LC4 (R)", "above recede, translate, dim in >= 80% of trials", "LC4_R"],
        ["(c)", "GF DNp01 (R) over baseline", BASELINE_CRITERION, "DNp01_R.baseline"],
        ["(c)", "GF DNp01 (R) spikes", "spikes: >= 80% loom, <= 10% control trials (reported)",
         "DNp01_R.spikes"],
        ["(c)", "MDN over baseline", BASELINE_CRITERION, "MDN.baseline"],
        ["(c)", "MDN above controls", "above every control, paired (reported)",
         "MDN.paired"],
    ]  # fmt: skip
    speeds = list(next(iter(res.values()))["d"])
    rows += [
        ["(d)", f"DNa01/02 L-R, {v[1:]} deg/s", "correct sign, above static and counterphase, >= 90%", v]
        for v in speeds
    ]
    out = []
    for gate, label, crit, key in rows:
        cells = []
        for v in res.values():
            if gate == "(d)":
                e = v["d"][key]
                cells.append(
                    f"{100 * e['fraction']:.0f}% (sign {100 * e['sign_fraction']:.0f}%) "
                    f"{'meets' if e['meets'] else 'does not meet'}"
                )
            elif "." in key:
                g, part = key.split(".")
                e = v["bc"][g][part]
                if part == "paired":
                    cells.append(f"{100 * e['all']:.0f}%")
                    continue
                f = e["raised_fraction" if part == "baseline" else "spike_fraction"]
                ctrl = max(x for n, x in f.items() if "_loom_" not in n)
                margin = f", margin {e['margin_hz']:.2g} Hz" if part == "baseline" else ""
                cells.append(
                    f"loom {100 * max(x for n, x in f.items() if '_loom_' in n):.0f}%, "
                    f"controls <= {100 * ctrl:.0f}%{margin}: {'meets' if e['meets'] else 'does not meet'}"
                )
            else:
                e = v["bc"][key]
                cells.append(f"{100 * e['all']:.0f}% {'meets' if e['meets'] else 'does not meet'}")
        out.append([gate, label, crit, *cells])
    return out


def recede_note(hyg: dict[str, Any]) -> str:
    """The receding disc's motion energy against the loom's through the sampler (summed over the trial)."""
    r = next(h for n, h in hyg.items() if "_recede_" in n)
    verdict = "matched" if r["motion_energy_matched"] else "UNMATCHED: 'above recede' does not count"
    return f"recede / loom motion energy through the sampler {r['energy_mean_ratio']:.2f} ({verdict})"


def translate_note(hyg: dict[str, Any]) -> str:
    """The translating disc's motion energy against the loom's through the sampler, and what it means."""
    r = next(h for n, h in hyg.items() if "_translate_" in n)
    verdict = "matched" if r["motion_energy_matched"] else "UNMATCHED: 'above translate' does not count"
    return f"translate / loom motion energy through the sampler {r['energy_mean_ratio']:.2f} ({verdict})"


def fig_gate_table(
    res: dict[str, Any], trials: int, hyg: dict[str, Any], point: str = STAND_IN, *, theme: str = "light"
) -> Figure:
    with theme_context(theme) as p:
        fig = new_figure(theme, 18.0, 5.6)
        ax = fig.subplots()
        ax.axis("off")
        tab = ax.table(
            cellText=gate_rows(res),
            colLabels=["gate", "readout", "docs/04 E1 criterion", *res],
            loc="center",
            cellLoc="left",
        )
        tab.auto_set_font_size(False)
        tab.set_fontsize(7)
        tab.scale(1.0, 1.5)
        for cell in tab.get_celld().values():
            cell.set_facecolor(p.surface)
            cell.set_edgecolor(p.grid)
            cell.get_text().set_color(p.ink)
        tab.auto_set_column_width(list(range(3 + len(res))))
        ax.set_title(
            f"D1 gates (b) to (d) through the whole chain, {trials} trials: {SMOKE}\n"
            f"{S_NOTE}; {point}; "
            f"trials differ only in the core's initial state\n{translate_note(hyg)}\n{recede_note(hyg)}",
            fontsize=9,
            color=p.ink,
        )
    return fig


# -- movies -------------------------------------------------------------------------------------------------


def _hex(fig: Figure, rect: tuple, title: str, cmap: str, lo: float, hi: float, p: Any) -> Any:
    """A lattice map; hexagon markers sized to tile the axes (31 columns across)."""
    ax = fig.add_axes(rect)
    x, y = LATTICE.xy.T
    side_pt = min(rect[2] * fig.get_figwidth(), rect[3] * fig.get_figheight()) * 72 / 31
    s = (1.05 * side_pt) ** 2
    sc = ax.scatter(x, y, c=np.zeros(len(x)), cmap=cmap, vmin=lo, vmax=hi, marker="h", s=s, linewidths=0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8, color=p.ink)
    return sc


def _strip(fig: Figure, rect: tuple, t: np.ndarray, ys: list[np.ndarray], title: str, p: Any) -> Any:
    ax = fig.add_axes(rect)
    ax.set_facecolor(p.surface)
    ax.set_xlim(t[0], t[-1])
    lo, hi = min(0.0, *(y.min() for y in ys)), max(1.0, *(y.max() for y in ys))
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.1 * (hi - lo))
    ax.axvline(0.0, color=p.baseline, lw=0.8)
    ax.set_title(title, fontsize=8, color=p.ink, loc="left", pad=16)
    ax.tick_params(labelsize=7, colors=p.muted)
    return ax


def make_movie(
    name: str,
    st: LatticeStimulus,
    cols: np.ndarray,
    ds: np.ndarray,
    r: dict[str, np.ndarray],
    cfg: GatesConfig,
    out: Path,
) -> None:
    """Stimulus (both eyes) | T4/T5 change (eye R) | LPLC2 and LC4 rates | DN readouts, per 20 ms frame."""
    p = palette("light")
    fig = Figure(figsize=(cfg.movie_size[0] / 100, cfg.movie_size[1] / 100), dpi=100, facecolor=p.surface)
    FigureCanvasAgg(fig)
    t = st.time
    fig.text(
        0.01,
        0.97,
        f"{name}: {st.params['kind']}, gate ({st.params['gate']}) {st.params['role']}",
        fontsize=12,
        color=p.ink,
        va="top",
    )
    fig.text(
        0.01,
        0.93,
        f"eye sampler -> flyvis -> VPN currents (no units) -> male-cns core, {cfg.trials} "
        f"trials (mean); {SMOKE}; {S_NOTE}",
        fontsize=8.5,
        color=p.ink_secondary,
        va="top",
    )
    eyes = [
        _hex(fig, (0.01 + 0.16 * i, 0.40, 0.15, 0.45), f"stimulus, eye {e}", "gray", 0.0, 1.0, p)
        for i, e in enumerate(("L", "R"))
    ]
    lim = max(float(np.abs(ds).max()), 1e-6)
    maps = [
        _hex(
            fig,
            (0.34 + (i // 4) * 0.15, 0.68 - (i % 4) * 0.205, 0.14, 0.17),
            f"{ty} (R)",
            "RdBu_r",
            -lim,
            lim,
            p,
        )
        for i, ty in enumerate(DS_TYPES)
    ]
    traces = [("LPLC2_R", "LPLC2 R"), ("LC4_R", "LC4 R"), ("LPLC2_L", "LPLC2 L"), ("LC4_L", "LC4 L")]
    dn = [("DNp01_R", "GF R"), ("DNp01_L", "GF L"), ("MDN", "MDN"), ("A", "DNa01+02 L-R")]
    r = {**r, "A": asymmetry(r)}
    mean = {k: v.mean(axis=0) for k, v in r.items()}
    lines = []
    for j, group in enumerate((traces, dn)):
        title = "VPN rates (Hz)" if j == 0 else "DN readouts (Hz)"
        ax = _strip(fig, (0.66, 0.52 - 0.44 * j, 0.32, 0.31), t, [mean[k] for k, _ in group], title, p)
        for i, (k, lab) in enumerate(group):
            lines.append((k, ax.plot([], [], color=p.series[i], lw=1.8, label=lab)[0]))
        ax.legend(fontsize=7, frameon=False, ncols=4, loc="lower left", bbox_to_anchor=(0.0, 1.0))
        lines.append((None, ax.axvline(t[0], color=p.ink, lw=0.8)))
    clock = fig.text(0.99, 0.97, "", ha="right", va="top", fontsize=11, color=p.ink)
    with vanim.AnimationWriter(out, fps=cfg.movie_fps, size=cfg.movie_size) as wr:
        for f in range(st.n_frames):
            eyes[0].set_array(cols[f, 1])
            eyes[1].set_array(cols[f, 0])
            for i, sc in enumerate(maps):
                sc.set_array(ds[f, i])
            for k, ln in lines:
                if k is None:
                    ln.set_xdata([t[f], t[f]])
                else:
                    ln.set_data(t[: f + 1], mean[k][: f + 1])
            clock.set_text(f"t = {t[f]:+.2f} s")
            wr.add_frame(fig)


# -- run ----------------------------------------------------------------------------------------------------


def relay_gate_table(run_dir: Path, root: Path | None = None) -> int:
    """Figures only: a run's gate table redrawn with the current layout from its results.yaml (the trials
    from its run card), saved as ``gate_table_relaid`` (light and dark) beside the run's figures. No engine,
    no MLflow; existing files are refused, not overwritten."""
    res = yaml.safe_load((run_dir / "results.yaml").read_text(encoding="utf-8"))
    trials = yaml.safe_load((run_dir / "run_card.yaml").read_text(encoding="utf-8"))["config"]["trials"]
    name = "gate_table_relaid"
    there = sorted(figure_dir(FIG_EXPERIMENT, res["run"], root).glob(f"{name}.*"))
    if there:
        raise SystemExit(f"{there[0].parent}: {name} exists; refusing to overwrite (use --fig-root)")
    args = (res["gates"], trials, res["hygiene_through_sampler"], res["operating_point"]["note"])
    for path in save_themed(
        fig_gate_table, *args, experiment=FIG_EXPERIMENT, run=res["run"], name=name, root=root
    ):
        log(f"wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "experiments/D1_gates/gates_bcd.yaml")
    ap.add_argument(
        "--gate-table",
        type=Path,
        metavar="RUN_DIR",
        help="figures only: redraw a run's gate table from its results.yaml (no run)",
    )
    ap.add_argument(
        "--fig-root", type=Path, help="with --gate-table: the figures root (default data/figures)"
    )
    args = ap.parse_args(argv)
    if args.gate_table:
        return relay_gate_table(args.gate_table, args.fig_root)
    cfg = GatesConfig.from_yaml(args.config)
    fit, fit_sha = (None, None) if cfg.scale_factors is None else load_factors(cfg)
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
    tables, udoc = load_units(REPO_ROOT / cfg.ol_units, expect=cfg.ol_units_sha256)
    stims = {n: s for n, s in build_set(scfg).items() if s.params["gate"] in ("b", "d")}

    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd

    fe = FlyvisFrontEnd.load(cfg.device)
    op = im.VpnCurrentOperator.from_map(m, fe.cell_types)
    units = {
        f"units-x{k:g}": OlUnits(tables, udoc["record"], fe.cell_types, op.vpn_ids, multiple=k)
        for k in cfg.unit_multiples
    }
    act0 = fe.run(np.full((2, 1, LATTICE.n_columns), GREY, dtype=np.float32)).data[:, 0]  # (eyes, types, 721)
    grey = {"no-units": grey_current(op, None, act0)} | {
        n: grey_current(op, u, act0) for n, u in units.items()
    }

    t0 = time.perf_counter()
    graph = load_malecns(variant=cfg.weights_variant)
    core = core_neurons(graph)
    w = connectome_weights(graph, core)
    sources = {"male-cns": dict(graph.sources)}
    del graph
    core_ids = pd.Index(core["neuron_id"])
    vpn_idx = core_ids.get_indexer(op.vpn_ids)
    if (vpn_idx < 0).any():
        raise SystemExit(f"{(vpn_idx < 0).sum()} VPNs of the input map are not core neurons")
    groups = group_index(m, core_ids)
    w_vpn = as_signed_csr(w[vpn_idx][:, vpn_idx])
    log(
        f"core {len(core):,} neurons, {w.nnz:,} edges; VPNs {len(vpn_idx):,} ({w_vpn.nnz:,} VPN-VPN edges); "
        f"{time.perf_counter() - t0:.0f} s"
    )

    sources |= {
        "input_map": {"path": cfg.input_map, **m.hashes()},
        "ol_units": {"path": cfg.ol_units, "sha256": udoc["sha256"]},
        "flyvis": im.flyvis_identity(),
        "stimuli_config_sha256": scfg.config_hash(),
    }
    docs = {p: yaml.safe_load((REPO_ROOT / p / "manifest.yaml").read_text()) for p in cfg.instances}
    if docs:
        sources["instances"] = {
            p: {k: d[k] for k in ("rung", "seed", "generator", "source_sha256", "edges_content_sha256")}
            for p, d in docs.items()
        }
    if fit is not None:
        sources["scale_factors"] = {"path": cfg.scale_factors, "sha256": fit_sha}
    card = build_run_card(cfg)
    key = canonical_json(
        {
            "config": cfg.model_dump(mode="json"),
            "sources": sources,
            "git": [card.provenance.git_sha, card.provenance.git_dirty],
        }
    )
    h = hashlib.sha256(key.encode()).hexdigest()[:16]
    run = f"{cfg.run_id}-{h}"
    out = DERIVED / h
    out.mkdir(parents=True, exist_ok=False)
    manifest = {"config": str(args.config), "config_hash": card.provenance.config_hash, "sources": sources}
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    card.write(out / "run_card.yaml")
    client, run_id = mlflow_run(
        MLFLOW_EXPERIMENT, run, {**card.tags(), "smoke": "true", "s_applied": "false"}
    )
    for f in (out / "manifest.yaml", out / "run_card.yaml", args.config):
        client.log_artifact(run_id, str(f))
    log(f"run {run}: {out}; MLflow run {run_id}")
    try:
        results = chain(
            cfg, stims, m, cams, fe, op, units, act0, grey, w, core, w_vpn, vpn_idx, groups,
            run, out, client, run_id, point_note(args.config), fit,
        )  # fmt: skip
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    results |= {"run": run, "mlflow_run_id": run_id, "status": SMOKE, "time_scaling": S_NOTE}
    (out / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False), encoding="utf-8")
    client.log_artifact(run_id, str(out / "results.yaml"))
    client.set_terminated(run_id, status="FINISHED")
    log(f"done: {out / 'results.yaml'}")
    return 0


def instance_label(path: str, core: pd.DataFrame) -> tuple[str, Any]:
    """Short name and core weights of a ladder instance ("connectome" for the identity)."""
    w, doc = instance_weights(REPO_ROOT / path, core)
    return ("connectome" if doc["rung"] == "identity" else f"{doc['rung']}-{Path(path).name[:6]}"), w


def chain(
    cfg, stims, m, cams, fe, op, units, act0, grey, w, core, w_vpn, vpn_idx, groups, run, out, client, run_id,
    point, fit,
):  # fmt: skip
    """Stimuli -> sampler -> flyvis -> currents -> g_fe -> core per variant (times the instance's scale
    factors from ``fit``, if any) -> gates (and on the verdict half), figures, movies."""
    centre = m.directions().dirs[0, LATTICE.central_index]
    sm = m.sampler()
    t0 = time.perf_counter()
    frame = eye_tangent_frame(centre, "R")
    cols, paths = world_columns(stims, frame, lambda sc: sm.sample(render(sc, cams, cfg.supersample)))
    log(f"rendered and sampled {len(cols)} stimuli in {time.perf_counter() - t0:.0f} s")
    hyg = hygiene(cols, stims)
    for name, rec in paths.items():
        hyg[name]["rematched_through_sampler"] = rec

    t0 = time.perf_counter()
    cur: dict[str, dict[str, np.ndarray]] = {}
    ds: dict[str, np.ndarray] = {}
    for name in stims:
        c, ds[name] = front_end(fe, op, units, cols[name], act0)
        for v, x in c.items():
            cur.setdefault(v, {})[name] = held(x, grey[v])
    fe_s = time.perf_counter() - t0
    log(f"flyvis and currents for {len(stims)} stimuli in {fe_s:.0f} s")
    cur_stats = {
        v: {n: {"mean_abs": float(np.abs(x).mean()), "max_abs": float(np.abs(x).max())} for n, x in d.items()}
        for v, d in cur.items()
    }

    t0 = time.perf_counter()
    cal = calibrate_g_fe(w_vpn, cur["no-units"], cfg)
    log(
        f"g_fe {cal['g_fe']:g}: mean VPN rate {cal['vpn_rate_at_g_fe_hz']:.1f} Hz "
        f"(target {cfg.g_fe_target_hz:g}); {time.perf_counter() - t0:.0f} s"
    )
    cal_s = time.perf_counter() - t0
    if cfg.device == "cuda":
        log(f"GPU peak allocated after the g_fe grid {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    base = round(cfg.baseline_ms / FRAME_MS)
    loom_names = {k: next(n for n in stims if n.startswith(f"bc_{k}_")) for k in LOOM_SET}
    sets = {"bc": list(loom_names.values()), "d": [n for n in stims if stims[n].params["gate"] == "d"]}
    rates: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    gates: dict[str, Any] = {}
    core_stats: dict[str, Any] = {}
    wall: dict[str, Any] = {}
    verdict: dict[str, Any] = {}
    for path in cfg.instances or [None]:
        inst, wi = ("connectome", w) if path is None else instance_label(path, core)
        inst_cur = cur
        if fit is not None:
            gain = type_gain(core["type"], fit["factors"][path])
            wi = scaled_weights(wi, gain)
            g = gain[vpn_idx].astype(np.float32)
            inst_cur = {v: {n: x * g for n, x in d.items()} for v, d in cur.items()}
            log(f"{inst}: scale factors {fit['factors'][path]}")
        for variant, currents in inst_cur.items():
            key = inst if variant == "no-units" else f"{inst} {variant}"
            rates[key], core_stats[key], wall[key] = {}, {}, {}
            for gate, names in sets.items():
                r, cs, t_set = run_set(wi, currents, names, cal["g_fe"], groups, vpn_idx, cfg, key)
                rates[key] |= r
                core_stats[key] |= cs
                wall[key][gate] = {"wall_s": t_set, "per_trial_s": t_set / cfg.trials,
                                   "per_stimulus_trial_s": t_set / cfg.trials / len(names)}  # fmt: skip
            r = rates[key]
            onset = stims[loom_names["loom"]].onset_frame
            gates[key] = {"bc": gate_b_c(r, loom_names, onset, base), "d": gate_d(r, stims, base)}
            log(f"{key}: {yaml.safe_dump(gate_rows({key: gates[key]}), width=200)}")
            if fit is not None:
                h = trials_from(r, fit["fit_trials"])
                verdict[key] = {"bc": gate_b_c(h, loom_names, onset, base), "d": gate_d(h, stims, base)}
                log(f"{key}, verdict half: {yaml.safe_dump(gate_rows({key: verdict[key]}), width=200)}")
        del wi
    gpu_peak = torch.cuda.max_memory_allocated() / 1e9 if cfg.device == "cuda" else None
    log(f"GPU peak allocated {gpu_peak} GB")

    np.savez_compressed(
        out / "rates.npz",
        **{f"{v}__{n}__{g}": x for v, d in rates.items() for n, gs in d.items() for g, x in gs.items()},
    )
    for k, x in {
        "g_fe": cal["g_fe"],
        **{f"{v}.b.{g}": e["all"] for v, gt in gates.items() for g, e in gt["bc"].items() if "all" in e},
        **{
            f"{v}.c.{g}.{part}_loom": gt["bc"][g][part][field][loom_names["loom"]]
            for v, gt in gates.items()
            for g in ("DNp01_R", "MDN")
            for part, field in (("baseline", "raised_fraction"), ("spikes", "spike_fraction"))
        },
        **{f"{v}.d.{s}": e["fraction"] for v, gt in gates.items() for s, e in gt["d"].items()},
        **{f"{v}.wall_s.{g}": e["wall_s"] for v, gw in wall.items() for g, e in gw.items()},
        **({"gpu_peak_allocated_gb": gpu_peak} if gpu_peak is not None else {}),
    }.items():
        client.log_metric(run_id, k, float(x))

    def figure(builder: Any, *a: Any, name: str) -> None:
        log_figures(
            save_themed(builder, *a, experiment=FIG_EXPERIMENT, run=run, name=name), run_id, client=client
        )

    figure(fig_gate_table, gates, cfg.trials, hyg, point, name="gate_table")
    figure(fig_g_fe, cal, name="g_fe_calibration")
    loom_t = stims[loom_names["loom"]].time
    for variant, r in rates.items():
        bc = {n: r[n] for n in loom_names.values()}
        panels = [
            ("LPLC2, right side (gate b)", lambda x: x["LPLC2_R"]),
            ("LC4, right side (gate b)", lambda x: x["LC4_R"]),
            ("giant fibre DNp01, right (gate c)", lambda x: x["DNp01_R"]),
            ("MDN, all four (gate c)", lambda x: x["MDN"]),
        ]
        figure(
            fig_timecourses,
            bc,
            loom_t,
            panels,
            f"Loom set through the chain, {variant}",
            name=f"bc_timecourses_{variant}",
        )
        for v in panorama_speeds(stims):
            d = {
                n: r[n]
                for n, s in stims.items()
                if s.params["gate"] == "d" and (s.params["kind"] == "static_grating" or n.endswith(f"_v{v}"))
            }
            panels = [("DNa01 + DNa02, left minus right (gate d)", asymmetry)]
            panels += [
                (g.replace("_", " "), lambda x, g=g: x[g])
                for g in ("DNa01_L", "DNa01_R", "DNa02_L", "DNa02_R")
            ]
            t = stims[next(iter(d))].time
            figure(
                fig_timecourses,
                d,
                t,
                panels,
                f"Panoramas at {v} deg/s (d0: counter-clockwise), {variant}",
                name=f"d_timecourses_v{v}_{variant}",
            )

    for name in cfg.movies:
        path = vanim.animation_path(FIG_EXPERIMENT, run, name)
        make_movie(name, stims[name], cols[name], ds[name], next(iter(rates.values()))[name], cfg, path)
        log_figures([path], run_id, client=client, artifact_path="animations")
        log(f"movie {path}")

    scaled = {}
    if fit is not None:
        scaled = {
            "scale_factors": {
                "path": cfg.scale_factors,
                "factors": {p: fit["factors"][p] for p in cfg.instances},
                "fit_trials": [0, fit["fit_trials"]],
                "verdict_trials": [fit["fit_trials"], cfg.trials],
            },
            "gates_verdict_half": verdict,
        }
    return scaled | {
        "operating_point": {
            "gain_mv": cfg.gain_mv,
            "drive": cfg.drive,
            "drive_mv": cfg.drive_mv,
            "drive_hz": cfg.drive_hz,
            **({} if cfg.kick_frac is None else {"kick_frac": cfg.kick_frac}),
            "warmup_ms": cfg.warmup_ms,
            "note": point,
        },
        "device": cfg.device,
        "instances": cfg.instances or ["male-cns connectome"],
        "g_fe_calibration_s": cal_s,
        "wall_time": wall,
        "gpu_peak_allocated_gb": gpu_peak,
        "g_fe": cal,
        "hygiene_through_sampler": hyg,
        "current_stats": cur_stats,
        "frontend_s": fe_s,
        "core": core_stats,
        "gates": gates,
        "not_run": [
            "gate (d) LPTC sub-check: the LPTC set's male-cns types are not fixed ([verify] in docs/04 E5)"
        ],
    }


def panorama_speeds(stims: dict[str, LatticeStimulus]) -> list[str]:
    """Speed suffixes of the panoramas ('15', '30', '60')."""
    return sorted(
        {n.rsplit("_v", 1)[1] for n, s in stims.items() if s.params["kind"] == "panorama"}, key=float
    )


if __name__ == "__main__":
    sys.exit(main())
