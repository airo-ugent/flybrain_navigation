"""D1 gate stimuli through the pinned flyvis member on CPU: results, figures, movies and MLflow (docs/04 E1).

One pipeline, two modes: stimuli -> frames per path -> flyvis -> readout -> figures and movies ->
data/derived/D1_gates/<run>/ (results.yaml, stimuli.json, run_card.yaml) and MLflow experiment "D1-stimuli".

- Default: the registered set of ``experiments/D1_gates/stimuli.yaml`` put on the lattice directly, gates
  (a) to (d). Gate (a) is not decided here: its reference is the wrapper's own golden (same code, stimuli
  and member), so the run reports whether the golden is reproduced. The (b)/(c) LPLC2-feed and LC4-feed
  numbers are front-end proxies only: LPLC2 and LC4 are core neurons.
- ``--through-sampler``: gate (a) on three path kinds (``experiments/D1_gates/through_sampler.yaml``): the
  lattice, a sampler path (the grating laid on the sphere, rendered through the fisheye models and sampled
  with W) and a direct path (the same world grating at the column directions, no render, no W).

    scripts/polite_run.sh -c 16 -m 64G -- uv run --frozen --extra frontend python -I \\
        scripts/run_d1_stimuli.py [--through-sampler] [--movies config|all|none] [--no-mlflow]
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import json
import os
import sys
import textwrap
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from matplotlib.ticker import MaxNLocator

from flybrain.config import RunConfig, canonical_json, sha256_hex
from flybrain.frontend.eye_sampler import (
    EYES,
    SamplerParams,
    analytic_directions,
    base_cameras,
    cached_sampler,
    eye_tangent_frame,
    eyemap_available,
    eyemap_directions,
    render,
    sph,
    tangent_deg,
)
from flybrain.frontend.flyvis_wrapper.lattice import LATTICE
from flybrain.frontend.flyvis_wrapper.pin import INTER_COLUMN_DEG
from flybrain.frontend.flyvis_wrapper.stimuli import GREY, LatticeStimulus
from flybrain.frontend.stimuli import (
    EDGE_TOL_DEG,
    D1StimulusConfig,
    EyePath,
    ThroughSamplerConfig,
    baseline_delta,
    build_set,
    drive,
    field_sum,
    grating_control_hygiene,
    grating_dsi,
    grating_field,
    grating_name,
    lc4_feed_map,
    lplc2_feed_map,
    luminance,
    motion_energy,
    orientation_of,
    outward_weights,
    panorama_name,
    path_summary,
    quadrature_scenes,
    render_quadratures,
    run_frontend,
    stimulus_sha256,
    surround_mask,
    world_stimulus,
)
from flybrain.provenance.run_card import REPO_ROOT, RunCard, build_run_card, mlflow_run
from flybrain.viz import animate as vanim
from flybrain.viz import figures as vfig
from flybrain.viz.style import HAIR_W, MARKERS, Palette, Theme, palette, theme_context

DERIVED = REPO_ROOT / "data" / "derived"
SAMPLER_CONFIG = REPO_ROOT / "experiments" / "D1_gates" / "through_sampler.yaml"
GOLDEN_TOL = 1e-4  # max |DSI - golden DSI| for "golden reproduced" (float32 voltages, same code path)
GATE_A_STATUS = "gate (a) not run (needs the eye sampler and an independent flyvis reference)"
LATTICE_PATH = "lattice"
REFERENCE_NOTE = (
    "reference undecided (PI): lattice direct (flyvis' own 5.8 deg lattice) or the same column directions "
    "without the sampler (<directions>-direct); ratios against both are reported"
)
HEX_NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))
# Second encoding for series identity (slot 3, aqua, is under 3:1 on the light surface).
LINE_STYLES = ("-", (0, (6, 2)), (0, (1, 1.5)), (0, (4, 1.5, 1, 1.5)))
LOOM_LABELS = {"loom": "loom", "recede": "receding", "translate": "translating (energy-matched)",
               "dim": "dimming (luminance-matched)"}  # fmt: skip


# -- flyvis -------------------------------------------------------------------------------------------


def frontend_qrtf(timing: list[dict[str, float]]) -> dict[str, float]:
    """qRTF of the flyvis runs: wall seconds per model second, per batch call and per stimulus."""
    wall = sum(t["wall_s"] for t in timing)
    model_batch = sum(t["model_s"] for t in timing)
    model_stim = sum(t["model_s"] * t["n_stimuli"] for t in timing)
    return {
        "wall_s": wall,
        "qrtf_batched": wall / model_batch if model_batch else float("nan"),
        "qrtf_per_stimulus": wall / model_stim if model_stim else float("nan"),
    }


def load_frontend(keep: tuple[str, ...]) -> Any:
    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd

    fe = FlyvisFrontEnd.load()
    missing = [t for t in keep if t not in fe.cell_types]
    if missing:
        raise SystemExit(f"cell types not in flyvis: {missing}")
    return fe


# -- gate (a) readout (both modes) ----------------------------------------------------------------------


def golden_dsi(cfg: D1StimulusConfig) -> np.ndarray:
    """(type, speed) DSI of the wrapper golden."""
    return np.asarray(np.load(REPO_ROOT / cfg.reference_golden, allow_pickle=False)["dsi"], dtype=np.float64)


def gate_a_verdict(
    summaries: dict[str, dict[str, Any]], primary: str, fraction: float, types: tuple[str, ...]
) -> dict[str, Any]:
    """Ratios of every path against the lattice-direct reference; the gate reading on ``primary``.

    A sampler path whose direct counterpart ("eyemap.R" -> "eyemap-direct.R") ran also gets
    ``against_direct``, the sampler's effect alone. Which reference is docs/04's "flyvis reference" is open
    for the PI, so both are reported and the top-level numbers stay those against the lattice.
    """

    def ratios(s: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
        r_avg = np.array([ref["speed_averaged_dsi"][t] for t in types])
        ratio = np.array([s["speed_averaged_dsi"][t] for t in types]) / np.where(r_avg > 0, r_avg, np.nan)
        rom = s["median_speed_averaged_dsi"] / ref["median_speed_averaged_dsi"]
        reg = s["centre_region"]["median_over_types"] / ref["centre_region"]["median_over_types"]
        pd_s, pd_r = s["preferred_deg"], ref["preferred_deg"]
        return {
            "ratio_of_medians": float(rom),
            "median_of_per_type_ratios": float(np.nanmedian(ratio)),
            "per_type_ratio": dict(zip(types, map(float, ratio), strict=True)),
            "centre_region_ratio_of_medians": float(reg),
            "meets_fraction": bool(rom >= fraction),
            "preferred_shift_deg": {
                t: {v: float(((pd_s[t][v] - pd_r[t][v] + 180) % 360) - 180) for v in pd_s[t]} for t in types
            },
        }

    def cmp(x: bool) -> str:
        return f"{'>=' if x else '<'} {fraction:g}"

    ref = summaries[LATTICE_PATH]
    out: dict[str, Any] = {"reference": REFERENCE_NOTE, "threshold_fraction": fraction, "paths": {}}
    for key, s in summaries.items():
        if key == LATTICE_PATH:
            continue
        out["paths"][key] = ratios(s, ref)
        d, e = key.split(".")
        dk = f"{d}-direct.{e}"
        if not d.endswith("-direct") and dk in summaries:
            out["paths"][key]["against_direct"] = {"reference": dk, **ratios(s, summaries[dk])}
    p = out["paths"][primary]
    out["primary"] = primary
    for k in ("ratio_of_medians", "median_of_per_type_ratios", "meets_fraction"):
        out[k] = p[k]
    status = (
        f"{primary}: median DSI {summaries[primary]['median_speed_averaged_dsi']:.3f} against "
        f"{ref['median_speed_averaged_dsi']:.3f} lattice direct, ratio {p['ratio_of_medians']:.3f} "
        f"({cmp(p['meets_fraction'])})"
    )
    ad = p.get("against_direct")
    if ad is not None:
        dk = ad["reference"]
        out["sampler_effect"] = {
            **{
                k: ad[k]
                for k in ("reference", "ratio_of_medians", "median_of_per_type_ratios", "meets_fraction")
            },
            "directions_effect_ratio_of_medians": out["paths"][dk]["ratio_of_medians"],
        }
        status += (
            f"; against {dk} (sampler alone) {ad['ratio_of_medians']:.3f} ({cmp(ad['meets_fraction'])}), "
            f"{dk} against lattice direct {out['paths'][dk]['ratio_of_medians']:.3f}"
        )
    out["status"] = status + (
        "; provisional until the PI registers the flyvis reference (lattice-direct, or the same directions "
        "without the sampler)"
    )
    return out


# -- lattice-direct readout of gates (a) to (d) -------------------------------------------------------------


def analyse(
    cfg: D1StimulusConfig,
    stims: dict[str, LatticeStimulus],
    volts: dict[str, np.ndarray],
    keep: tuple[str, ...],
    dt_s: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Returns (results for YAML/MLflow, arrays for figures)."""
    ro = cfg.readouts
    ds_idx = [keep.index(t) for t in ro.direction_selective]
    lp_idx = [keep.index(t) for t in ro.lplc2_feed]
    lc_idx = [keep.index(t) for t in ro.lc4_feed]
    c = LATTICE.central_index
    res: dict[str, Any] = {}
    arr: dict[str, Any] = {}

    # gate (a): central-column DSI exactly as the wrapper golden
    va = {n: volts[n][ds_idx] for n, s in stims.items() if s.params["gate"] == "a"}
    tab = grating_dsi(cfg, stims, va, dt_s)
    s = path_summary(tab, cfg, stims, va, dt_s)
    ref_dsi = golden_dsi(cfg)
    ref_median = float(np.median(ref_dsi.mean(axis=1)))
    median = s["median_speed_averaged_dsi"]
    threshold = cfg.dsi_threshold_fraction * ref_median
    max_diff = float(np.abs(tab["dsi"][:, :, c] - ref_dsi).max())
    reproduced = bool(max_diff <= GOLDEN_TOL)
    res["a"] = {
        "readout": "central column, peak rectified voltage after a 0.5 s onset skip (wrapper golden)",
        "path": "lattice direct (no eye sampler yet)",
        "dsi": s["dsi"],
        "preferred_deg": s["preferred_deg"],
        "median_speed_averaged_dsi": median,
        "reference": f"{cfg.reference_golden} (the wrapper's own golden: same code, stimuli and member)",
        "reference_median_speed_averaged_dsi": ref_median,
        "threshold": threshold,
        "threshold_note": "0.8 x the golden median: the threshold if the golden were the flyvis reference",
        "max_abs_dsi_difference_to_reference": max_diff,
        "golden_reproduced": reproduced,
        "golden_tolerance": GOLDEN_TOL,
        "gate_a": GATE_A_STATUS,
        "status": (
            f"golden {'reproduced' if reproduced else 'NOT reproduced'} (max |dDSI| = {max_diff:.3f}); "
            + GATE_A_STATUS
        ),
        "controls": s["controls"],
    }
    arr["a"] = {"peaks": tab["peaks"][..., c], "dsi": tab["dsi"][..., c], "threshold": threshold,
                "median": median, "max_diff": max_diff, "golden_reproduced": reproduced}  # fmt: skip

    # gate (d): field-mean rectified change over all columns, mean over the stimulus window after the skip
    p = cfg.panoramas
    pd0 = stims[panorama_name(p.directions_deg[0], p.speeds_deg_s[0])]
    a0 = pd0.onset_frame + round(cfg.dsi_skip_s / dt_s)
    a1 = pd0.onset_frame + pd0.params["n_stim_frames"]

    def fmean(name: str) -> np.ndarray:
        dv = baseline_delta(volts[name][ds_idx], stims[name].onset_frame)
        return np.clip(dv[:, a0:a1, :], 0, None).mean(axis=(1, 2))  # (type,)

    def by_type(x: np.ndarray) -> dict[str, float]:
        return dict(zip(ro.direction_selective, map(float, x), strict=True))

    pano = {
        f"{d:g}": {f"{v:g}": fmean(panorama_name(d, v)) for v in p.speeds_deg_s} for d in p.directions_deg
    }
    o = f"o{p.directions_deg[0]:g}"
    pstatic = fmean(f"d_static_{o}")
    pcp = {f"{v:g}": fmean(f"d_counterphase_{o}_v{v:g}") for v in p.speeds_deg_s}
    d_a, d_b = (f"{x:g}" for x in p.directions_deg[:2])
    res["d"] = {
        "readout": "field-mean rectified voltage change, all 721 columns, window after a 0.5 s skip",
        "note": "one eye: rotation and translation are the same stimulus here; DNa01/DNa02 need the core",
        "responses": {dd: {v: by_type(x) for v, x in sv.items()} for dd, sv in pano.items()},
        "static": by_type(pstatic),
        "counterphase": {v: by_type(x) for v, x in pcp.items()},
        "asymmetry_index": {
            v: by_type((pano[d_a][v] - pano[d_b][v]) / np.maximum(pano[d_a][v] + pano[d_b][v], 1e-9))
            for v in pano[d_a]
        },
    }
    arr["d"] = {"pano": pano, "static": pstatic, "cp": pcp}

    # gates (b), (c): front-end proxies of the LPLC2 and LC4 inputs
    res["bc"], arr["bc"] = {}, {}
    lm = cfg.looms
    w = outward_weights(ro.lplc2_feed, tuple(lm.centre_deg))
    w_in = outward_weights(ro.lplc2_feed, tuple(lm.centre_deg), inward=True)
    inside = ~surround_mask(cfg.aperture_deg)
    for lv in lm.l_over_v_s:
        tag = f"lv{lv * 1000:g}ms"
        series: dict[str, dict[str, np.ndarray]] = {}
        for kind in LOOM_LABELS:
            name = f"bc_{kind}_{tag}"
            st = stims[name]
            dv_lp = baseline_delta(volts[name][lp_idx], st.onset_frame)
            out_sum = field_sum(lplc2_feed_map(dv_lp, w), inside)
            series[kind] = {
                "lplc2": out_sum,
                "lplc2_opponent": out_sum - field_sum(lplc2_feed_map(dv_lp, w_in), inside),
                "lc4": field_sum(lc4_feed_map(baseline_delta(volts[name][lc_idx], st.onset_frame)), inside),
                "lum": luminance(st.frames),
                "energy": motion_energy(st.frames),
            }
        on = stims[f"bc_loom_{tag}"].onset_frame
        summary: dict[str, Any] = {}
        for key in ("lplc2", "lplc2_opponent", "lc4"):
            pk = {k: float(v[key][on:].max()) for k, v in series.items()}
            summary[key] = {
                "peak": pk,
                "loom_over_dim": pk["loom"] / max(pk["dim"], 1e-12),
                "loom_over_translate": pk["loom"] / max(pk["translate"], 1e-12),
                "loom_over_recede": pk["loom"] / max(pk["recede"], 1e-12),
                "above_both_matched_controls": bool(pk["loom"] > max(pk["dim"], pk["translate"])),
            }
        summary["hygiene"] = {
            "dim_luminance_max_abs_error": float(np.abs(series["dim"]["lum"] - series["loom"]["lum"]).max()),
            "translate_motion_energy_max_abs_error": float(
                np.abs(series["translate"]["energy"] - series["loom"]["energy"]).max()
            ),
            "loom_motion_energy_peak": float(series["loom"]["energy"].max()),
            "translate_n_energy_capped": int(stims[f"bc_translate_{tag}"].params["n_energy_capped"]),
        }
        summary["note"] = (
            "front-end proxies only (LPLC2-feed: outward-weighted rectified T4/T5 change summed over the "
            "aperture; lplc2_opponent: the same minus its inward-weighted counterpart, a stand-in for the "
            "LPi opponency flyvis lacks; LC4-feed: mean rectified Tm/TmY change summed over the aperture); "
            "not gate (b)"
        )
        res["bc"][tag] = summary
        arr["bc"][tag] = series
    return res, arr


# -- gate (a) through the eye sampler: world gratings and the three path kinds ---------------------------
#
# The world gratings and paths are in flybrain/frontend/stimuli.py.


def make_path(
    directions: str, eye: str, scfg: ThroughSamplerConfig, cams: tuple[Any, ...], sampler: bool
) -> EyePath:
    if directions == "eyemap":
        if not eyemap_available():
            raise SystemExit("eye map not downloaded (data/raw/eyemap_T4); use directions: [analytic]")
        d = eyemap_directions()
    else:
        d = analytic_directions()
    sm = cached_sampler(cams, d, SamplerParams(fwhm_deg=scfg.fwhm_deg)) if sampler else None
    e, c = EYES.index(eye), LATTICE.central_index
    if not d.valid[e, c]:
        raise SystemExit(f"{directions} eye {eye}: the central column has no direction")
    return EyePath(directions, eye, d, eye_tangent_frame(d.dirs[e, c], eye), sm, cams, scfg.supersample)


def single_frame(st: LatticeStimulus, path: EyePath, cfg: D1StimulusConfig, k: int) -> np.ndarray:
    """Frame k of ``st`` on ``path``, rendered and sampled on its own (no quadrature): the check."""
    fld = grating_field(path.frame, orientation_of(st), cfg)
    pr = st.params
    t = float(st.time[k])
    w = 2.0 * np.pi * float(pr.get("temporal_frequency_hz", 0.0))
    on = -1e-9 < t < pr["n_stim_frames"] * st.dt - 1e-9

    def scene(d: np.ndarray) -> np.ndarray:
        amp, ph = fld(d)
        if not on:
            return np.zeros(len(d))
        if pr["kind"] == "counterphase_grating":
            return amp * np.sin(ph) * np.cos(w * t)
        return amp * np.sin(ph - w * t)

    return np.clip(GREY + path.columns(scene), 0.0, 1.0)


def centre_region(tab: dict[str, np.ndarray], region: np.ndarray, types: tuple[str, ...]) -> dict[str, Any]:
    """Secondary readout: median DSI (mean over speeds) over the columns in ``region``."""
    med = np.median(tab["dsi"][:, :, region].mean(axis=1), axis=1)
    return {
        "n_columns": int(region.sum()),
        "median_dsi_per_type": dict(zip(types, map(float, med), strict=True)),
        "median_over_types": float(np.median(med)),
    }


def lattice_geometry(path: EyePath) -> dict[str, float]:
    """Local spacing (deg per column) and rotation (deg) of the lattice at the centre in the eye's frame.

    The six neighbours of the central column in the tangent plane against their planar lattice positions:
    rotation is the mean angle from lattice +x/+y to anterior/dorsal (anticlockwise), spacing their mean
    distance.
    """
    e = path.index
    nb = LATTICE.index_of(np.array([u for u, _ in HEX_NEIGHBOURS]), np.array([v for _, v in HEX_NEIGHBOURS]))
    ok = path.dirs.valid[e, nb]
    xy_t = tangent_deg(path.dirs.dirs[e, nb[ok]], path.frame)
    xy_l = LATTICE.xy[nb[ok]] - LATTICE.xy[LATTICE.central_index]
    ang = np.angle((xy_t[:, 0] + 1j * xy_t[:, 1]) / (xy_l[:, 0] + 1j * xy_l[:, 1]))
    return {
        "n_neighbours": int(ok.sum()),
        "spacing_deg": float(np.hypot(*xy_t.T).mean()),
        "rotation_deg": float(np.degrees(np.angle(np.exp(1j * ang).mean()))),
    }


def aperture_rho(path: EyePath) -> np.ndarray:
    """(721,) world angle (deg) of each column from the eye's central column; inf without a direction."""
    e = path.index
    rho = np.full(LATTICE.n_columns, np.inf)
    valid = path.dirs.valid[e]
    rho[valid] = np.hypot(*tangent_deg(path.dirs.dirs[e][valid], path.frame).T)
    return rho


def path_coverage(path: EyePath, cfg: D1StimulusConfig, region: np.ndarray) -> dict[str, Any]:
    """Which columns and cameras the grating aperture covers on a sampler path, and which are unreached."""
    e, sm = path.index, path.sm
    valid, cov = path.dirs.valid[e], path.covered
    az, el = (x[e] for x in path.dirs.azimuth_elevation_deg())
    rho = aperture_rho(path)
    inside = valid & (rho <= cfg.aperture_deg + EDGE_TOL_DEG)
    lattice_inside = ~surround_mask(cfg.aperture_deg)
    dom = sm.assignment[e].argmax(-1)
    feathered = valid & (sm.assignment[e].max(-1) < 1.0)
    rows = np.arange(LATTICE.n_columns) + e * LATTICE.n_columns
    share = np.stack([np.asarray(sm.W[k][rows].sum(axis=1)).ravel() for k in sm.cam_ids], axis=1)
    cin = inside & cov
    # pixels whose ray lies inside the aperture (the grating's image footprint, used by W or not)
    ind = render(
        lambda x: (np.hypot(*tangent_deg(x, path.frame).T) <= cfg.aperture_deg + EDGE_TOL_DEG).astype(float),
        path.cams,
        1,
    )
    c = LATTICE.central_index

    def col(i: int) -> dict[str, Any]:
        return {
            "index": int(i),
            "u": int(LATTICE.u[i]),
            "v": int(LATTICE.v[i]),
            "azimuth_deg": round(float(az[i]), 2),
            "elevation_deg": round(float(el[i]), 2),
            "coverage": round(float(sm.coverage[e, i]), 4),
            "deg_from_centre": round(float(rho[i]), 2),
        }

    return {
        "eye": path.eye,
        "directions": path.dirs.source,
        "centre": {
            "azimuth_deg": float(az[c]),
            "elevation_deg": float(el[c]),
            "covered": bool(cov[c]),
            "coverage": float(sm.coverage[e, c]),
            "camera_weight": dict(zip(sm.cam_ids, map(float, share[c]), strict=True)),
        },
        "aperture_deg": cfg.aperture_deg,
        "columns_in_aperture": int(inside.sum()),
        "columns_in_lattice_aperture_lattice_direct": int(lattice_inside.sum()),
        "columns_in_aperture_covered": int(cin.sum()),
        "columns_in_aperture_unreached": [col(i) for i in np.flatnonzero(inside & ~cov)],
        "lattice_aperture_columns_without_direction": int((lattice_inside & ~valid).sum()),
        "columns_in_aperture_by_camera": {k: int((cin & (dom == j)).sum()) for j, k in enumerate(sm.cam_ids)},
        "columns_in_aperture_feathered": int((cin & feathered).sum()),
        "aperture_weight_share_by_camera": {
            k: float(share[cin, j].sum() / max(cin.sum(), 1)) for j, k in enumerate(sm.cam_ids)
        },
        "aperture_pixels_used_by_camera": {
            k: int(np.unique(sm.W[k][rows[cin]].tocoo().col).size) for k in sm.cam_ids
        },
        "aperture_pixels_by_camera": {k: int((ind[j] > 0.5).sum()) for j, k in enumerate(sm.cam_ids)},
        "eye_covered": int(cov.sum()),
        "eye_valid": int(valid.sum()),
        "eye_unreached_valid": int((valid & ~cov).sum()),
        "eye_without_direction": int((~valid).sum()),
        "centre_region_covered": f"{int((region & cov).sum())} of {int(region.sum())}",
        "lattice_geometry_at_centre": lattice_geometry(path),
        "sampler": {
            "w_sha256": sm.sha256(),
            "calibration_sha256": sm.calibration_sha256,
            "directions_sha256": sm.directions_sha256,
            "params": sm.params.as_dict(),
        },
    }


# -- figures --------------------------------------------------------------------------------------------


def _path_label(key: str) -> str:
    if key == LATTICE_PATH:
        return "lattice direct (5.8 deg lattice)"
    d, e = key.split(".")
    name = "eye map" if d.startswith("eyemap") else "analytic"
    if d.endswith("-direct"):
        return f"{name} directions without the sampler, eye {e}"
    return f"sampler, {name} directions, eye {e}"


def control_note(hygiene: dict[str, dict[str, Any]], gate: str, speed: float | None) -> str:
    """One title line on the grating controls of ``gate``: motion-energy share, not matched."""
    cp = [
        r["energy_mean_ratio"]
        for n, h in hygiene.items()
        if n.startswith(f"{gate}_counterphase") and (speed is None or n.endswith(f"_v{speed:g}"))
        for r in h["against"].values()
    ]
    tail = "; DSI uses the mirrored null direction as the matched control" if gate == "a" else ""
    return (
        f"counterphase: {100 * float(np.nanmean(cp)):.0f}% of the drifting grating's motion energy, not "
        f"matched; static: 0%, no luminance modulation{tail}"
    )


def fig_dsi(a: dict[str, Any], types: tuple[str, ...], speeds: tuple[float, ...], theme: Theme) -> Figure:
    with theme_context(theme) as p:
        fig = vfig.new_figure(theme, 8.0, 4.4)
        ax = fig.subplots()
        x = np.arange(len(types))
        off = np.linspace(-0.18, 0.18, len(speeds))
        for j, v in enumerate(speeds):
            ax.plot(
                x + off[j], a["dsi"][:, j], ls="none", marker=MARKERS[j], color=p.series[j],
                mec=p.surface, mew=1.0, ms=7, label=f"{v:g} deg/s", zorder=3,
            )  # fmt: skip
        avg = a["dsi"].mean(axis=1)
        ax.hlines(avg, x - 0.3, x + 0.3, color=p.ink_secondary, lw=2.0, zorder=2, label="mean over speeds")
        vfig.ref_line(ax, a["threshold"], p, f"0.8 x golden median = {a['threshold']:.3f}: threshold if the "
                       "golden were the flyvis reference", "y")  # fmt: skip
        ax.axhline(a["median"], color=p.muted, lw=HAIR_W, zorder=1)
        ax.annotate(
            f"median over types = {a['median']:.3f}",
            xy=(0.01, a["median"]), xycoords=("axes fraction", "data"), xytext=(0, 4),
            textcoords="offset points", fontsize=8, color=p.ink_secondary,
        )  # fmt: skip
        ax.set_xticks(x, types)
        ax.set_ylim(0, max(0.7, float(a["dsi"].max()) + 0.05))
        ax.set_ylabel("DSI (vector sum, central column)")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right", ncols=4, bbox_to_anchor=(1.0, 1.0))
        rep = "reproduced" if a["golden_reproduced"] else "NOT reproduced"
        ax.set_title(
            f"D1 (a) T4/T5 direction selectivity on lattice gratings (lattice direct, no eye sampler yet): "
            f"median {a['median']:.3f}\nwrapper golden {rep} (max |dDSI| = {a['max_diff']:.3f}); "
            f"{GATE_A_STATUS}"
        )
    return fig


def fig_polar(
    curves: np.ndarray,
    labels: list[str],
    dsi_vals: np.ndarray,
    types: tuple[str, ...],
    dirs: tuple[float, ...],
    title: str,
    theme: Theme,
) -> Figure:
    """Peak response per direction, a polar panel per type: curves (series, type, dir), dsi (type, series)."""
    with theme_context(theme) as p:
        fig = vfig.new_figure(theme, 11.0, 6.4)
        axes = fig.subplots(2, 4, subplot_kw={"projection": "polar"})
        th = np.radians(np.r_[dirs, dirs[0]])
        for i, (ax, t) in enumerate(zip(axes.flat, types, strict=True)):
            for s, curve in enumerate(curves):
                ax.plot(th, np.r_[curve[i], curve[i, 0]], color=p.series[s], lw=2 if s == 0 else 1.4,
                        ls=LINE_STYLES[s % 4], marker=MARKERS[s], ms=3.5)  # fmt: skip
            ax.set_title(f"{t}  DSI " + " / ".join(f"{x:.2f}" for x in dsi_vals[i]), fontsize=9, pad=10)
            ax.set_rticks([])
            ax.set_thetagrids(dirs, fontsize=7)
            ax.grid(color=p.grid, lw=0.6)
            ax.spines["polar"].set_color(p.grid)
        handles = [
            Line2D([], [], color=p.series[s], lw=2, ls=LINE_STYLES[s % 4], marker=MARKERS[s])
            for s in range(len(labels))
        ]
        fig.legend(handles, labels, loc="outside lower center", ncols=min(len(labels), 3), fontsize=8)
        fig.suptitle(title, fontsize=9.5)
    return fig


def fig_timecourses(
    a: dict[str, Any],
    volts: dict[str, np.ndarray],
    cfg: D1StimulusConfig,
    keep: tuple[str, ...],
    t: np.ndarray,
    speed: float,
    hygiene: dict[str, dict[str, Any]],
    theme: Theme,
) -> Figure:
    types, dirs = cfg.readouts.direction_selective, cfg.gratings.directions_deg
    j = cfg.gratings.speeds_deg_s.index(speed)
    c = LATTICE.central_index
    with theme_context(theme) as p:
        fig = vfig.new_figure(theme, 11.0, 5.6)
        axes = fig.subplots(2, 4, sharex=True)
        for i, (ax, ct) in enumerate(zip(axes.flat, types, strict=True)):
            k = int(np.argmax(a["peaks"][i, :, j]))
            kn = (k + len(dirs) // 2) % len(dirs)
            o = f"o{0.0 if ct[-1] in 'ab' else 90.0:g}"
            r = keep.index(ct)
            for s, (lab, name) in enumerate((
                (f"preferred ({dirs[k]:g} deg)", grating_name(dirs[k], speed)),
                (f"null ({dirs[kn]:g} deg)", grating_name(dirs[kn], speed)),
                ("static", f"a_static_{o}"),
                ("counterphase", f"a_counterphase_{o}_v{speed:g}"),
            )):  # fmt: skip
                ax.plot(t, volts[name][r, :, c], color=p.series[s], lw=1.6 if s < 2 else 1.2,
                        ls=LINE_STYLES[s], label=lab)  # fmt: skip
            ax.axvline(0, color=p.muted, lw=HAIR_W)
            ax.set_title(f"{ct}: pref {dirs[k]:g}, null {dirs[kn]:g} deg", fontsize=9)
            if i % 4 == 0:
                ax.set_ylabel("voltage (a.u.)")
            if i >= 4:
                ax.set_xlabel("time from onset (s)")
        handles = [Line2D([], [], color=p.series[s], lw=2, ls=LINE_STYLES[s]) for s in range(4)]
        fig.legend(
            handles, ["preferred", "null", "static", "counterphase"], loc="outside lower center", ncols=4
        )
        fig.suptitle(
            f"D1 (a): central-column T4/T5 voltage at {speed:g} deg/s, preferred and null direction "
            "against the static and counterphase baselines (axis of each type)\n"
            + control_note(hygiene, "a", speed),
            fontsize=10,
        )
    return fig


def fig_panorama(
    d: dict[str, Any],
    types: tuple[str, ...],
    cfg: D1StimulusConfig,
    hygiene: dict[str, dict[str, Any]],
    theme: Theme,
) -> Figure:
    dirs, speeds = cfg.panoramas.directions_deg, cfg.panoramas.speeds_deg_s
    with theme_context(theme) as p:
        fig = vfig.new_figure(theme, 11.0, 4.0)
        axes = fig.subplots(1, len(speeds), sharey=True)
        x = np.arange(len(types))
        for ax, v in zip(axes, speeds, strict=True):
            vs = f"{v:g}"
            series = [
                (f"panorama {dirs[0]:g} deg", d["pano"][f"{dirs[0]:g}"][vs]),
                (f"panorama {dirs[1]:g} deg", d["pano"][f"{dirs[1]:g}"][vs]),
                ("counterphase", d["cp"][vs]),
                ("static", d["static"]),
            ]
            off = np.linspace(-0.27, 0.27, len(series))
            for s, (lab, y) in enumerate(series):
                ax.plot(x + off[s], y, ls="none", marker=MARKERS[s], color=p.series[s], mec=p.surface,
                        mew=0.8, ms=6, label=lab)  # fmt: skip
            ax.set_xticks(x, types, fontsize=8)
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{v:g} deg/s", fontsize=9.5)
            ax.set_ylim(bottom=0)
        axes[0].set_ylabel("field-mean rectified change (a.u.)")
        axes[-1].legend(loc="upper right", fontsize=7.5)
        fig.suptitle(
            "D1 (d), front end only: full-field gratings along the horizontal lattice axis, both directions, "
            "against counterphase and static baselines (one eye; DNa01/DNa02 asymmetry needs the core)\n"
            "full field, no grey surround (deviation from docs/04 section 1.9 item 5, open for the PI); "
            + control_note(hygiene, "d", None),
            fontsize=10,
        )
    return fig


def fig_loom(series: dict[str, Any], t: np.ndarray, tag: str, res: dict[str, Any], theme: Theme) -> Figure:
    with theme_context(theme) as p:
        fig = vfig.new_figure(theme, 13.0, 4.4)
        axes = fig.subplots(1, 3)
        for ax, key, ttl in (
            (axes[0], "lplc2", "LPLC2-feed proxy: outward-weighted T4/T5"),
            (axes[1], "lplc2_opponent", "outward minus inward T4/T5 (LPi stand-in)"),
            (axes[2], "lc4", "LC4-feed proxy: mean Tm/TmY"),
        ):
            for s, kind in enumerate(LOOM_LABELS):
                ax.plot(t, series[kind][key], color=p.series[s], lw=2 if s == 0 else 1.5,
                        ls=LINE_STYLES[s], label=LOOM_LABELS[kind])  # fmt: skip
            ax.axvline(0, color=p.muted, lw=HAIR_W)
            pk = res[key]["peak"]
            ok = (
                "above both matched controls" if res[key]["above_both_matched_controls"] else "NOT above both"
            )
            ax.set_title(
                f"{ttl}\npeak loom {pk['loom']:.3g}, dim {pk['dim']:.3g}, translate {pk['translate']:.3g}, "
                f"recede {pk['recede']:.3g}\n{ok}",
                fontsize=8.5,
            )
            ax.set_xlabel("time from onset (s)")
        axes[0].set_ylabel("summed over the aperture (a.u.)")
        axes[0].legend(loc="upper left", fontsize=8)
        fig.suptitle(
            f"D1 (b)/(c) stimuli, l/|v| = {tag[2:]}: front-end proxies of the LPLC2 and LC4 inputs "
            "(LPLC2 and LC4 themselves are core neurons; this is not gate (b))",
            fontsize=10,
        )
    return fig


def fig_hygiene(series: dict[str, Any], t: np.ndarray, tag: str, theme: Theme) -> Figure:
    with theme_context(theme) as p:
        fig = vfig.new_figure(theme, 11.0, 3.8)
        axes = fig.subplots(1, 2, sharex=True)
        for ax, key, lab in (
            (axes[0], "lum", "luminance: summed (I - 0.5) over columns"),
            (axes[1], "energy", "motion energy: summed |I(k) - I(k-1)| over columns"),
        ):
            for s, kind in enumerate(LOOM_LABELS):
                # the loom is a wide pale band underneath, so a control that matches it stays visible on it
                style = {"lw": 5, "alpha": 0.35, "zorder": 1} if kind == "loom" else {"lw": 1.3, "zorder": 3}
                ax.step(t, series[kind][key], where="mid", color=p.series[s],
                        marker=None if kind == "loom" else MARKERS[s], ms=3.5, label=LOOM_LABELS[kind],
                        **style)  # fmt: skip
            ax.set_title(lab, fontsize=9.5)
            ax.set_xlabel("time from onset (s)")
        axes[0].legend(loc="lower left", fontsize=8)
        fig.suptitle(
            f"Stimulus hygiene of the loom set (l/|v| = {tag[2:]}): dimming matches the loom's luminance, "
            "translating matches its motion energy, frame by frame (loom: wide pale band beneath)",
            fontsize=10,
        )
    return fig


def fig_sampler_dsi(
    summaries: dict[str, dict[str, Any]], verdict: dict[str, Any], types: tuple[str, ...], theme: Theme
) -> Figure:
    keys = list(summaries)
    skeys = [k for k in keys if k != LATTICE_PATH]
    dkeys = [k for k in skeys if "against_direct" in verdict["paths"][k]]
    frac = verdict["threshold_fraction"]
    x = np.arange(len(types))
    with theme_context(theme) as p:
        if dkeys:
            fig = vfig.new_figure(theme, 17.0, 5.0)
            ax, axr, axd = fig.subplots(1, 3, width_ratios=(1.15, 1, 1))
        else:
            fig = vfig.new_figure(theme, 12.0, 4.8)
            ax, axr = fig.subplots(1, 2, width_ratios=(1.15, 1))
        off = np.linspace(-0.3, 0.3, len(keys))
        ref_med = summaries[LATTICE_PATH]["median_speed_averaged_dsi"]
        for s, k in enumerate(keys):
            ax.plot(
                x + off[s], [summaries[k]["speed_averaged_dsi"][t] for t in types], ls="none",
                marker=MARKERS[s], color=p.series[s], mec=p.surface, mew=0.8, ms=7,
                label=f"{_path_label(k)}: median {summaries[k]['median_speed_averaged_dsi']:.3f}",
            )  # fmt: skip
        vfig.ref_line(ax, frac * ref_med, p, f"{frac:g} x lattice-direct median = {frac * ref_med:.3f}", "y")
        ax.set_xticks(x, types)
        ax.set_ylim(
            0, max(0.7, max(max(s["speed_averaged_dsi"].values()) for s in summaries.values()) + 0.22)
        )
        ax.set_ylabel("DSI, central column, mean over speeds")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left", fontsize=6.5, ncols=2)
        ax.set_title("speed-averaged DSI per type", fontsize=10)

        def ratio_panel(axx: Any, rows: list[tuple[str, dict[str, Any]]], ylabel: str, title: str) -> None:
            o = np.linspace(-0.27, 0.27, max(len(rows), 1))
            for s, (k, pr) in enumerate(rows):
                si = keys.index(k)
                axx.plot(
                    x + o[s], [pr["per_type_ratio"][t] for t in types], ls="none", marker=MARKERS[si],
                    color=p.series[si], mec=p.surface, mew=0.8, ms=7,
                    label=f"{_path_label(k)}: ratio of medians {pr['ratio_of_medians']:.3f}",
                )  # fmt: skip
            axx.axhline(1.0, color=p.muted, lw=HAIR_W)
            vfig.ref_line(axx, frac, p, f"{frac:g}", "y")
            vals = [v for _, pr in rows for v in pr["per_type_ratio"].values() if np.isfinite(v)]
            lo, hi = min([frac - 0.05, *vals]), max([1.05, *vals])
            axx.set_ylim(lo, hi + 0.06 * len(rows) * (hi - lo) + 0.02)  # room for the legend above
            axx.set_xticks(x, types)
            axx.set_ylabel(ylabel)
            axx.grid(axis="x", visible=False)
            axx.legend(loc="upper left", fontsize=7)
            axx.set_title(title, fontsize=9.5)

        ratio_panel(
            axr, [(k, verdict["paths"][k]) for k in skeys], "DSI / lattice direct",
            "against lattice direct: sampler and directions together\n"
            "(T4d and T5b are barely selective in member 000)",
        )  # fmt: skip
        if dkeys:
            ratio_panel(
                axd, [(k, verdict["paths"][k]["against_direct"]) for k in dkeys],
                "DSI through the sampler / same directions without it",
                "against the same directions without the sampler:\nthe sampler's effect alone",
            )  # fmt: skip
        fig.suptitle(
            f"D1 (a) through the eye sampler: {textwrap.fill(verdict['status'], 200)}\n{REFERENCE_NOTE}; "
            "central column, peak rectified voltage after a 0.5 s skip, vector-sum DSI over 8 directions",
            fontsize=9,
        )
    return fig


@functools.cache
def _hex_lookup() -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Nearest-column index image of the lattice (Voronoi cells = hexagons), the outside mask, the extent."""
    from scipy.spatial import cKDTree

    xy = LATTICE.xy_deg
    half = float(np.abs(xy).max()) + INTER_COLUMN_DEG * 0.6
    n_px = 181
    g = np.linspace(-half, half, n_px)
    gx, gy = np.meshgrid(g, g)
    dist, idx = cKDTree(xy).query(np.c_[gx.ravel(), gy.ravel()])
    return (
        idx.reshape(n_px, n_px),
        (dist > INTER_COLUMN_DEG * 0.58).reshape(n_px, n_px),
        (-half, half, -half, half),
    )


def hex_image(values: np.ndarray) -> np.ndarray:
    """(721,) column values as a hexagon image, NaN outside the lattice."""
    idx, outside, _ = _hex_lookup()
    img = np.asarray(values, dtype=np.float64)[idx]
    img[outside] = np.nan
    return img


def hex_show(ax: Any, values: np.ndarray, cmap: Any, lo: float, hi: float) -> Any:
    return ax.imshow(hex_image(values), cmap=cmap, vmin=lo, vmax=hi, origin="lower",
                     extent=_hex_lookup()[2], interpolation="nearest")  # fmt: skip


def diverging_cmap(p: Palette) -> LinearSegmentedColormap:
    mid = p.surface_alt if p is palette("light") else p.baseline
    cmap = LinearSegmentedColormap.from_list("d1_div", ["#1c5aa8", p.series[0], mid, p.series[7], "#a32f2e"])
    cmap.set_bad(p.surface)
    return cmap


def sequential_cmap(p: Palette) -> LinearSegmentedColormap:
    cmap = LinearSegmentedColormap.from_list("d1_seq", [p.surface_alt, "#9cc3ef", p.series[0], "#123f78"])
    cmap.set_bad(p.surface)
    return cmap


def grey_cmap(p: Palette) -> Any:
    """Grey colour map with NaN in the surface colour (pixels without a ray, unreached columns)."""
    cm = colormaps["gray"].copy()
    cm.set_bad(p.surface)
    return cm


def _equirect_grid(h: int, w: int) -> np.ndarray:
    """(h * w, 3) unit directions of an equirectangular image, azimuth 180 to -180, elevation 90 to -90."""
    el = 90.0 - (np.arange(h) + 0.5) * 180.0 / h
    az = 180.0 - (np.arange(w) + 0.5) * 360.0 / w
    A, E = np.meshgrid(az, el)
    return sph(A, E).reshape(-1, 3)


def _draw_world(
    ax: Any, pano: np.ndarray, path: EyePath, cfg: D1StimulusConfig, p: Palette, fs: float
) -> Any:
    """Equirectangular stimulus with seams, camera names, the aperture outline and unreached columns."""
    extent = (180.0, -180.0, -90.0, 90.0)
    im = ax.imshow(
        pano, cmap=grey_cmap(p), vmin=0, vmax=1, extent=extent, aspect="auto", interpolation="nearest"
    )
    bor = sorted((float(np.degrees(np.arctan2(c.boresight[1], c.boresight[0]))), c.cam_id) for c in path.cams)
    for i, (a0, _) in enumerate(bor):  # seams halfway between horizontally adjacent boresights
        a1 = bor[(i + 1) % len(bor)][0] + (360.0 if i + 1 == len(bor) else 0.0)
        ax.axvline(((a0 + a1) / 2 + 180) % 360 - 180, color=p.series[3], lw=0.9, ls=(0, (4, 2)))
    for a, cid in bor:
        ax.text(a, 84, cid, ha="center", va="top", fontsize=fs, color=p.series[3],
                bbox={"boxstyle": "square,pad=0.1", "fc": p.surface, "ec": "none", "alpha": 0.8})  # fmt: skip
    phi = np.linspace(0, 2 * np.pi, 361)
    c, ant, dors = path.frame
    r = np.radians(cfg.aperture_deg)
    ring = np.cos(r) * c + np.sin(r) * (np.cos(phi)[:, None] * ant + np.sin(phi)[:, None] * dors)
    raz = np.degrees(np.arctan2(ring[:, 1], ring[:, 0]))
    raz[np.r_[False, np.abs(np.diff(raz)) > 180]] = np.nan
    ax.plot(raz, np.degrees(np.arcsin(np.clip(ring[:, 2], -1, 1))), color=p.series[0], lw=1.0)
    e = path.index
    az, el = (x[e] for x in path.dirs.azimuth_elevation_deg())
    bad = path.dirs.valid[e] & ~path.covered
    ax.plot(az[bad], el[bad], ls="none", marker="x", ms=3.5, color=p.critical, mew=0.9)
    cc = LATTICE.central_index
    ax.plot(az[cc], el[cc], ls="none", marker="+", ms=8, color=p.series[0], mew=1.4)
    ax.set_xlim(180, -180)
    ax.set_ylim(-90, 90)
    ax.set_xticks([180, 90, 0, -90, -180])
    ax.set_yticks([-90, -45, 0, 45, 90])
    ax.tick_params(labelsize=fs - 1)
    return im


def world_scene_on(
    grid: np.ndarray, path: EyePath, cfg: D1StimulusConfig, st: LatticeStimulus
) -> Callable[[int], np.ndarray]:
    """k -> the world stimulus of ``st`` at frame k on direction grid ``grid`` (display only)."""
    s_scene, c_scene = quadrature_scenes(path.frame, orientation_of(st), cfg)
    s, c = s_scene(grid), c_scene(grid)
    a, b = drive(st)
    return lambda k: GREY + a[k] * s + b[k] * c


def fig_sampler_stimulus(
    name: str,
    k: int,
    world: LatticeStimulus,
    lattice: LatticeStimulus,
    path: EyePath,
    cfg: D1StimulusConfig,
    cover: dict[str, Any],
    theme: Theme,
) -> Figure:
    """One frame: world stimulus, column-to-camera map, sampled lattice, lattice direct, difference."""
    e, sm = path.index, path.sm
    valid = path.dirs.valid[e]
    with theme_context(theme) as p:
        fig = vfig.new_figure(theme, 13.0, 8.2)
        gs = fig.add_gridspec(2, 4, height_ratios=(1.05, 1))
        ax_w = fig.add_subplot(gs[0, :])
        _draw_world(ax_w, world_scene_on(_equirect_grid(180, 360), path, cfg, lattice)(k).reshape(180, 360),
                    path, cfg, p, 8.5)  # fmt: skip
        ax_w.set_xlabel("azimuth (deg, + left)", fontsize=8.5)
        ax_w.set_ylabel("elevation (deg)", fontsize=8.5)
        ax_w.set_title(
            f"{name} at t = {world.time[k]:+.2f} s on the sphere (eye_origin, equirectangular): eye "
            f"{path.eye} aperture {cfg.aperture_deg:.1f} deg (blue ring) around the central column (+); "
            "camera seams dashed; x = column the sampler cannot reach "
            f"({cover['eye_unreached_valid']} of {cover['eye_valid']})",
            fontsize=9,
            loc="left",
        )
        # column -> dominant camera
        ax = fig.add_subplot(gs[1, 0])
        n_cam = len(sm.cam_ids)
        dom = sm.assignment[e].argmax(-1).astype(float)
        dom[~valid] = np.nan
        dom[valid & ~path.covered] = n_cam
        cmap = ListedColormap([p.series[i] for i in range(n_cam)] + [p.critical])
        cmap.set_bad(p.surface)
        hex_show(ax, dom, cmap, -0.5, n_cam + 0.5)
        feath = valid & (sm.assignment[e].max(-1) < 1)
        xy = LATTICE.xy_deg
        ax.plot(xy[feath, 0], xy[feath, 1], ls="none", marker=".", ms=1.6, color=p.ink)
        inside = (aperture_rho(path) <= cfg.aperture_deg + EDGE_TOL_DEG).astype(float)
        ax.contour(hex_image(inside), levels=[0.5], colors=[p.ink], linewidths=1.0, origin="lower",
                   extent=_hex_lookup()[2])  # fmt: skip
        ax.set_axis_off()
        ax.set_title(
            "column -> camera (dots: seam feather;\noutline: aperture; blank: no direction)", fontsize=8.5
        )
        handles = [Patch(color=p.series[i], label=c) for i, c in enumerate(sm.cam_ids)]
        handles.append(Patch(color=p.critical, label="unreached"))
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.16), ncols=5, fontsize=7,
                  handlelength=1.0, columnspacing=0.8)  # fmt: skip
        vals_s = world.frames[k].astype(float).copy()
        vals_s[~path.covered | ~valid] = np.nan
        grey = grey_cmap(p)
        for col, vals, ttl, cm, lo, hi in (
            (
                1,
                vals_s,
                f"sampled onto the lattice, eye {path.eye}\n(blank: not reached, grey to flyvis)",
                grey,
                0,
                1,
            ),
            (2, lattice.frames[k], "lattice direct (reference path)", grey, 0, 1),
            (3, vals_s - lattice.frames[k], "sampled minus lattice direct", diverging_cmap(p), -0.6, 0.6),
        ):
            ax = fig.add_subplot(gs[1, col])
            im = hex_show(ax, vals, cm, lo, hi)
            ax.set_axis_off()
            ax.set_title(ttl, fontsize=8.5)
            if col == 3:
                cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02)
                cb.ax.tick_params(labelsize=7)
        geo = cover["lattice_geometry_at_centre"]
        fig.suptitle(
            f"D1 (a) through the eye sampler ({_path_label(path.key)}): lattice x = anterior, y = dorsal; "
            f"at the centre the lattice is {geo['spacing_deg']:.2f} deg per column and turned "
            f"{geo['rotation_deg']:+.1f} deg against the eye frame; {cover['columns_in_aperture']} columns "
            f"inside the world aperture against {cover['columns_in_lattice_aperture_lattice_direct']} on the "
            "lattice",
            fontsize=9.5,
        )
    return fig


# -- movies ---------------------------------------------------------------------------------------------


def describe(st: LatticeStimulus) -> str:
    pr = st.params
    k = pr["kind"]
    if k in ("sine_grating", "panorama"):
        return (
            f"{'panorama' if k == 'panorama' else 'grating'} {pr['direction_deg']:g} deg, "
            f"{pr['speed_deg_s']:g} deg/s, {pr['period_deg']:g} deg period, "
            f"{'full field' if pr.get('full_field') else 'grey surround'}"
        )
    if k == "static_grating":
        return f"static grating, axis {pr['orientation_deg']:g} deg"
    if k == "counterphase_grating":
        return f"counterphase grating, axis {pr['orientation_deg']:g} deg, {pr['temporal_frequency_hz']:g} Hz"
    if k == "translating_disc":
        return f"translating disc {pr['diameter_deg']:g} deg, motion energy matched to the loom"
    lab = {"loom": "looming disc", "recede": "receding disc", "dim": "dimming disc (luminance-matched)"}
    return (
        f"{lab[k.removeprefix('looming_disc_')]}, l/|v| {pr['l_over_v_s'] * 1000:g} ms, "
        f"{pr['start_deg']:g} to {pr['max_deg']:g} deg"
    )


def _hex_axes(fig: Figure, rect: tuple[float, ...], title: str, cmap: Any, lo: float, hi: float, p: Palette,
              fs: float) -> Any:  # fmt: skip
    ax = fig.add_axes(rect)
    ax.set_axis_off()
    ax.set_title(title, fontsize=fs, color=p.ink, loc="left", pad=3)
    return hex_show(ax, np.full(LATTICE.n_columns, np.nan), cmap, lo, hi)


def _colorbar(
    fig: Figure, rect: tuple[float, ...], cmap: Any, lo: float, hi: float, label: str, p: Palette
) -> None:
    cb = fig.colorbar(
        ScalarMappable(Normalize(lo, hi), cmap), cax=fig.add_axes(rect), orientation="horizontal"
    )
    cb.ax.tick_params(labelsize=7, colors=p.muted, labelcolor=p.ink_secondary)
    cb.outline.set_visible(False)
    cb.locator = MaxNLocator(4)
    cb.update_ticks()
    if label:
        cb.set_label(label, fontsize=7.5, color=p.ink_secondary)


def _strip(fig: Figure, rect: tuple[float, ...], t: np.ndarray, ylim: tuple[float, float], title: str,
           p: Palette) -> Any:  # fmt: skip
    """A time-course axis beneath the maps; the caller draws into it frame by frame."""
    ax = fig.add_axes(rect)
    vanim.style_axes(ax, p)
    ax.tick_params(labelsize=7.5)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(*ylim)
    ax.axvline(0, color=p.muted, lw=HAIR_W)
    ax.set_title(title, fontsize=7.5, color=p.ink, loc="left", pad=2)
    ax.set_xlabel("time from onset (s, model time)", fontsize=7.5, color=p.ink_secondary)
    return ax


def _movie_feeds(st: LatticeStimulus, v: np.ndarray, keep: tuple[str, ...], cfg: D1StimulusConfig) -> tuple:
    """(dv, LPLC2-feed map, LC4-feed map, aperture mask or None) of one lattice-direct response."""
    ro = cfg.readouts
    dv = baseline_delta(v, st.onset_frame)
    w = outward_weights(ro.lplc2_feed, tuple(st.params.get("centre_deg", (0.0, 0.0))))
    lp = lplc2_feed_map(dv[[keep.index(t) for t in ro.lplc2_feed]], w)
    lc = lc4_feed_map(dv[[keep.index(t) for t in ro.lc4_feed]])
    mask = None if st.params.get("full_field") else ~surround_mask(float(st.params["aperture_deg"]))
    return dv, lp, lc, mask


def movie_limits(
    stims: dict[str, LatticeStimulus],
    volts: dict[str, np.ndarray],
    keep: tuple[str, ...],
    cfg: D1StimulusConfig,
) -> dict[str, dict[str, float]]:
    """Colour and axis limits per gate: shared by every movie of that gate (tests and controls alike)."""
    ds = [keep.index(t) for t in cfg.readouts.direction_selective]
    acc: dict[str, dict[str, list[float]]] = {}
    for n, st in stims.items():
        a = acc.setdefault(st.params["gate"], {k: [] for k in ("ds", "lp_map", "lc_map", "lp_sum", "lc_sum")})
        dv, lp, lc, mask = _movie_feeds(st, volts[n], keep, cfg)
        a["ds"].append(np.nanpercentile(np.abs(dv[ds]), 99.5))
        a["lp_map"].append(np.nanpercentile(lp, 99.5))
        a["lc_map"].append(np.nanpercentile(lc, 99.5))
        a["lp_sum"].append(field_sum(lp, mask).max() * 1.05)
        a["lc_sum"].append(field_sum(lc, mask).max() * 1.05)
    return {g: {k: max(float(max(v)), 1e-6) for k, v in a.items()} for g, a in acc.items()}


def make_movie(
    name: str,
    st: LatticeStimulus,
    v: np.ndarray,
    keep: tuple[str, ...],
    cfg: D1StimulusConfig,
    limits: dict[str, float],
    out: Path,
) -> Path:
    """Stimulus | T4/T5 (2 x 4) | LPLC2-feed and LC4-feed proxy maps; field sums beneath."""
    p = palette("light")
    ds = [keep.index(t) for t in cfg.readouts.direction_selective]
    dv, lp, lc, mask = _movie_feeds(st, v, keep, cfg)
    t = st.time
    fig = vanim.new_figure(cfg.movies.size, p)
    div, seq, fs = diverging_cmap(p), sequential_cmap(p), 9
    fig.text(0.015, 0.965, f"{name}: {describe(st)}", fontsize=12, color=p.ink, va="top")
    fig.text(
        0.015, 0.925,
        f"gate ({st.params['gate']}), {st.params['role']}; flyvis flow/0000/000 on CPU, 20 ms step; "
        "responses are voltage change from the grey steady state; colour scales shared within the gate",
        fontsize=8.5, color=p.ink_secondary, va="top",
    )  # fmt: skip
    im_s = _hex_axes(
        fig, (0.01, 0.30, 0.29, 0.56), "stimulus on the 721-column lattice", "gray", 0.0, 1.0, p, fs
    )
    if mask is not None:
        im_s.axes.add_patch(
            Circle((0, 0), float(st.params["aperture_deg"]), fill=False, ec=p.series[3], lw=1.0, ls="--")
        )
    lim = limits["ds"]
    ims_ds = [
        _hex_axes(
            fig, (0.315 + (i % 4) * 0.112, 0.585 - (i // 4) * 0.29, 0.105, 0.25), ct, div, -lim, lim, p, fs
        )
        for i, ct in enumerate(cfg.readouts.direction_selective)
    ]
    fig.text(0.315, 0.875, "(a) T4/T5 direction-selective, voltage change", fontsize=fs + 1, color=p.ink)
    im_lp = _hex_axes(
        fig, (0.79, 0.64, 0.18, 0.20), "LPLC2 feed: outward T4/T5 [+]", seq, 0, limits["lp_map"], p, fs
    )
    im_lc = _hex_axes(
        fig, (0.79, 0.335, 0.18, 0.20), "LC4 feed: mean Tm/TmY [+]", seq, 0, limits["lc_map"], p, fs
    )
    fig.text(0.775, 0.875, "loom-related optic-lobe outputs", fontsize=fs + 1, color=p.ink)
    _colorbar(fig, (0.36, 0.27, 0.36, 0.012), div, -lim, lim, "T4/T5 voltage change (a.u.)", p)
    _colorbar(fig, (0.81, 0.625, 0.14, 0.01), seq, 0, limits["lp_map"], "", p)
    _colorbar(fig, (0.81, 0.32, 0.14, 0.01), seq, 0, limits["lc_map"], "", p)
    strips = []  # field sums, each on its own axis
    for k, (ys, lab, key) in enumerate(
        (
            (field_sum(lp, mask), "LPLC2-feed proxy, summed", "lp_sum"),
            (field_sum(lc, mask), "LC4-feed proxy, summed", "lc_sum"),
        )
    ):
        ax = _strip(fig, (0.06 + k * 0.48, 0.07, 0.42, 0.13), t, (0, limits[key]), lab, p)
        strips.append(
            (ys, ax.plot([], [], color=p.series[k], lw=2)[0], ax.axvline(t[0], color=p.ink, lw=1.0))
        )
    clock = fig.text(0.985, 0.965, "", ha="right", va="top", fontsize=11, color=p.ink)
    with vanim.AnimationWriter(out, fps=cfg.movies.fps, size=cfg.movies.size) as wr:
        for f in range(st.n_frames):
            im_s.set_data(hex_image(st.frames[f]))
            for i, im in enumerate(ims_ds):
                im.set_data(hex_image(dv[ds[i], f]))
            im_lp.set_data(hex_image(lp[f]))
            im_lc.set_data(hex_image(lc[f]))
            for ys, line, cur in strips:
                line.set_data(t[: f + 1], ys[: f + 1])
                cur.set_xdata([t[f], t[f]])
            clock.set_text(f"t = {t[f]:+.2f} s   (0.5x real time)")
            wr.add_frame(fig)
    return out


def sampler_movie_limits(
    names: list[str], world: dict[str, LatticeStimulus], volts: dict[str, np.ndarray]
) -> dict[str, float]:
    ds, cen = [], []
    for n in names:
        dv = baseline_delta(volts[n], world[n].onset_frame)
        ds.append(np.nanpercentile(np.abs(dv), 99.5))
        cen.append(np.nanmax(np.abs(dv[:, :, LATTICE.central_index])) * 1.1)
    return {"ds": max(float(max(ds)), 1e-6), "centre": max(float(max(cen)), 1e-6)}


def make_sampler_movie(
    name: str,
    lat: LatticeStimulus,
    world: LatticeStimulus,
    v_world: np.ndarray,
    v_lat: np.ndarray,
    path: EyePath,
    cfg: D1StimulusConfig,
    scfg: ThroughSamplerConfig,
    lim: dict[str, float],
    out: Path,
) -> Path:
    """World stimulus and the four fisheye images | sampled lattice and lattice direct | T4/T5 maps."""
    p = palette("light")
    types = cfg.readouts.direction_selective
    dv = baseline_delta(v_world, world.onset_frame)
    dl = baseline_delta(v_lat, lat.onset_frame)
    c = LATTICE.central_index
    t = world.time
    fig = vanim.new_figure(scfg.movies.size, p)
    div, gray, fs = diverging_cmap(p), grey_cmap(p), 8.5
    a, b = drive(lat)
    s_scene, c_scene = quadrature_scenes(path.frame, orientation_of(lat), cfg)
    img_s, img_c = render(s_scene, path.cams, path.supersample), render(c_scene, path.cams, path.supersample)
    raysok = [~np.isnan(cam.model.pixel_rays()).any(axis=-1) for cam in path.cams]
    pano = world_scene_on(_equirect_grid(90, 180), path, cfg, lat)
    fig.text(
        0.012, 0.975, f"{name} through the eye sampler: {describe(lat)}", fontsize=12, color=p.ink, va="top"
    )
    fig.text(
        0.012, 0.94,
        f"{_path_label(path.key)}; scene at infinity through the four fisheye models, sampled with W "
        f"(FWHM {path.sm.params.fwhm_deg:g} deg); flyvis flow/0000/000, CPU, 20 ms; voltage change from grey",
        fontsize=8, color=p.ink_secondary, va="top",
    )  # fmt: skip
    ax_w = fig.add_axes((0.035, 0.6, 0.30, 0.28))
    im_w = _draw_world(ax_w, pano(0).reshape(90, 180), path, cfg, p, 7)
    ax_w.set_title(
        "stimulus on the sphere (azimuth, elevation in deg)", fontsize=fs, color=p.ink, loc="left", pad=2
    )
    ims_cam = []
    for j, cam in enumerate(path.cams):
        ax = fig.add_axes((0.012 + (j % 2) * 0.168, 0.33 - (j // 2) * 0.2, 0.16, 0.17))
        ax.set_axis_off()
        ax.set_title(f"{cam.cam_id} fisheye (240 x 150)", fontsize=7.5, color=p.ink, loc="left", pad=1)
        ims_cam.append(
            ax.imshow(np.full(raysok[j].shape, np.nan), cmap=gray, vmin=0, vmax=1, interpolation="nearest")
        )
    im_s = _hex_axes(
        fig,
        (0.36, 0.5, 0.2, 0.36),
        f"sampled lattice, eye {path.eye} (blank: not reached)",
        gray,
        0,
        1,
        p,
        fs,
    )
    im_l = _hex_axes(fig, (0.395, 0.13, 0.13, 0.25), "lattice direct (reference)", gray, 0, 1, p, fs)
    lim_ds = lim["ds"]
    ims_ds = [
        _hex_axes(
            fig,
            (0.585 + (i % 4) * 0.103, 0.62 - (i // 4) * 0.24, 0.098, 0.2),
            ct,
            div,
            -lim_ds,
            lim_ds,
            p,
            fs,
        )
        for i, ct in enumerate(types)
    ]
    fig.text(0.585, 0.875, "T4/T5 voltage change through the sampler", fontsize=fs + 1, color=p.ink)
    _colorbar(fig, (0.64, 0.355, 0.3, 0.012), div, -lim_ds, lim_ds, "voltage change (a.u.)", p)
    lines, cursors = [], []
    for k, sub in enumerate((range(0, 4), range(4, 8))):
        ax = _strip(fig, (0.6 + k * 0.205, 0.07, 0.18, 0.2), t, (-lim["centre"], lim["centre"]),
                    f"central column, {types[sub[0]][:2]} (solid sampler, dashed lattice)", p)  # fmt: skip
        for s, i in enumerate(sub):
            ax.plot(t, dl[i, :, c], color=p.series[s], lw=0.9, ls=(0, (3, 2)), alpha=0.8)
            lines.append((i, ax.plot([], [], color=p.series[s], lw=1.6, label=types[i])[0]))
        ax.legend(loc="upper left", fontsize=6.5, ncols=4, handlelength=1.0, columnspacing=0.6)
        cursors.append(ax.axvline(t[0], color=p.ink, lw=0.9))
    clock = fig.text(0.988, 0.975, "", ha="right", va="top", fontsize=11, color=p.ink)
    uncovered = ~path.covered | ~path.dirs.valid[path.index]
    with vanim.AnimationWriter(out, fps=scfg.movies.fps, size=scfg.movies.size) as wr:
        for f in range(world.n_frames):
            im_w.set_data(pano(f).reshape(90, 180))
            for j, im in enumerate(ims_cam):
                im.set_data(np.where(raysok[j], GREY + a[f] * img_s[j] + b[f] * img_c[j], np.nan))
            vs = world.frames[f].astype(float).copy()
            vs[uncovered] = np.nan
            im_s.set_data(hex_image(vs))
            im_l.set_data(hex_image(lat.frames[f]))
            for i, im in enumerate(ims_ds):
                im.set_data(hex_image(dv[i, f]))
            for i, ln in lines:
                ln.set_data(t[: f + 1], dv[i, : f + 1, c])
            for cur in cursors:
                cur.set_xdata([t[f], t[f]])
            clock.set_text(f"t = {t[f]:+.2f} s   (0.5x real time)")
            wr.add_frame(fig)
    return out


# -- outputs: run card, results, MLflow -------------------------------------------------------------------


def d1_run_card(
    cfg: D1StimulusConfig, frontend: dict[str, Any], task: str, config: dict[str, Any]
) -> RunCard:
    """Run card (docs/06 section 6) of a D1 run: ``config`` and its hash, the flyvis member as engine.

    build_run_card takes a RunConfig; the D1 config has no engine or seed of the core, so the card starts
    from a stand-in RunConfig with the flyvis step (ms) as dt. qRTF and flyvis provenance go to results.
    """
    stand_in = RunConfig(
        run_id=cfg.run_id, paper="A", experiment="E1", seed=0, engine="torch_csr", dt=cfg.dt_s * 1000.0
    )
    data = build_run_card(stand_in, task=task).model_dump(mode="json")
    data["config"] = config
    data["provenance"]["config_hash"] = sha256_hex(canonical_json(config))
    data["engine"] = f"flyvis {frontend['member']}"
    return RunCard.model_validate(data)


def lattice_metrics(res: dict[str, Any]) -> dict[str, float]:
    m: dict[str, float] = {}
    for t, row in res["a"]["dsi"].items():
        for v, x in row.items():
            m[f"a.dsi.{t}.v{v}"] = x
    for k in ("median_speed_averaged_dsi", "reference_median_speed_averaged_dsi", "threshold",
              "max_abs_dsi_difference_to_reference"):  # fmt: skip
        m[f"a.{k}"] = res["a"][k]
    m["a.golden_reproduced"] = float(res["a"]["golden_reproduced"])
    for name, h in res["control_hygiene"].items():
        for test, r in h["against"].items():
            m[f"hygiene.{name}.vs.{test}.energy_mean_ratio"] = r["energy_mean_ratio"]
    for k, x in res["frontend_timing"].items():
        m[f"frontend.{k}"] = x
    m["qrtf"] = res["frontend_timing"]["qrtf_batched"]
    for v, row in res["d"]["asymmetry_index"].items():
        for t, x in row.items():
            m[f"d.asym.{t}.v{v}"] = x
    for tag, s in res["bc"].items():
        for key in ("lplc2", "lplc2_opponent", "lc4"):
            for r in ("loom_over_dim", "loom_over_translate", "loom_over_recede"):
                m[f"bc.{tag}.{key}.{r}"] = s[key][r]
        for k, x in s["hygiene"].items():
            m[f"bc.{tag}.hygiene.{k}"] = float(x)
    return m


def sampler_metrics(res: dict[str, Any]) -> dict[str, float]:
    m: dict[str, float] = {}
    for key, s in res["paths"].items():
        for t, row in s["dsi"].items():
            for v, x in row.items():
                m[f"a_sampler.{key}.dsi.{t}.v{v}"] = x
        m[f"a_sampler.{key}.median_speed_averaged_dsi"] = s["median_speed_averaged_dsi"]
        m[f"a_sampler.{key}.centre_region_median"] = s["centre_region"]["median_over_types"]
    for key, r in res["gate_a"]["paths"].items():
        for pre, rr in (("", r), ("vs_direct.", r.get("against_direct"))):
            if rr is None:
                continue
            for k in ("ratio_of_medians", "median_of_per_type_ratios", "centre_region_ratio_of_medians"):
                m[f"a_sampler.{key}.{pre}{k}"] = rr[k]
            for t, x in rr["per_type_ratio"].items():
                m[f"a_sampler.{key}.{pre}ratio.{t}"] = x
    for key, cv in res["coverage"].items():
        m[f"a_sampler.{key}.columns_in_aperture"] = cv["columns_in_aperture"]
        m[f"a_sampler.{key}.columns_in_aperture_unreached"] = len(cv["columns_in_aperture_unreached"])
        m[f"a_sampler.{key}.eye_covered"] = cv["eye_covered"]
        m[f"a_sampler.{key}.centre_coverage"] = cv["centre"]["coverage"]
    m["a_sampler.ratio_of_medians"] = res["gate_a"]["ratio_of_medians"]
    m["a_sampler.meets_fraction"] = float(res["gate_a"]["meets_fraction"])
    se = res["gate_a"].get("sampler_effect")
    if se:
        m["a_sampler.sampler_effect.ratio_of_medians"] = se["ratio_of_medians"]
        m["a_sampler.sampler_effect.meets_fraction"] = float(se["meets_fraction"])
        m["a_sampler.directions_effect.ratio_of_medians"] = se["directions_effect_ratio_of_medians"]
    m["a_sampler.quadrature_check_max_abs"] = res["quadrature_check"]["max_abs_difference"]
    m["a_lattice.max_abs_dsi_difference_to_golden"] = res["lattice_golden"]["max_abs_dsi_difference"]
    for k, x in res["frontend_timing"].items():
        m[f"frontend.{k}"] = x
    return m


def stim_entry(s: LatticeStimulus) -> dict[str, Any]:
    return {"sha256": stimulus_sha256(s), "n_frames": s.n_frames, "onset_frame": s.onset_frame}


def movie_names(
    args: argparse.Namespace, configured: tuple[str, ...], available: Any, where: str
) -> list[str]:
    names = list(args.movie) or {"all": list(available), "none": [], "config": list(configured)}[args.movies]
    unknown = [n for n in names if n not in available]
    if unknown:
        raise SystemExit(f"movie stimuli not in {where}: {unknown}")
    return names


def publish(
    args: argparse.Namespace,
    cfg: D1StimulusConfig,
    run: str,
    t_start: float,
    fe: Any,
    *,
    task: str,
    config: dict[str, Any],
    head: dict[str, Any],
    record: dict[str, Any],
    stim_record: dict[str, Any],
    figures: list[Path],
    movies: list[Path],
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str],
    config_files: list[Path],
) -> None:
    """Write run_card.yaml, results.yaml and stimuli.json, then log everything to MLflow."""
    outdir = DERIVED / cfg.experiment / run
    outdir.mkdir(parents=True, exist_ok=True)
    card = d1_run_card(cfg, fe.provenance(), task, config)
    card_path = card.write(outdir / "run_card.yaml")
    commit, dirty = card.provenance.git_sha, card.provenance.git_dirty
    if dirty:
        print(
            "WARNING: working tree is dirty; this run is not reproducible from a commit (docs/06 principle 4)"
        )
    full = {
        "run": run,
        **head,
        "config_sha256": card.provenance.config_hash,
        "git_commit": commit,
        "git_dirty": dirty,
        "run_card": str(card_path.relative_to(REPO_ROOT)),
        "frontend": fe.provenance(),
        **record,
        "figures": [str(p.relative_to(REPO_ROOT)) for p in figures],
        "movies": [str(p.relative_to(REPO_ROOT)) for p in movies],
        "wall_s": round(time.perf_counter() - t_start, 1),
    }
    (outdir / "results.yaml").write_text(yaml.safe_dump(full, sort_keys=False), encoding="utf-8")
    (outdir / "stimuli.json").write_text(json.dumps(stim_record, indent=1), encoding="utf-8")
    print(f"results in {outdir}")
    if args.no_mlflow:
        return
    all_tags = {f"flyvis.{k}": str(v) for k, v in fe.provenance().items()}
    all_tags.update(card.tags())
    all_tags.update(
        {"git_commit": commit, "git_dirty": str(dirty), "config_sha256": full["config_sha256"], **tags}
    )
    client, run_id = mlflow_run(cfg.mlflow_experiment, run, all_tags)
    try:
        for k, v in {**params, "movies": len(movies)}.items():
            client.log_param(run_id, k, str(v))
        for k, v in metrics.items():
            if np.isfinite(v):
                client.log_metric(run_id, k, float(v))
        for pth in (outdir / "results.yaml", outdir / "stimuli.json", card_path):
            client.log_artifact(run_id, str(pth))
        for src in config_files:
            client.log_artifact(run_id, str(src), "config")
        vfig.log_figures(figures, run_id, client=client)
        for m in movies:
            client.log_artifact(run_id, str(m), "animations")
        client.set_terminated(run_id, status="FINISHED")
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    print(f"mlflow experiment {cfg.mlflow_experiment}, run {run_id}")


# -- the two modes ------------------------------------------------------------------------------------------


def main_lattice(args: argparse.Namespace) -> None:
    """Gates (a) to (d) on the lattice directly."""
    t_start = time.perf_counter()
    cfg = D1StimulusConfig.from_yaml(args.config)
    run = args.run or f"{cfg.run_id}-{dt.datetime.now():%Y%m%d-%H%M}"
    print(f"D1 stimuli run {run}; config {args.config}")
    stims = build_set(cfg)
    print(f"built {len(stims)} stimuli in {time.perf_counter() - t_start:.1f} s")
    ro = cfg.readouts
    keep = tuple(dict.fromkeys(ro.direction_selective + ro.lplc2_feed + ro.lc4_feed + ro.lc4_feed_candidates))
    fe = load_frontend(keep)
    timing: list[dict[str, float]] = []
    volts = run_frontend(fe, stims, keep, timing)
    qrtf = frontend_qrtf(timing)
    print(
        f"flyvis done at {time.perf_counter() - t_start:.1f} s; qRTF {qrtf['qrtf_batched']:.3f} per batch "
        f"call, {qrtf['qrtf_per_stimulus']:.4f} per stimulus (wall s per model s)"
    )

    res, arr = analyse(cfg, stims, volts, keep, fe.dt)
    hygiene = grating_control_hygiene(cfg, stims)
    res["control_hygiene"] = hygiene
    res["frontend_timing"] = qrtf
    for n, h in hygiene.items():
        print(f"  hygiene {n}: {h['summary']}")
    a = res["a"]
    print(
        f"(a) median speed-averaged DSI {a['median_speed_averaged_dsi']:.4f}, golden "
        f"{a['reference_median_speed_averaged_dsi']:.4f}: {a['status']}"
    )

    exp = cfg.experiment
    types, speeds, dirs = ro.direction_selective, cfg.gratings.speeds_deg_s, cfg.gratings.directions_deg

    def save(builder: Callable[..., Figure], *a_: Any, name: str) -> list[Path]:
        return vfig.save_themed(builder, *a_, experiment=exp, run=run, name=name)

    aa = arr["a"]
    curves = np.moveaxis(aa["peaks"] / np.maximum(aa["peaks"].max(axis=(1, 2), keepdims=True), 1e-9), 2, 0)
    figs = save(fig_dsi, aa, types, speeds, name="a_dsi_per_type")
    figs += save(
        fig_polar, curves, [f"{v:g} deg/s" for v in speeds], aa["dsi"], types, dirs,
        "D1 (a): peak rectified response per grating direction (lattice frame, deg), central column, "
        "normalised per type; DSI per speed in the titles", name="a_tuning_per_direction",
    )  # fmt: skip
    t_g = stims[grating_name(dirs[0], speeds[0])].time
    figs += save(
        fig_timecourses, aa, volts, cfg, keep, t_g, speeds[len(speeds) // 2], hygiene, name="a_timecourses"
    )
    figs += save(fig_panorama, arr["d"], types, cfg, hygiene, name="d_panorama_responses")
    for tag, series in arr["bc"].items():
        t_l = stims[f"bc_loom_{tag}"].time
        figs += save(fig_loom, series, t_l, tag, res["bc"][tag], name=f"bc_loom_timecourses_{tag}")
        figs += save(fig_hygiene, series, t_l, tag, name=f"bc_hygiene_{tag}")
    print(f"{len(figs)} figure files in {vfig.figure_dir(exp, run)}")

    movies: list[Path] = []
    names = movie_names(args, cfg.movies.stimuli, stims, "the set")
    if names:
        limits = movie_limits(stims, volts, keep, cfg)
        for i, n in enumerate(names):
            t0 = time.perf_counter()
            out = vanim.animation_path(exp, run, n)
            movies.append(make_movie(n, stims[n], volts[n], keep, cfg, limits[stims[n].params["gate"]], out))
            print(f"  movie {i + 1}/{len(names)} {out.name} in {time.perf_counter() - t0:.1f} s")

    stim_record = {
        n: {
            **stim_entry(s),
            **{
                k: v
                for k, v in s.params.items()
                if k not in ("luminance", "motion_energy", "size_deg", "path_deg")
            },
            **({"hygiene": hygiene[n]} if n in hygiene else {}),
        }
        for n, s in stims.items()
    }
    input_map = "none (lattice direct, no eye sampler)"
    publish(
        args, cfg, run, t_start, fe,
        task="D1 gate stimuli through the flyvis front end (lattice direct)",
        config=cfg.model_dump(mode="json"),
        head={"config": str(args.config)},
        record={"qrtf": qrtf, "input_map": input_map, "n_stimuli": len(stims), "results": res},
        stim_record=stim_record, figures=figs, movies=movies,
        params={"config": args.config, "n_stimuli": len(stims), "dt_s": fe.dt,
                "aperture_deg": cfg.aperture_deg},
        metrics=lattice_metrics(res), tags={"input_map": input_map}, config_files=[Path(args.config)],
    )  # fmt: skip
    print(f"done in {time.perf_counter() - t_start:.1f} s")


def main_through_sampler(args: argparse.Namespace) -> None:
    """Gate (a) on the lattice, through the sampler and at the column directions without it."""
    t_start = time.perf_counter()
    scfg = ThroughSamplerConfig.from_yaml(args.sampler_config)
    cfg_path = REPO_ROOT / scfg.stimuli_config
    cfg = D1StimulusConfig.from_yaml(cfg_path)
    run = args.run or f"{scfg.run_id}-{dt.datetime.now():%Y%m%d-%H%M}"
    print(f"D1 gate (a) through the eye sampler, run {run}; config {args.sampler_config}")
    lat = {n: s for n, s in build_set(cfg).items() if s.params["gate"] == "a"}
    orientations = sorted({orientation_of(s) for s in lat.values()})
    cams = base_cameras()
    paths: dict[str, EyePath] = {}
    for sampler, sets in ((True, scfg.directions), (False, scfg.direct)):
        for dset in sets:
            for eye in scfg.eyes:
                pth = make_path(dset, eye, scfg, cams, sampler)
                t0 = time.perf_counter()
                render_quadratures(pth, cfg, orientations)
                paths[pth.key] = pth
                print(f"  {pth.key}: {len(orientations)} orientations in {time.perf_counter() - t0:.1f} s; "
                      f"{int(pth.covered.sum())} columns reached")  # fmt: skip
    stim_by = {
        LATTICE_PATH: lat,
        **{k: {n: world_stimulus(s, p) for n, s in lat.items()} for k, p in paths.items()},
    }
    spaths = [p for p in paths.values() if p.sm is not None]

    # check: a few frames rendered and sampled one by one against the quadrature frames
    g = cfg.gratings
    chk_name = grating_name(g.directions_deg[1 % len(g.directions_deg)], g.speeds_deg_s[-1])
    chk, p0 = lat[chk_name], spaths[0]
    diffs = [
        float(
            np.abs(
                single_frame(chk, p0, cfg, chk.onset_frame + k)
                - stim_by[p0.key][chk_name].frames[chk.onset_frame + k]
            ).max()
        )
        for k in scfg.check_frames
    ]
    qcheck = {"stimulus": chk_name, "path": p0.key, "frames_after_onset": list(scfg.check_frames),
              "max_abs_difference": max(diffs)}  # fmt: skip
    print(f"  quadrature check on {chk_name}: max |difference| {max(diffs):.2e} (float32 frames)")

    keep = cfg.readouts.direction_selective
    fe = load_frontend(keep)
    timing: list[dict[str, float]] = []
    volts = {}
    for k, sd in stim_by.items():
        print(f"  flyvis on {k}")
        volts[k] = run_frontend(fe, sd, keep, timing)
    qrtf = frontend_qrtf(timing)
    print(f"flyvis done at {time.perf_counter() - t_start:.1f} s; qRTF {qrtf['qrtf_per_stimulus']:.4f}")

    region = LATTICE.radius <= scfg.centre_region_hex_radius
    tabs = {k: grating_dsi(cfg, stim_by[k], v, fe.dt) for k, v in volts.items()}
    summaries = {}
    for k in volts:
        cov = paths[k].covered if k in paths else np.ones(LATTICE.n_columns, dtype=bool)
        summaries[k] = {**path_summary(tabs[k], cfg, stim_by[k], volts[k], fe.dt),
                        "centre_region": centre_region(tabs[k], region & cov, keep)}  # fmt: skip
    verdict = gate_a_verdict(summaries, scfg.primary, cfg.dsi_threshold_fraction, keep)
    coverage = {p.key: path_coverage(p, cfg, region) for p in spaths}
    gold_diff = float(np.abs(tabs[LATTICE_PATH]["dsi"][:, :, LATTICE.central_index] - golden_dsi(cfg)).max())
    print(f"(a) {verdict['status']}")
    for k, pr in verdict["paths"].items():
        ad = pr.get("against_direct")
        extra = f", against {ad['reference']} {ad['ratio_of_medians']:.3f}" if ad else ""
        print(f"    {k}: ratio of medians against lattice direct {pr['ratio_of_medians']:.3f}{extra}")
    print(f"    lattice direct against the wrapper golden: max |dDSI| {gold_diff:.2e}")
    for k, cv in coverage.items():
        print(
            f"    {k}: centre az {cv['centre']['azimuth_deg']:.1f} el {cv['centre']['elevation_deg']:.1f}, "
            f"{cv['columns_in_aperture']} columns in the aperture ({cv['columns_in_aperture_covered']} "
            f"covered, {len(cv['columns_in_aperture_unreached'])} unreached), by camera "
            f"{cv['columns_in_aperture_by_camera']}, pixels used {cv['aperture_pixels_used_by_camera']}"
        )
    res: dict[str, Any] = {
        "gate_a": verdict,
        "paths": summaries,
        "coverage": coverage,
        "quadrature_check": qcheck,
        "lattice_golden": {
            "reference_golden": cfg.reference_golden,
            "max_abs_dsi_difference": gold_diff,
            "reproduced": bool(gold_diff <= GOLDEN_TOL),
        },
        "frontend_timing": qrtf,
        "interpretation": [
            "world gratings: the lattice-frame gratings of stimuli.yaml laid on the sphere around each eye's "
            "central column by the azimuthal equidistant map (x anterior, y dorsal), period, speed and the "
            "12-column aperture (69.6 deg) as angles; grey (0.5) outside; scene at infinity",
            "luminance stage of docs/05 2.4 not applied (the sampler takes linear luminance in [0, 1], "
            "the range flyvis was trained on)",
            "body masks are the all-visible placeholder (WP0 masks pending)",
            "DSI read at the central column as the wrapper golden; centre_region is a secondary readout "
            "(median over the covered columns within the configured hex radius)",
            "<directions>-direct paths: the same world gratings evaluated at the column directions, without "
            "render() and W (no kernel, no seams, every column with a direction reached); a sampler path's "
            "against_direct ratio is the sampler's effect alone, the direct path's ratio against the "
            "lattice the effect of the directions (spacing and rotation in column units)",
        ],
    }

    exp = cfg.experiment
    speeds, dirs = g.speeds_deg_s, g.directions_deg
    figs = vfig.save_themed(
        fig_sampler_dsi, summaries, verdict, keep, experiment=exp, run=run, name="a_sampler_dsi"
    )
    # the lattice and eye R paths (L mirrors R); analytic-direct equals the lattice path
    tkeys = [
        k
        for k in volts
        if (k == LATTICE_PATH or paths[k].eye == scfg.eyes[0]) and not k.startswith("analytic-direct")
    ]
    j = len(speeds) // 2
    c = LATTICE.central_index
    curves = np.stack(
        [
            tabs[k]["peaks"][:, :, j, c]
            / np.maximum(tabs[k]["peaks"][:, :, j, c].max(axis=1, keepdims=True), 1e-9)
            for k in tkeys
        ]
    )
    dsi_c = np.stack([tabs[k]["dsi"][:, j, c] for k in tkeys], axis=1)
    figs += vfig.save_themed(
        fig_polar, curves, [_path_label(k) for k in tkeys], dsi_c, keep, dirs,
        f"D1 (a): central-column peak response per grating direction at {speeds[j]:g} deg/s, normalised per "
        "path; lattice frame for the lattice path, eye frame (0 deg anterior, 90 deg dorsal) through the "
        "sampler; DSI in the order of the legend",
        experiment=exp, run=run, name="a_sampler_tuning",
    )  # fmt: skip
    fname = grating_name(dirs[0], speeds[len(speeds) // 2])
    kf = lat[fname].onset_frame + scfg.figure_frame
    for p in spaths:
        figs += vfig.save_themed(
            fig_sampler_stimulus, fname, kf, stim_by[p.key][fname], lat[fname], p, cfg, coverage[p.key],
            experiment=exp, run=run, name=f"a_sampler_stimulus_{p.key.replace('.', '_')}",
        )  # fmt: skip
    print(f"{len(figs)} figure files in {vfig.figure_dir(exp, run)}")

    movies: list[Path] = []
    names = movie_names(args, scfg.movies.stimuli, lat, "gate (a)")
    if names:
        p_mov = paths[f"{scfg.movies.directions}.{scfg.movies.eye}"]
        wk = stim_by[p_mov.key]
        lim = sampler_movie_limits(names, wk, volts[p_mov.key])
        for i, n in enumerate(names):
            t0 = time.perf_counter()
            out = vanim.animation_path(exp, run, f"sampler_{n}")
            v_lat = volts[LATTICE_PATH][n]
            movies.append(
                make_sampler_movie(n, lat[n], wk[n], volts[p_mov.key][n], v_lat, p_mov, cfg, scfg, lim, out)
            )
            print(f"  movie {i + 1}/{len(names)} {out.name} in {time.perf_counter() - t0:.1f} s")

    input_map = {
        k: {**{h: cv["sampler"][h] for h in ("w_sha256", "calibration_sha256", "directions_sha256")},
            "directions": cv["directions"]}
        for k, cv in coverage.items()
    }  # fmt: skip
    tags = {
        "mode": "through-sampler",
        "gate_a.primary": scfg.primary,
        "gate_a.reference": "undecided: lattice direct or the directions without the sampler",
    }
    for k, im in input_map.items():
        tags[f"input_map.{k}.w_sha256"] = im["w_sha256"]
        tags[f"input_map.{k}.directions"] = im["directions"]
    tags["input_map.calibration_sha256"] = next(iter(input_map.values()))["calibration_sha256"]
    publish(
        args, cfg, run, t_start, fe,
        task="D1 gate (a) through the eye sampler",
        config={"through_sampler": scfg.model_dump(mode="json"), "stimuli": cfg.model_dump(mode="json")},
        head={"config": str(args.sampler_config), "stimuli_config": scfg.stimuli_config},
        record={"qrtf": qrtf, "input_map": input_map, "n_stimuli": {"lattice": len(lat),
                "per_sampler_path": len(lat), "sampler_paths": list(paths)}, "results": res},
        stim_record={k: {n: stim_entry(s) for n, s in sd.items()} for k, sd in stim_by.items()},
        figures=figs, movies=movies,
        params={"config": args.sampler_config, "stimuli_config": scfg.stimuli_config,
                "paths": ",".join(paths), "fwhm_deg": scfg.fwhm_deg, "supersample": scfg.supersample,
                "aperture_deg": cfg.aperture_deg},
        metrics=sampler_metrics(res), tags=tags, config_files=[Path(args.sampler_config), cfg_path],
    )  # fmt: skip
    print(f"done in {time.perf_counter() - t_start:.1f} s")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(REPO_ROOT / "experiments/D1_gates/stimuli.yaml"))
    ap.add_argument("--run", default=None, help="run name (default: <run_id>-<timestamp>)")
    ap.add_argument("--movies", choices=("config", "all", "none"), default="config")
    ap.add_argument("--movie", action="append", default=[], help="render only these movies (repeatable)")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument(
        "--through-sampler",
        action="store_true",
        help="gate (a) only: gratings rendered through the fisheye model and sampled onto the lattice",
    )
    ap.add_argument("--sampler-config", default=str(SAMPLER_CONFIG), help="config of --through-sampler")
    args = ap.parse_args(argv)
    (main_through_sampler if args.through_sampler else main_lattice)(args)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
