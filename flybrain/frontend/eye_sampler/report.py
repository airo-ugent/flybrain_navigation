"""Eye-sampler measurements and figures (docs/05 2.3, 2.6; record docs/decisions/wp3-eye-sampler-notes.md).

Run through scripts/polite_run.sh as ``uv run --frozen python -m flybrain.frontend.eye_sampler.report``.
Prints the coverage measurements as JSON, writes figures (light and dark) to
data/figures/eye_sampler/<run>/, caches W under data/derived/eye_sampler/ and logs a run card, the
metrics and the figures to MLflow (experiment paperA-WP3-eye-sampler). Eye-map-derived output stays
under data/ (GPL-3.0, never committed).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.collections import RegularPolyCollection
from matplotlib.figure import Figure

from flybrain.frontend.flyvis_wrapper.lattice import LATTICE
from flybrain.viz.figures import log_figures, new_figure, save_themed
from flybrain.viz.style import theme_context

from .camera import CAMERA_IDS, CAMERA_NAMES, base_cameras
from .directions import EyeDirections, analytic_directions, eyemap_available, eyemap_directions, sph
from .render import render, smooth_random_scene
from .sampler import SamplerMatrix, SamplerParams, cached_sampler, coverage_at

EXPERIMENT = "eye_sampler"


def elevation_limits(az_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Upper and lower elevation (deg) where a column's coverage drops below one half, per azimuth."""
    els = np.arange(50.0, 80.0, 0.1)
    up, lo = [], []
    for az in az_deg:
        for sign, out in ((1, up), (-1, lo)):
            f = coverage_at(sph(np.full(els.shape, float(az)), sign * els))
            out.append(sign * float(els[np.argmax(f < 0.5)]) if (f < 0.5).any() else np.nan)
    return np.asarray(up), np.asarray(lo)


def measure(d: EyeDirections, sm: SamplerMatrix) -> dict[str, object]:
    cams = base_cameras()
    a = sm.assignment
    dom = a.argmax(-1)
    feathered = d.valid & (a.max(-1) < 1.0)
    rows = sum(sm.W.values())
    npix = np.diff(rows.tocsr().indptr).reshape(sm.covered.shape)
    bores = np.stack([c.boresight for c in cams])
    off = np.degrees(np.arccos(np.clip(np.einsum("eci,eci->ec", d.dirs, bores[dom]), -1, 1)))
    centre = sm.covered & (off < 15) & ~feathered
    max_off = 0.0
    for cam in cams:
        w = sm.W[cam.cam_id].tocoo()
        if w.nnz:
            z = cam.model.pixel_rays().reshape(-1, 3)[np.unique(w.col), 2]
            max_off = max(max_off, float(np.degrees(np.arccos(np.clip(z, -1, 1))).max()))
    _, el = d.azimuth_elevation_deg()
    return {
        "directions": d.source,
        "w_sha256": sm.sha256(),
        "valid_per_eye": d.valid.sum(1).tolist(),
        "covered_per_eye": sm.covered.sum(1).tolist(),
        "uncovered_valid_per_eye": (d.valid & ~sm.covered).sum(1).tolist(),
        "covered_by_camera_eye_R": {
            k: int((sm.covered[0] & (dom[0] == j)).sum()) for j, k in enumerate(CAMERA_IDS)
        },
        "feathered_per_eye": feathered.sum(1).tolist(),
        "pixels_per_column_median_within_15deg_of_boresight": float(np.median(npix[centre])),
        "pixels_per_column_median_feathered": float(np.median(npix[feathered & sm.covered])),
        "pixels_per_column_max": int(npix.max()),
        "max_pixel_angle_off_boresight_deg": max_off,
        "covered_elevation_range_deg": [float(el[sm.covered].min()), float(el[sm.covered].max())],
        "valid_elevation_range_deg": [float(el[d.valid].min()), float(el[d.valid].max())],
        "nnz": {k: int(w.nnz) for k, w in sm.W.items()},
    }


def coverage_figure(d: EyeDirections, sm: SamplerMatrix, limits: dict, *, theme: str = "light") -> Figure:
    with theme_context(theme) as p:
        fig = new_figure(theme, 11.0, 4.6)
        ax = fig.add_subplot(1, 1, 1)
        az, el = d.azimuth_elevation_deg()
        dom = sm.assignment.argmax(-1)
        feathered = d.valid & (sm.assignment.max(-1) < 1.0)
        for j, (cid, name) in enumerate(zip(CAMERA_IDS, CAMERA_NAMES, strict=True)):
            m = sm.covered & (dom == j) & ~feathered
            ax.scatter(az[m], el[m], s=9, color=p.series[j], label=f"{cid} {name} ({int(m.sum())})", lw=0)
        m = sm.covered & feathered
        ax.scatter(
            az[m], el[m], s=9, color=p.ink_secondary, marker="D", lw=0, label=f"feathered ({int(m.sum())})"
        )
        m = d.valid & ~sm.covered
        ax.scatter(
            az[m],
            el[m],
            s=16,
            facecolors="none",
            edgecolors=p.critical,
            lw=0.8,
            label=f"uncovered, grey ({int(m.sum())})",
        )
        ax.plot(limits["az"], limits["up"], color=p.ink, lw=1.0, label="half-coverage limit, no body mask")
        ax.plot(limits["az"], limits["lo"], color=p.ink, lw=1.0)
        for s in (-135, -45, 45, 135):
            ax.axvline(s, color=p.baseline, lw=0.8, ls="--")
        ax.set_xlim(185, -185)
        ax.set_ylim(-92, 92)
        ax.set_xlabel("azimuth (deg, + left, REP 103)")
        ax.set_ylabel("elevation (deg)")
        n = sm.covered.sum(1)
        ax.set_title(
            f"Column directions ({d.source}), both eyes: covered R {n[0]}, L {n[1]} of 721; "
            f"dashed: seams at 45 deg from adjacent boresights",
            fontsize=9,
        )
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
        ax.grid(color=p.grid, lw=0.6)
    return fig


def sample_figure(sm: SamplerMatrix, frames: np.ndarray, *, theme: str = "light") -> Figure:
    with theme_context(theme) as p:
        fig = new_figure(theme, 11.0, 6.2)
        gs = fig.add_gridspec(2, 4)
        for j, (cid, name) in enumerate(zip(CAMERA_IDS, CAMERA_NAMES, strict=True)):
            ax = fig.add_subplot(gs[0, j])
            ax.imshow(frames[j], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"{cid} {name}, 240 x 150", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        vals = sm.sample(frames)
        xy = LATTICE.xy_deg
        for e, (name, slot) in enumerate((("eye R", gs[1, 0:2]), ("eye L", gs[1, 2:4]))):
            ax = fig.add_subplot(slot)
            # draw each eye as seen from outside it: anterior to the right for R, to the left for L
            off = xy * (1 if e == 0 else np.array([-1, 1]))
            coll = RegularPolyCollection(
                6,
                sizes=(30,),
                offsets=off,
                offset_transform=ax.transData,
                array=vals[e],
                cmap="gray",
                edgecolors="none",
            )
            coll.set_clim(0, 1)
            ax.add_collection(coll)
            ax.set_xlim(off[:, 0].min() - 6, off[:, 0].max() + 6)
            ax.set_ylim(off[:, 1].min() - 6, off[:, 1].max() + 6)
            ax.set_aspect("equal")
            ax.set_title(f"{name}: 721 columns (grey = uncovered, {int((~sm.covered[e]).sum())})", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        fig.suptitle(
            "Synthetic scene through the fisheye model and the sampler (smooth random texture, "
            "25 deg wavelength)",
            fontsize=9,
            color=p.ink,
        )
    return fig


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=dt.datetime.now().strftime("eye-sampler-%Y%m%dT%H%M%S"))
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)

    sources = [analytic_directions()] + ([eyemap_directions()] if eyemap_available() else [])
    azg = np.arange(-180.0, 180.1, 2.5)
    up, lo = elevation_limits(azg)
    limits = {"az": azg, "up": up, "lo": lo}
    bore, seam = np.isin(azg, [-180, -90, 0, 90, 180]), np.isin(azg, [-135, -45, 45, 135])
    cam_limits = {
        "boresight_elevation_limit_deg": [float(np.nanmin(up[bore])), float(np.nanmax(lo[bore]))],
        "seam_elevation_limit_deg": [float(np.nanmin(up[seam])), float(np.nanmax(lo[seam]))],
    }
    az0 = np.arange(-10.0, 10.01, 0.05)
    f = coverage_at(sph(az0, np.zeros_like(az0)), params=SamplerParams(dropped=("C01",)))
    cam_limits["dropped_C01_blind_wedge_deg"] = [float(az0[f < 0.5].min()), float(az0[f < 0.5].max())]

    report: dict[str, object] = {
        "run": args.run,
        "camera_limits": cam_limits,
        "params": SamplerParams().as_dict(),
    }
    paths = []
    scene_frames = render(smooth_random_scene(7, contrast=0.25), supersample=3)
    for d in sources:
        sm = cached_sampler(directions=d)
        tag = "analytic" if d.source.startswith("analytic") else "eyemap"
        report[tag] = measure(d, sm)
        out = {"experiment": EXPERIMENT, "run": args.run, "formats": ("png",)}
        paths += save_themed(coverage_figure, d, sm, limits, name=f"coverage_{tag}", **out)
        paths += save_themed(sample_figure, sm, scene_frames, name=f"sample_{tag}", **out)
    print(json.dumps(report, indent=1))
    print("\n".join(str(p) for p in paths))
    if args.no_mlflow:
        return

    import mlflow

    from flybrain.config import RunConfig
    from flybrain.provenance.run_card import build_run_card, default_tracking_uri, log_run_card

    card = build_run_card(
        RunConfig(
            run_id=args.run, paper="A", experiment="WP3-eye-sampler", seed=7, engine="torch_csr", dt=1.0
        ),
        task="eye sampler coverage",
    )
    run_id = log_run_card(card)
    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    for tag in ("analytic", "eyemap"):
        if tag in report:
            m = report[tag]
            client.log_metric(run_id, f"{tag}_covered_R", m["covered_per_eye"][0])
            client.log_metric(run_id, f"{tag}_covered_L", m["covered_per_eye"][1])
            client.set_tag(run_id, f"{tag}.directions", m["directions"])
            if tag == "analytic":
                client.set_tag(run_id, "analytic.w_sha256", m["w_sha256"])
    client.log_dict(run_id, report, "eye_sampler_report.json")
    log_figures(paths, run_id, client=client)
    print("mlflow run", run_id)


if __name__ == "__main__":
    main()
