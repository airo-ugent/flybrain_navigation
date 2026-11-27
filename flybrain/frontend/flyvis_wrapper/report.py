"""Figures of the flyvis grating reference: T4/T5 polar tuning and stimulus frames on the lattice.

Run through scripts/polite_run.sh (-c 8 -m 16G) as
``uv run --frozen python -m flybrain.frontend.flyvis_wrapper.report``.
Writes PNGs to data/figures/E1_D1/<run>/ and logs them to MLflow (experiment paperA-E1-D1).
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import RegularPolyCollection

from .lattice import LATTICE
from .pin import DATA_ROOT, INTER_COLUMN_DEG
from .selectivity import T4_T5, dsi, peak_responses
from .stimuli import grating_set, looming_disc, sine_grating

DIRECTIONS = tuple(range(0, 360, 45))
SPEEDS = (15.0, 30.0, 60.0)
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")  # categorical slots 1 to 3 (validated all-pairs)
INK, MUTED = "#0b0b0b", "#52514e"


def _hexplot(ax: plt.Axes, values: np.ndarray, title: str) -> None:
    xy = LATTICE.xy * INTER_COLUMN_DEG
    coll = RegularPolyCollection(
        6, sizes=(22,), offsets=xy, offset_transform=ax.transData, array=values, cmap="gray"
    )
    coll.set_clim(0, 1)
    ax.add_collection(coll)
    ax.set_xlim(xy[:, 0].min() - 6, xy[:, 0].max() + 6)
    ax.set_ylim(xy[:, 1].min() - 6, xy[:, 1].max() + 6)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=8, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def tuning_figure(peaks: np.ndarray, out: Path) -> Path:
    """peaks: (type, direction, speed) peak rectified responses."""
    fig, axes = plt.subplots(2, 4, figsize=(11, 6), subplot_kw={"projection": "polar"})
    th = np.radians(np.r_[DIRECTIONS, DIRECTIONS[0]])
    for i, (ax, ct) in enumerate(zip(axes.flat, T4_T5, strict=True)):
        d, _ = dsi(np.moveaxis(peaks[i], 0, -1), DIRECTIONS)
        top = max(peaks[i].max(), 1e-6)
        for j, sp in enumerate(SPEEDS):
            r = np.r_[peaks[i, :, j], peaks[i, 0, j]] / top
            ax.plot(th, r, color=SERIES[j], lw=2, label=f"{sp:g} deg/s")
        ax.set_title(f"{ct}   DSI {' / '.join(f'{x:.2f}' for x in d)}", fontsize=9, color=INK, pad=10)
        ax.set_rticks([])
        ax.set_thetagrids(DIRECTIONS, fontsize=7, color=MUTED)
        ax.grid(color="#d9d8d4", lw=0.6)
        ax.spines["polar"].set_color("#d9d8d4")
    axes.flat[0].legend(loc="upper left", bbox_to_anchor=(-0.45, 1.25), fontsize=8, frameon=False)
    fig.suptitle(
        "flyvis flow/0000/000, central column: peak rectified response vs grating direction "
        "(30 deg period, contrast 1, normalised per type); DSI per speed",
        fontsize=10,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def frames_figure(out: Path) -> Path:
    g = sine_grating(45.0, 30.0)
    loom, rec, dim = (looming_disc(k) for k in ("loom", "recede", "dim"))
    n = loom.params["n_expand_frames"]
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.5))
    on = g.onset_frame
    for ax, k in zip(axes[0], (on - 1, on, on + 5, on + 10), strict=True):
        _hexplot(ax, g.frames[k], f"grating 45 deg, 30 deg/s, t = {g.time[k]:+.2f} s")
    on = loom.onset_frame
    picks = (on, on + n // 2, on + n - 1, on + n + 2)
    for ax, k in zip(axes[1], picks, strict=True):
        _hexplot(ax, loom.frames[k], f"loom l/v 40 ms, t = {loom.time[k]:+.2f} s")
    for ax, (name, s, k) in zip(
        axes[2],
        (
            ("recede", rec, on + 2),
            ("recede", rec, on + n),
            ("dimming", dim, on + n // 2),
            ("dimming", dim, on + n + 2),
        ),
        strict=True,
    ):
        _hexplot(ax, s.frames[k], f"{name} control, t = {s.time[k]:+.2f} s")
    fig.suptitle(
        "Lattice stimuli at the native step (20 ms), 721 columns, grey surround", fontsize=10, color=INK
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=dt.datetime.now().strftime("flyvis-grating-%Y%m%d-%H%M"))
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)

    from .model import FlyvisFrontEnd

    fe = FlyvisFrontEnd.load()
    batch, _, s0 = grating_set(DIRECTIONS, SPEEDS)
    resp = fe.run(batch)
    traces = np.stack([resp.central(ct) for ct in T4_T5]).reshape(
        len(T4_T5), len(DIRECTIONS), len(SPEEDS), -1
    )
    peaks = peak_responses(traces, s0.onset_frame, s0.params["n_stim_frames"], fe.dt)
    outdir = DATA_ROOT / "figures" / "E1_D1" / args.run
    outdir.mkdir(parents=True, exist_ok=True)
    paths = [
        tuning_figure(peaks, outdir / "t4t5_grating_tuning.png"),
        frames_figure(outdir / "lattice_stimuli.png"),
    ]
    print("\n".join(str(p) for p in paths))
    if args.no_mlflow:
        return
    from flybrain.provenance.run_card import mlflow_run

    tags = {f"flyvis.{k}": str(v) for k, v in fe.provenance().items()}
    client, run_id = mlflow_run("paperA-E1-D1", args.run, tags)
    d, _ = dsi(np.moveaxis(peaks, 1, -1), DIRECTIONS)
    for i, ct in enumerate(T4_T5):
        for j, sp in enumerate(SPEEDS):
            client.log_metric(run_id, f"dsi_{ct}_{sp:g}", float(d[i, j]))
    for p in paths:
        client.log_artifact(run_id, str(p))
    client.set_terminated(run_id, status="FINISHED")
    print("mlflow run", run_id)


if __name__ == "__main__":
    main()
