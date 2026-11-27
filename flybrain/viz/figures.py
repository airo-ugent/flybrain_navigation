"""Figure functions for E1 and the D1 gate (docs/04 E1), one visual system (flybrain.viz.style).

Each builder takes plain numpy or pandas inputs and returns a matplotlib Figure (Agg canvas, no pyplot,
no global state). Pass thresholds from the docs/04 E1 table are drawn as reference lines where they apply
and the measured value against its criterion is written in the title, so a figure never needs its
caption to say whether the gate passed. ``save_themed`` builds a figure in the light and the dark theme
and writes PNG (dpi 150) and SVG into data/figures/<experiment>/<run>/; ``log_figures`` puts files on an
MLflow run as artifacts.

Thresholds (docs/04 E1, design values): dt parity r >= 0.95 and >= 90% of active neurons within
max(2 Hz, 0.2 x reference rate) (flybrain.core.parity); workstation qRTF <= 0.1; regime check under 2% of
neurons above 100 Hz (``REGIME_MAX_FRAC_ABOVE``, PI decision 20; the docs/04 design value was 1%) with at
least 80% of superclasses in band. The regime check applies to the D1 gain-drive
grid at the matched operating point (docs/04 E1 item 4); ``rate_histogram`` and ``rates_by_group`` take
``criterion=False`` to draw the same lines as reference only, with no verdict, for any other drive.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

from flybrain.core import parity
from flybrain.core.criteria import QRTF_MAX, REGIME_MAX_FRAC_ABOVE, REGIME_MIN_FRAC_IN_BAND, REGIME_RATE_HZ
from flybrain.viz.style import (
    HAIR_W,
    LINE_W,
    MARKER_SIZE,
    MARKERS,
    THEMES,
    Palette,
    Theme,
    series_color,
    theme_context,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIGURE_ROOT = REPO_ROOT / "data" / "figures"


REGIME_REFERENCE_NOTE = (
    "reference only: the regime check runs under the D1 gain-drive grid\n(docs/04 E1 item 4)"
)

_THEME_ATTR = "_flybrain_theme"
_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._=+-]*$")


# helpers ----------------------------------------------------------------------------------------------
def new_figure(theme: Theme, width: float, height: float) -> Figure:
    """An Agg figure tagged with ``theme``, which save_figure re-enters when writing it."""
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    setattr(fig, _THEME_ATTR, theme)
    return fig


def draw_room(ax: Axes, z: Mapping, p: Palette) -> None:
    """A twin room top-down: floor rectangles and clutter (boxes and cylinders) of an episode's streams."""
    from matplotlib.patches import Circle, Rectangle

    for cx, cy, sx, sy in z["floor_rects"]:
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color=p.ink_secondary))
    for x, y, a, b, box in z["clutter"]:
        patch = Rectangle((x - a / 2, y - b / 2), a, b) if box else Circle((x, y), a)
        patch.set(color=p.muted, alpha=0.6)
        ax.add_patch(patch)


def _verdict(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def ref_line(ax: Axes, value: float, p: Palette, label: str, axis: str) -> None:
    """A pass threshold: dashed, in primary ink, so it never reads as a gridline or as data.

    The label sits on a surface-coloured plate so marks behind it cannot make it illegible.
    """
    kw = dict(color=p.ink, lw=HAIR_W * 1.4, ls=(0, (5, 3)), zorder=4)
    if axis == "y":
        ax.axhline(value, **kw)
        xy, coords, offset, ha, va = (0.99, value), ("axes fraction", "data"), (0, 4), "right", "bottom"
    else:
        ax.axvline(value, **kw)
        xy, coords, offset, ha, va = (value, 0.98), ("data", "axes fraction"), (5, 0), "left", "top"
    plate = dict(boxstyle="square,pad=0.15", fc=p.surface, ec="none", alpha=0.9)
    ax.annotate(
        label, xy=xy, xycoords=coords, xytext=offset, textcoords="offset points", ha=ha, va=va,
        fontsize=8, color=p.ink, bbox=plate, zorder=5,
    )  # fmt: skip


def wrap_label(name: str, width: int = 12) -> str:
    """Break a long identifier into lines of about ``width`` characters at '_' or ' ' (kept at line ends)."""
    tokens = re.findall(r"[^_ ]+[_ ]?", name) or [name]
    lines, cur = [], ""
    for tok in tokens:
        if cur and len(cur) + len(tok.rstrip("_ ")) > width:
            lines.append(cur.rstrip())
            cur = ""
        cur += tok
    if cur:
        lines.append(cur.rstrip())
    return "\n".join(lines)


def _plain_ticks(*axes: Any) -> None:
    """Log-axis tick labels as plain numbers (0.01, 1, 100, 10,000), not powers of ten."""

    def fmt(v: float, _pos: int) -> str:
        if v == 0:
            return "0"
        if abs(v) >= 1e4:
            return f"{v:,.0f}"
        return f"{v:g}"

    for axis in axes:
        axis.set_major_formatter(FuncFormatter(fmt))


def _mean_rates(x: Any) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 2:
        a = a.mean(axis=0)
    if a.ndim != 1:
        raise ValueError("rates must be (n,) or (trials, n)")
    return a


# raster -----------------------------------------------------------------------------------------------
def raster(
    events: Any,
    neuron_order: Sequence[Any] | np.ndarray,
    *,
    theme: Theme = "light",
) -> Figure:
    """Spike raster (rows in ``neuron_order``, top to bottom) with the mean rate per shown neuron beneath.

    ``events`` is (times_ms, neuron_ids) or a DataFrame with a time column in ms (t_ms or t) and a neuron
    column (neuron, flywire_id, id or i). Spikes of neurons not in ``neuron_order`` are dropped.
    """
    if isinstance(events, pd.DataFrame):
        tc = next((c for c in ("t_ms", "t", "time_ms") if c in events.columns), None)
        nc = next((c for c in ("neuron", "flywire_id", "id", "i") if c in events.columns), None)
        if tc is None or nc is None:
            raise ValueError("events DataFrame needs a time column (t_ms or t) and a neuron column")
        t, nid = events[tc].to_numpy(np.float64), events[nc].to_numpy()
    else:
        t, nid = np.asarray(events[0], dtype=np.float64), np.asarray(events[1])
    order = pd.Index(np.asarray(neuron_order))
    if not order.is_unique:
        raise ValueError("neuron_order has duplicates")
    n_rows = len(order)
    row = order.get_indexer(nid)
    keep = row >= 0
    t, row = t[keep], row[keep]
    t0, t1 = 0.0, float(t.max()) if t.size else 1.0
    win = (t >= t0) & (t <= t1)
    t, row = t[win], row[win]
    bin_ms = 10.0

    with theme_context(theme) as p:
        fig = new_figure(theme, 8.0, 5.2)
        ax, axr = fig.subplots(2, 1, sharex=True, height_ratios=(3.2, 1.0))
        ax.set_ylabel("neuron (row in given order)")
        dense = n_rows > 300
        ax.plot(
            t,
            row,
            ls="none",
            marker="." if dense else "|",
            ms=1.2 if dense else max(2.0, min(8.0, 300.0 / max(n_rows, 1))),
            mew=0 if dense else 1.0,
            color=p.series[0],
            rasterized=True,
        )
        ax.set_ylim(n_rows - 0.5, -0.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(t0, t1)

        edges = np.arange(t0, t1 + bin_ms, bin_ms)
        counts, _ = np.histogram(t, bins=edges)
        rate = counts / (max(n_rows, 1) * bin_ms / 1000.0)
        axr.plot(edges[:-1] + bin_ms / 2, rate, color=p.series[0], lw=LINE_W)
        axr.fill_between(edges[:-1] + bin_ms / 2, 0, rate, color=p.series[0], alpha=0.10, lw=0)
        axr.set_ylim(bottom=0)
        axr.set_ylabel(f"rate (Hz)\n{bin_ms:g} ms bins")
        axr.set_xlabel("time (ms, model time)")
        ax.set_title(f"Spike raster: {n_rows:,} neurons, {t.size:,} spikes; mean rate per shown neuron below")
    return fig


# rates by group ---------------------------------------------------------------------------------------
def rates_by_group(
    rates: Mapping[str, float] | pd.Series | pd.DataFrame,
    *,
    band: tuple[float, float] | None = None,
    criterion: bool = True,
    band_exclude: Iterable[str] = ("unknown",),
    title: str | None = None,
    theme: Theme = "light",
) -> Figure:
    """Mean rate per superclass (or any group) as horizontal bars with intervals, highest first.

    ``rates`` is a Series or mapping group -> mean Hz, or a DataFrame with columns mean (and optionally
    lo, hi, n). ``band`` is the operating band (low, high) in Hz; when given, the share of groups whose
    mean lies in band is counted over the groups not in ``band_exclude`` (default: "unknown", which is no
    superclass) and, with ``criterion=True``, set against the docs/04 E1 regime-check criterion of at
    least 80%. ``criterion=False`` keeps the band and the count but writes "reference only" instead of a
    verdict (the regime check runs under the D1 gain-drive grid).
    """
    if isinstance(rates, pd.DataFrame):
        df = rates.copy()
        if "mean" not in df.columns:
            raise ValueError("DataFrame input needs a 'mean' column")
    else:
        df = pd.DataFrame({"mean": pd.Series(rates, dtype=np.float64)})
    df = df.sort_values("mean", ascending=False)
    groups = [str(g) for g in df.index]
    y = np.arange(len(df))
    m = df["mean"].to_numpy(np.float64)
    has_int = "lo" in df.columns and "hi" in df.columns
    top = np.nanmax(df["hi"].to_numpy(np.float64)) if has_int else np.nanmax(m)

    with theme_context(theme) as p:
        fig = new_figure(theme, 7.0, 1.4 + 0.3 * len(df))
        ax = fig.subplots()
        band_note = ""
        if band is not None:
            bl, bh = band
            for yi in y:
                ax.fill_betweenx([yi - 0.45, yi + 0.45], bl, bh, color=p.ink, alpha=0.07, lw=0, zorder=0)
            in_band = (m >= bl) & (m <= bh)
            excluded = set(map(str, band_exclude))
            counted = np.array([g not in excluded for g in groups], dtype=bool)
            n_counted = int(counted.sum())
            n_in = int((in_band & counted).sum())
            frac = n_in / n_counted if n_counted else float("nan")
            skipped = sorted(excluded & set(groups))
            skip_txt = f", {', '.join(skipped)} not counted" if skipped else ""
            if criterion:
                band_note = (
                    f"\n{n_in}/{n_counted} in band ({100 * frac:.0f}%, pass ≥ "
                    f"{100 * REGIME_MIN_FRAC_IN_BAND:.0f}%{skip_txt}): "
                    f"{_verdict(frac >= REGIME_MIN_FRAC_IN_BAND)}"
                )
            else:
                band_note = f"; {n_in}/{n_counted} in band{skip_txt}\n{REGIME_REFERENCE_NOTE}"
            top = max(top, float(bh))
        ax.barh(y, m, height=0.6, color=p.series[0], lw=0, zorder=2)
        if has_int:
            ax.hlines(y, df["lo"], df["hi"], color=p.ink_secondary, lw=1.4, zorder=3)
        for yi, v, end in zip(y, m, df["hi"] if has_int else m, strict=True):
            ax.annotate(
                f"{v:.3g}",
                xy=(end if np.isfinite(end) else v, yi),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=p.ink_secondary,
            )
        labels = (
            [f"{g}  (n={int(n):,})" for g, n in zip(groups, df["n"], strict=True)] if "n" in df else groups
        )
        ax.set_yticks(y, labels)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(df) - 0.5, -0.6)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, top * 1.15 if np.isfinite(top) and top > 0 else 1)
        ax.set_xlabel("mean rate (Hz)")
        legend = []
        if has_int:
            legend.append(Line2D([], [], color=p.ink_secondary, lw=1.4, label="95% interval"))
        if band is not None:
            label = "operating band" + ("" if criterion else " (reference only)")
            legend.append(Patch(color=p.ink, alpha=0.12, label=label, linewidth=0))
        if legend:
            ax.legend(handles=legend, loc="lower right")
        ax.set_title(f"{title or 'Mean rate by group'}{band_note}")
    return fig


# parity scatter ---------------------------------------------------------------------------------------
def parity_scatter(ref_hz: Any, test_hz: Any, *, theme: Theme = "light") -> Figure:
    """Per-neuron rates, test against reference, with the docs/04 E1 tolerance band.

    The band is max(2 Hz, 0.2 x reference) around the identity line (flybrain.core.parity); r over active
    neurons and the share within tolerance stand in the title against its criteria. The axes are
    symmetric-log, linear below the active threshold (1 Hz), so silent neurons stay on the plot.
    """
    ref = _mean_rates(ref_hz)
    test = _mean_rates(test_hz)
    active_hz, abs_tol_hz, rel_tol = parity.ACTIVE_HZ, parity.ABS_TOL_HZ, parity.REL_TOL
    rp = parity.rate_parity(ref, test)
    active = (ref >= active_hz) | (test >= active_hz)
    within = np.abs(test - ref) <= np.maximum(abs_tol_hz, rel_tol * ref)
    vmax = float(max(np.nanmax(ref, initial=0.0), np.nanmax(test, initial=0.0), active_hz * 10)) * 1.25

    with theme_context(theme) as p:
        fig = new_figure(theme, 6.0, 6.0)
        ax = fig.subplots()
        ax.set_xscale("symlog", linthresh=active_hz, linscale=0.4)
        ax.set_yscale("symlog", linthresh=active_hz, linscale=0.4)
        xs = np.concatenate([np.linspace(0, active_hz, 50), np.geomspace(active_hz, vmax, 200)])
        tol = np.maximum(abs_tol_hz, rel_tol * xs)
        ax.fill_between(xs, np.maximum(xs - tol, 0), xs + tol, color=p.ink, alpha=0.08, lw=0, zorder=0)
        ax.plot(xs, xs, color=p.ink_secondary, lw=HAIR_W, zorder=1)
        ring = dict(edgecolors=p.surface, linewidths=0.5, rasterized=True)
        size = 22 if ref.size < 2000 else 8
        sets = [
            (~active, p.muted, "o", f"inactive (< {active_hz:g} Hz in both)", 0.45, size * 0.6),
            (active & within, p.series[0], "o", "active, within tolerance", 0.85, size),
            (active & ~within, p.series[1], "s", "active, outside tolerance", 0.9, size),
        ]
        for mask, color, marker, label, alpha, sz in sets:
            ax.scatter(ref[mask], test[mask], s=sz, c=color, marker=marker, alpha=alpha, label=label, **ring)
        band_handle = Patch(
            color=p.ink, alpha=0.15, lw=0, label=f"tolerance max({abs_tol_hz:g} Hz, {rel_tol:g} x reference)"
        )
        handles, _ = ax.get_legend_handles_labels()
        ax.legend(handles=[band_handle, *handles], loc="upper left", markerscale=1.4)
        ax.set_xlim(0, vmax)
        ax.set_ylim(0, vmax)
        decades = [m * 10.0**e for e in range(-1, 6) for m in (1, 2, 5)]
        ticks = [0.0] + [v for v in decades if active_hz <= v <= vmax]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        _plain_ticks(ax.xaxis, ax.yaxis)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("reference rate (Hz)")
        ax.set_ylabel("test rate (Hz)")
        ax.set_title(
            f"test against reference: {_verdict(rp.passed)}\n"
            f"r = {rp.r_active:.3f} over {rp.n_active:,} active neurons (pass ≥ {parity.R_MIN:g})\n"
            f"{100 * rp.frac_within:.1f}% of active neurons within tolerance "
            f"(pass ≥ {100 * parity.FRAC_MIN:.0f}%)"
        )
    return fig


# qRTF versus size -------------------------------------------------------------------------------------
def qrtf_vs_size(
    sizes: Sequence[float] | np.ndarray, qrtf: Mapping[str, Any], *, theme: Theme = "light"
) -> Figure:
    """qRTF (wall-clock seconds per robot second; lower is faster) against network size, one line per engine.

    ``qrtf`` maps engine -> values aligned with ``sizes`` (NaN for a size not run). The docs/04 E1 pass
    line (qRTF <= 0.1, full core with front end and I/O) is drawn. At most eight engines (fixed palette
    slots, each with its own marker shape).
    """
    x_all = np.asarray(sizes, dtype=np.float64)
    series = {str(k): np.asarray(v, dtype=np.float64) for k, v in qrtf.items()}
    for k, v in series.items():
        if v.shape != x_all.shape:
            raise ValueError(f"qrtf[{k!r}] does not align with sizes")

    with theme_context(theme) as p:
        fig = new_figure(theme, 7.0, 4.6)
        ax = fig.subplots()
        ax.set_xscale("log")
        ax.set_yscale("log")
        for i, (name, v) in enumerate(series.items()):
            ok = np.isfinite(v) & (v > 0)
            order = np.argsort(x_all[ok])
            xs, ys = x_all[ok][order], v[ok][order]
            ax.plot(
                xs,
                ys,
                color=series_color(i, theme),
                marker=MARKERS[i],
                ms=MARKER_SIZE,
                mec=p.surface,
                mew=1.2,
                lw=LINE_W,
                label=name,
            )
            if len(series) <= 4 and xs.size:
                ax.annotate(
                    name,
                    xy=(xs[-1], ys[-1]),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    color=p.ink_secondary,
                )
        ref_line(ax, QRTF_MAX, p, f"qRTF {QRTF_MAX:g}: pass at or below (docs/04 E1)", "y")
        _plain_ticks(ax.xaxis, ax.yaxis)
        ax.margins(x=0.12)
        ax.grid(which="minor", visible=False)
        ax.set_xlabel("network size (neurons)")
        ax.set_ylabel("qRTF (wall-clock s per robot s)")
        ax.legend(loc="upper left")
        ax.set_title("Speed against network size, per engine")
    return fig


# per-condition outcome (E1 Shiu) ----------------------------------------------------------------------
def condition_outcome(
    trials: Mapping[str, Any],
    reference: Mapping[str, float] | None = None,
    *,
    readout: str = "readout neuron",
    reference_label: str = "reference",
    reference_trials: Mapping[str, Any] | None = None,
    title: str | None = None,
    theme: Theme = "light",
) -> Figure:
    """Readout rate per condition: every trial as a point, the mean with a 95% interval, the reference.

    ``trials`` maps condition -> per-trial rates in Hz. ``reference`` maps condition -> reference rate
    (Hz); conditions without one get no marker. ``reference_trials`` maps condition -> the reference's own
    per-trial rates; where given, the reference is drawn as its mean with a 95% interval beside the
    condition's trials (and ``reference`` may be omitted for that condition). The interval is mean +/-
    1.96 standard errors over trials. Long condition names are broken at '_' and the figure widens.
    """
    data = {str(k): np.asarray(v, dtype=np.float64).ravel() for k, v in trials.items()}
    ref = {str(k): float(v) for k, v in (reference or {}).items()}
    ref_tr = {}
    for k, v in (reference_trials or {}).items():
        a = np.asarray(v, dtype=np.float64).ravel()
        ref_tr[str(k)] = a[np.isfinite(a)]
    for k, v in ref_tr.items():
        if k not in ref and v.size:
            ref[k] = float(v.mean())
    names = list(data)
    tick_labels = [wrap_label(n) for n in names]
    longest = max((len(line) for lab in tick_labels for line in lab.split("\n")), default=0)
    slot_w = max(1.3, 0.085 * longest + 0.3)

    with theme_context(theme) as p:
        legend_w = 2.9  # the legend sits outside the axes, on the right
        fig = new_figure(theme, max(4.5, 1.2 + legend_w + slot_w * len(names)), 4.6)
        ax = fig.subplots()
        for i, name in enumerate(names):
            v = data[name]
            v = v[np.isfinite(v)]
            if v.size:
                jitter = np.random.default_rng(i).uniform(-0.14, 0.14, v.size)  # fixed, display only
                ax.scatter(
                    i + jitter,
                    v,
                    s=24,
                    c=p.series[0],
                    alpha=0.6,
                    edgecolors=p.surface,
                    linewidths=0.6,
                    zorder=3,
                )
                mean = float(v.mean())
                half = 1.96 * float(v.std(ddof=1)) / np.sqrt(v.size) if v.size > 1 else 0.0
                ax.vlines(i + 0.3, mean - half, mean + half, color=p.ink, lw=1.6, zorder=4)
                ax.hlines(mean, i + 0.22, i + 0.38, color=p.ink, lw=LINE_W, zorder=4)
                ax.annotate(
                    f"{mean:.1f}",
                    xy=(i + 0.38, mean),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    color=p.ink,
                )
            rt = ref_tr.get(name)
            xr = i - 0.3 if rt is not None else i
            if rt is not None and rt.size > 1:
                rhalf = 1.96 * float(rt.std(ddof=1)) / np.sqrt(rt.size)
                ax.vlines(xr, ref[name] - rhalf, ref[name] + rhalf, color=p.series[1], lw=1.6, zorder=4)
            if name in ref:
                ax.plot(
                    xr,
                    ref[name],
                    marker="D",
                    ms=MARKER_SIZE + 1.5,
                    color=p.series[1],
                    mec=p.surface,
                    mew=1.4,
                    ls="none",
                    zorder=5,
                )
        ax.set_xticks(range(len(names)), tick_labels)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.75, len(names) - 0.25)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(f"{readout} rate (Hz)")
        ax.set_xlabel("condition")
        handles = [
            Line2D([], [], ls="none", marker="o", ms=5, color=p.series[0], alpha=0.6, label="trial"),
            Line2D([], [], color=p.ink, lw=1.6, label="mean, 95% interval"),
        ]
        if ref:
            ref_n = sorted({v.size for v in ref_tr.values() if v.size})
            ref_txt = reference_label
            if ref_n:
                span = f"{ref_n[0]}" if len(ref_n) == 1 else f"{ref_n[0]} to {ref_n[-1]}"
                ref_txt += f"\nmean, 95% interval ({span} trials)"
            handles.append(
                Line2D([], [], ls="-", lw=1.6, marker="D", ms=MARKER_SIZE, color=p.series[1], label=ref_txt)
            )
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        n = sorted({data[k].size for k in names})
        n_txt = f"{n[0]}" if len(n) == 1 else f"{n[0]} to {n[-1]}"
        ax.set_title(title or f"{readout}: {n_txt} trials per condition against the reference")
    return fig


# rate histogram (regime check) ------------------------------------------------------------------------
def rate_histogram(
    rates_hz: Any,
    *,
    criterion: bool = True,
    driven: Any = None,
    driven_label: str = "driven (external input)",
    title: str | None = None,
    theme: Theme = "light",
) -> Figure:
    """Distribution of per-neuron rates on a log axis with the docs/04 E1 item 4 line at 100 Hz.

    ``rates_hz`` is (n,) or (trials, n) (averaged over trials). Silent neurons (0 Hz) cannot sit on a log
    axis; their count is given in the title. The share above the line is set against the criterion
    (strictly under ``REGIME_MAX_FRAC_ABOVE`` of neurons above 100 Hz, 2% since PI decision 20).
    ``driven`` (a boolean mask over neurons, or their indices) marks neurons that receive the external
    drive: they are stacked in their own colour and left out of the share above the line, and the title
    says so. ``criterion=False`` draws the line as reference only and writes no verdict (the regime check
    runs under the D1 gain-drive grid).
    """
    threshold_hz = REGIME_RATE_HZ
    r_all = _mean_rates(rates_hz)
    drv = np.zeros(r_all.size, dtype=bool)
    if driven is not None:
        d = np.asarray(driven)
        if d.dtype == bool:
            if d.shape != r_all.shape:
                raise ValueError("driven mask must have one entry per neuron")
            drv = d.copy()
        else:
            drv[d.astype(np.int64)] = True
    ok = np.isfinite(r_all)
    r, drv = r_all[ok], drv[ok]
    n = r.size
    n_drv = int(drv.sum())
    rest = r[~drv]
    pos = r[r > 0]
    n_silent = n - pos.size
    n_counted = rest.size
    frac_above = float((rest > threshold_hz).sum()) / n_counted if n_counted else float("nan")
    lo = min(float(pos.min()) if pos.size else 0.1, 0.1)
    hi = max(float(pos.max()) if pos.size else threshold_hz, threshold_hz * 2)
    edges = np.geomspace(lo, hi * 1.01, 61)
    counts, _ = np.histogram(rest[rest > 0], bins=edges)
    counts_drv, _ = np.histogram(r[drv & (r > 0)], bins=edges)

    with theme_context(theme) as p:
        fig = new_figure(theme, 7.0, 4.2)
        ax = fig.subplots()
        ax.set_xscale("log")
        bar = dict(width=np.diff(edges), align="edge", edgecolor=p.surface, linewidth=0.6, zorder=2)
        ax.bar(edges[:-1], counts, color=p.series[0], label="not driven" if n_drv else None, **bar)
        if n_drv:
            label = f"{driven_label}, n = {n_drv:,}"
            ax.bar(edges[:-1], counts_drv, bottom=counts, color=p.series[1], label=label, **bar)
            ax.legend(loc="upper left")
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.7)
        ax.grid(axis="x", which="both", visible=False)
        _plain_ticks(ax.xaxis, ax.yaxis)
        line_txt = "docs/04 E1 regime check" if criterion else "docs/04 E1 regime line, reference only"
        ref_line(ax, threshold_hz, p, f"{threshold_hz:g} Hz ({line_txt})", "x")
        ax.set_xlabel("mean rate per neuron (Hz, log scale)")
        ax.set_ylabel("neurons per bin (log scale)")
        who = f"{n_counted:,} neurons" if not n_drv else f"{n_counted:,} neurons not driven"
        share = f"{100 * frac_above:.2f}% of {who} above {threshold_hz:g} Hz"
        if criterion:
            head = f"{title or 'Rate distribution'}: {_verdict(frac_above < REGIME_MAX_FRAC_ABOVE)}"
            share += f" (pass < {100 * REGIME_MAX_FRAC_ABOVE:g}%)"
        else:
            head = f"{title or 'Rate distribution'}\n{REGIME_REFERENCE_NOTE}"
        drv_line = ""
        if n_drv:
            drv_above = int((r[drv] > threshold_hz).sum())
            drv_line = f"\n{n_drv:,} driven left out ({drv_above:,} of them above {threshold_hz:g} Hz)"
        ax.set_title(f"{head}\n{share}{drv_line}\n{n_silent:,} of {n:,} silent (0 Hz, not shown)")
    return fig


# saving and logging -----------------------------------------------------------------------------------
def _check_part(part: str, what: str) -> str:
    if not _SAFE.match(part) or ".." in part:
        raise ValueError(f"{what} {part!r}: use letters, digits and . _ = + - only")
    return part


def figure_dir(experiment: str, run: str, root: str | Path | None = None) -> Path:
    """data/figures/<experiment>/<run>/ (or under ``root``)."""
    base = Path(root) if root is not None else FIGURE_ROOT
    return base / _check_part(experiment, "experiment") / _check_part(run, "run")


def save_figure(
    fig: Figure,
    experiment: str,
    run: str,
    name: str,
    *,
    root: str | Path | None = None,
    formats: tuple[str, ...] = ("png", "svg"),
    suffix: str = "",
) -> list[Path]:
    """Write ``fig`` as <name><suffix>.png (dpi 150) and .svg into figure_dir; return the paths.

    Saving re-enters the theme the figure was built in, so ticks drawn lazily keep its colours.
    """
    out = figure_dir(experiment, run, root)
    out.mkdir(parents=True, exist_ok=True)
    stem = _check_part(name, "name") + suffix
    theme: Theme = getattr(fig, _THEME_ATTR, "light")
    paths = []
    with theme_context(theme):
        for fmt in formats:
            if fmt not in ("png", "svg"):
                raise ValueError(f"format {fmt!r}: png or svg")
            path = out / f"{stem}.{fmt}"
            meta = {"Date": None} if fmt == "svg" else {"Software": f"matplotlib {matplotlib.__version__}"}
            fig.savefig(path, format=fmt, dpi=150, facecolor=fig.get_facecolor(), metadata=meta)
            paths.append(path)
    return paths


def save_themed(
    builder: Callable[..., Figure],
    *args: Any,
    experiment: str,
    run: str,
    name: str,
    root: str | Path | None = None,
    formats: tuple[str, ...] = ("png", "svg"),
    **kwargs: Any,
) -> list[Path]:
    """Build ``builder(*args, theme=..., **kwargs)`` once per theme and save each.

    Light files are <name>.png/.svg, dark files <name>.dark.png/.svg.
    """
    paths: list[Path] = []
    for theme in THEMES:
        fig = builder(*args, theme=theme, **kwargs)
        suffix = "" if theme == "light" else f".{theme}"
        paths += save_figure(fig, experiment, run, name, root=root, formats=formats, suffix=suffix)
    return paths


def log_figures(
    paths: Iterable[str | Path],
    run_id: str,
    *,
    tracking_uri: str | None = None,
    artifact_path: str = "figures",
    client: Any = None,
) -> int:
    """Log files (figures, or movies with ``artifact_path="animations"``) to an MLflow run; return the count.

    ``client`` defaults to an MlflowClient on the project store (data/mlruns/mlflow.db or
    MLFLOW_TRACKING_URI, as flybrain.provenance.run_card).
    """
    if client is None:
        import mlflow

        from flybrain.provenance.run_card import default_tracking_uri

        client = mlflow.MlflowClient(tracking_uri=tracking_uri or default_tracking_uri())
    paths = list(paths)
    for path in paths:
        client.log_artifact(run_id, str(path), artifact_path=artifact_path)
    return len(paths)
