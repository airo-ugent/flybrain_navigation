"""The PI's message figures: one figure per result, its finding in the title, its criterion drawn.

Every figure is redrawn from stored results (data/derived) or from the numbers of a decision record (cited
in its footer); nothing is simulated. Output: data/figures/pi/<name>.png and .svg, 1400 px wide at 150 dpi,
in the status page's palette (the CSS tokens of scripts/status_page.py). Every number is a smoke until the
registration note is filed; each figure says so once, in its bottom-left corner.

    uv run --frozen python -I scripts/pi_figures.py [--only NAME ...] [--out DIR]

Exits 1 naming every missing source (the other figures are still drawn). CPU only, a few seconds per figure.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DERIVED = ROOT / "data" / "derived"
FIGURES = ROOT / "data" / "figures"
OUT = FIGURES / "pi"

# ---------------------------------------------------------------- style: the status page's tokens

INK, INK_2, MUTED = "#1b211d", "#2f3b34", "#5f6a63"
LINE, LINE_2, SURFACE = "#d7ddd7", "#e8ece7", "#ffffff"
SMOKE_BG, SMOKE_LINE = "#f8f1dc", "#c9a53a"
BAND = "#e3f1e5"  # --prov-bg: the criterion's pass region
PASS, FAIL = "#237a47", "#b0321f"
# Verdict stamps: (background, text, border) as the page's badges.
VERDICTS = {
    "PASS": (PASS, "#ffffff", PASS),
    "FAIL": (FAIL, "#ffffff", FAIL),
    "OPEN": ("#f3d27a", "#3f2d00", "#f3d27a"),
    "SET ASIDE": ("#e4e8e3", "#4b544e", "#e4e8e3"),
    "PROVISIONAL": ("#e3f1e5", "#1d5a34", PASS),
}
# Networks: categorical slots in fixed order (validated: CVD and normal-vision separation on all pairs).
NET = {"connectome": "#2a78d6", "N1": "#eb6834", "N3c": "#7a3fa0", "N5": "#1baf7a"}
SERIF, SANS, MONO = ["DejaVu Serif"], ["DejaVu Sans"], ["DejaVu Sans Mono"]
SMOKE = "smoke: nothing is registered"
DPI, WIDTH_IN = 150, 1400 / 150

plt.rcParams.update(
    {
        "font.family": SANS,
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 13,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": LINE,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": SURFACE,
        "axes.grid": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11.5,
        "legend.frameon": False,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "svg.fonttype": "none",
    }
)


class MissingSource(Exception):
    """A stored result the figure needs is not there."""


def need(path: Path) -> Path:
    if not path.exists():
        raise MissingSource(str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path))
    return path


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(need(path).read_text())


MARGIN_IN = 0.3  # left and right page margin


def wrap(fig: Figure, text: str, width_px: float, **kw) -> str:
    """Greedy word wrap of ``text`` to ``width_px`` as rendered with ``kw``."""
    r = fig.canvas.get_renderer()
    probe = fig.text(0, 0, "", **kw)
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        probe.set_text(trial)
        if cur and probe.get_window_extent(r).width > width_px:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    probe.remove()
    return "\n".join([*lines, cur])


def page(height_in: float, title: str, subtitle: str, verdict: str | None, source: str, legend_in: float = 0):
    """A 1400 px figure with the finding as its title, a verdict stamp top right, the smoke stamp bottom left
    and the record path above it. The header and footer are measured; ``save`` lays the axes out in the
    space between (with ``legend_in`` inches kept free above the footer for a figure legend)."""
    fig = plt.figure(figsize=(WIDTH_IN, height_in), dpi=DPI)
    r = fig.canvas.get_renderer()
    px = fig.dpi
    w_px, h_px = WIDTH_IN * px, height_in * px
    x0, x1, y = MARGIN_IN / WIDTH_IN, 1 - MARGIN_IN / WIDTH_IN, 1 - 0.2 / height_in
    room = w_px - 2 * MARGIN_IN * px
    if verdict:
        badge = stamp(fig, verdict, x1, y, size=14)
        room -= badge.get_window_extent(r).width + 0.25 * px
    kw = {"family": SERIF, "size": 18, "weight": "bold", "color": INK, "linespacing": 1.15}
    t = fig.text(x0, y, wrap(fig, title, room, **kw), ha="left", va="top", **kw)
    y = t.get_window_extent(r).y0 / h_px - 0.1 / height_in
    if subtitle:
        kw = {"size": 12.5, "color": MUTED, "linespacing": 1.3}
        t = fig.text(x0, y, wrap(fig, subtitle, w_px - 2 * MARGIN_IN * px, **kw), ha="left", va="top", **kw)
        y = t.get_window_extent(r).y0 / h_px
    smoke = fig.text(
        x0, 0.12 / height_in, SMOKE, ha="left", va="bottom", size=10.5, color=MUTED, style="italic"
    )
    kw = {"size": 9.5, "color": MUTED, "family": MONO, "linespacing": 1.25}
    src_y = smoke.get_window_extent(r).y1 / h_px + 0.04 / height_in
    src = fig.text(
        x0, src_y, wrap(fig, source, w_px - 2 * MARGIN_IN * px, **kw), ha="left", va="bottom", **kw
    )
    fig._pi_rect = (
        0.01,
        src.get_window_extent(r).y1 / h_px + (0.08 + legend_in) / height_in,
        0.975,
        y - 0.1 / height_in,
    )
    fig._pi_legend_y = src.get_window_extent(r).y1 / h_px + 0.06 / height_in
    return fig


def legend(fig: Figure, handles, labels, ncol: int) -> None:
    """A figure legend in the strip kept free above the footer."""
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=ncol,
        bbox_to_anchor=(0.5, fig._pi_legend_y),
        fontsize=11.5,
        handletextpad=0.5,
        columnspacing=1.6,
    )


def stamp(where, verdict: str, x: float, y: float, note: str = "", size: float = 13):
    """The verdict badge (the page's badge colours) anchored at its top-right corner (x, y) in figure or
    axes fraction."""
    bg, fg, edge = VERDICTS[verdict]
    text = verdict + (f"  {note}" if note else "")
    kw = {"transform": where.transAxes} if hasattr(where, "transAxes") else {}
    return where.text(
        x,
        y,
        text,
        ha="right",
        va="top",
        size=size,
        weight="bold",
        color=fg,
        family=SANS,
        bbox={"boxstyle": "round,pad=0.35,rounding_size=0.15", "fc": bg, "ec": edge, "lw": 1.2},
        zorder=10,
        **kw,
    )


def criterion(
    ax, y: float, label: str, *, ls: str = "-", color: str = INK, side: str = "right", va: str = "bottom"
) -> None:
    """The criterion as a labelled horizontal line across the axes."""
    ax.axhline(y, color=color, lw=1.6, ls=ls, zorder=4)
    if side == "out":  # beside the axes, right, for lines that cross the bars
        ax.text(
            1.02,
            y,
            label,
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            size=11.5,
            color=color,
            weight="bold",
        )
        return
    x = 0.995 if side == "right" else 0.005
    ax.text(
        x,
        y,
        label,
        transform=ax.get_yaxis_transform(),
        ha=side,
        va=va,
        size=11.5,
        color=color,
        weight="bold",
        zorder=5,
        bbox={"fc": SURFACE, "ec": "none", "pad": 1, "alpha": 0.85},
    )


def grid_y(ax) -> None:
    ax.yaxis.grid(True, color=LINE_2, lw=0.8)
    ax.set_axisbelow(True)


def pct(ax, top: float = 1.0) -> None:
    ax.set_ylim(0, top)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def net_of(name: str) -> str:
    return "connectome" if name.startswith(("identity", "connectome")) else name.split("-")[0]


def save(fig: Figure, name: str, out: Path, *, w_pad: float = 2.0, h_pad: float = 2.0) -> list[Path]:
    """Lay the axes out between header and footer, then write png and svg."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig.tight_layout(rect=fig._pi_rect, w_pad=w_pad, h_pad=h_pad)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.png", out / f"{name}.svg"]
    for p in paths:
        fig.savefig(p, dpi=DPI)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------- 1. regime


def fig_regime(out: Path) -> list[Path]:
    run = DERIVED / "E1_regime_check" / "b3a82b2897e05a5b"
    res = load_yaml(run / "results.yaml")
    lo, hi = res["band_hz"]
    gain, drive = 0.06875, 1.0  # the decided point (PI decisions 1, 13, 20)

    def at_point(net: dict) -> dict:
        return next(p for row in net["grid"] for p in row if p["gain_mv"] == gain and p["drive"] == drive)

    pts = {name: at_point(net) for name, net in res["grid"].items()}
    rungs = ["N5", "N1", "N3c"]
    passing = {r: sum(p["passes"] for n, p in pts.items() if net_of(n) == r) for r in rungs}
    counts = {r: sum(net_of(n) == r for n in pts) for r in rungs}
    conn_name = next(n for n in pts if net_of(n) == "connectome")
    conn = pts[conn_name]

    # The connectome's superclass means at the point, from its stored rate array and the male-cns labels.
    import pyarrow.feather as feather

    from flybrain.connectome.malecns import ANNOTATIONS, DEFAULT_ROOT

    z = np.load(need(run / f"rates_frontend_{conn_name}.npz"))
    i, j = list(z["gains_mv"]).index(gain), list(z["rates_hz"]).index(drive)
    ann = feather.read_table(need(DEFAULT_ROOT / ANNOTATIONS), columns=["bodyId", "superclass"]).to_pandas()
    sc = pd.Series(ann["superclass"].to_numpy(), index=ann["bodyId"].to_numpy()).reindex(z["neuron_id"])
    means = pd.Series(z["rates"][i, j]).groupby(sc.to_numpy()).mean().sort_values()
    out_band = means[(means < lo) | (means > hi)]

    fig = page(
        8.6,
        f"The network regime passes at g_fe 0.05: every rung 19 of 19, the connectome {conn['n_in_band']} of "
        f"{conn['n_superclasses']} superclasses in band",
        "A drive-alone pass: the drive plus the front end pass by themselves. Criterion (PI decision 20): at "
        f"least 80% of superclasses in {lo:g} to {hi:g} Hz and under 2% of neurons above 100 Hz; "
        "the connectome "
        "and 18 of 19 per rung; read at 0.06875 mV, 1 Hz.",
        "PASS",
        "docs/decisions/wp1-relaxed-point.md · data/derived/E1_regime_check/b3a82b2897e05a5b",
    )
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], height_ratios=[1, 1.15])

    ax = fig.add_subplot(gs[:, 0])
    y = np.arange(len(means))
    ax.axvspan(lo, hi, color=BAND, zorder=0)
    ax.add_patch(
        Rectangle((0.5, -0.6), 4.5, len(means) + 0.2, fill=False, ec=MUTED, ls="--", lw=1.2, zorder=1)
    )
    colours = [FAIL if k in out_band.index else INK_2 for k in means.index]
    ax.scatter(means.to_numpy(), y, s=46, c=colours, zorder=3, edgecolors=SURFACE, linewidths=1)
    ax.set_yticks(y, [k.replace("_", " ") for k in means.index], fontsize=10.5)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 60)
    ax.set_ylim(-0.8, len(means) - 0.2)
    ax.set_xticks([0.1, 0.5, 1, 5, 10, 50], ["0.1", "0.5", "1", "5", "10", "50"])
    ax.set_xlabel("mean rate per superclass (Hz, log scale)")
    need_in = int(np.ceil(0.8 * len(means)))  # decision 20: at least 80% of superclasses in band
    ax.set_title(f"In band: {len(means) - len(out_band)} of {len(means)} (need {need_in})", pad=10)
    ax.text(
        1.7,
        0.025,
        f"shaded: the band\n{lo:g} to {hi:g} Hz\ndashed: old band\n0.5 to 5 Hz",
        transform=ax.get_xaxis_transform(),
        ha="left",
        va="bottom",
        size=10.5,
        color=MUTED,
        linespacing=1.2,
        bbox={"fc": SURFACE, "ec": LINE_2, "pad": 4, "alpha": 0.92},
    )
    for k, v in out_band.items():
        right = v < lo
        ax.annotate(
            (f"{v:.2f} Hz" if v < 1 else f"{v:.1f} Hz"),
            (v, means.index.get_loc(k)),
            xytext=(9 if right else -9, 0),
            textcoords="offset points",
            va="center",
            ha="left" if right else "right",
            size=10.5,
            color=FAIL,
            weight="bold",
        )
    ax.tick_params(axis="y", length=0)

    ax = fig.add_subplot(gs[0, 1])
    xs = np.arange(len(rungs))
    ax.bar(xs, [passing[r] for r in rungs], width=0.6, color=[NET[r] for r in rungs], zorder=3)
    for x, r in zip(xs, rungs, strict=True):
        ax.text(
            x,
            9,
            f"{passing[r]}\nof\n{counts[r]}",
            ha="center",
            va="center",
            size=11,
            color="white",
            weight="bold",
            zorder=4,
        )
    criterion(ax, 18, "rule: 18 of 19", side="right", va="top")
    ax.set_xticks(xs, rungs)
    ax.set_ylim(0, 20)
    ax.set_yticks([0, 5, 10, 15, 19])
    ax.set_ylabel("instances passing")
    ax.set_title("Instances passing", pad=10)
    grid_y(ax)

    ax = fig.add_subplot(gs[1, 1])
    order = ["connectome", *rungs]
    rng = np.random.default_rng(0)
    for x, r in enumerate(order):
        vals = [100 * p["frac_above_100hz"] for n, p in pts.items() if net_of(n) == r]
        ax.scatter(
            x + rng.uniform(-0.16, 0.16, len(vals)),
            vals,
            s=30,
            color=NET[r],
            zorder=3,
            edgecolors=SURFACE,
            linewidths=0.6,
        )
    criterion(ax, 2.0, "bar 2% (decision 20)", side="right")
    criterion(ax, 1.0, "old bar 1%", ls="--", color=MUTED, side="right", va="top")
    ax.set_xticks(range(len(order)), order, rotation=25, ha="right")
    ax.set_ylim(0, 2.5)
    ax.set_ylabel("neurons above 100 Hz (%)")
    ax.set_title("Above 100 Hz", pad=10)
    grid_y(ax)
    return save(fig, "regime", out, w_pad=3)


# ---------------------------------------------------------------- 2. gates


def fig_gates(out: Path) -> list[Path]:
    runs = {
        "now": DERIVED / "D1_gates_bcd" / "76fdfe33ce4ae89c",
        "sprint 26": DERIVED / "D1_gates_bcd" / "cda76540b76cf8cf",
        "old": DERIVED / "D1_gates_bcd" / "0ab525d54ba5f3d9",
    }
    res = {k: load_yaml(p / "results.yaml")["gates"] for k, p in runs.items()}
    nets = list(res["now"])  # connectome, N1-8b236d, N3c-8a1dad
    ctrls = ["bc_recede_lv40ms", "bc_translate_lv40ms", "bc_dim_lv40ms"]

    def readouts(g: dict) -> dict[str, list[float]]:
        """Per panel: the bars' values (share of trials) for one network."""
        bc, d = g["bc"], g["d"]

        def raised(dn: str) -> tuple[float, float]:
            f = bc[dn]["baseline"]["raised_fraction"]
            return f["bc_loom_lv40ms"], max(f[c] for c in ctrls)

        gf, mdn = raised("DNp01_R"), raised("MDN")
        return {
            "b": [bc["LPLC2_R"]["all"], bc["LC4_R"]["all"]],
            "c": [gf[0], gf[1], mdn[0], mdn[1]],
            "d": [d[v]["fraction"] for v in ("v15", "v30", "v60")],
        }

    vals = {k: {n: readouts(g[n]) for n in nets} for k, g in res.items()}
    fig = page(
        7.8,
        "At g_fe 0.05 the rotation gate holds on the connectome; the loom gates fail on every network",
        "Bars: share of 30 trials meeting each readout at the decided point (g_fe 0.05, Poisson 1 Hz). "
        "Markers: the same readout at the sprint 26 point (g_fe 0.0125) and at the old point (sprint 23, "
        "g_fe 0.05, 2 Hz). One instance per rung: descriptive, not a rank.",
        None,
        "docs/decisions/wp1-relaxed-point.md · data/derived/D1_gates_bcd/76fdfe33ce4ae89c (decided point), "
        "cda76540b76cf8cf (sprint 26), 0ab525d54ba5f3d9 (old point)",
        legend_in=0.4,
    )
    gs = fig.add_gridspec(1, 3, width_ratios=[2, 4, 3])
    panels = [
        ("b", "(b) Loom detectors\nbeat every control", ["LPLC2 R", "LC4 R"], [(0.8, "80%")], "FAIL", ""),
        (
            "c",
            "(c) Escape DNs: raised by loom,\nnot by the worst control (shaded)",
            ["GF\nloom", "GF\ncontrol", "MDN\nloom", "MDN\ncontrol"],
            [(0.8, "loom >= 80%"), (0.1, "controls <= 10%")],
            "FAIL",
            "",
        ),
        (
            "d",
            "(d) Steering DNs follow\nthe rotation (deg/s)",
            ["15", "30", "60"],
            [(0.9, "90%")],
            "PASS",
            "connectome only",
        ),
    ]
    w = 0.26
    for k, (key, title, labels, crit, verdict, note) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        xs = np.arange(len(labels))
        for m, n in enumerate(nets):
            x = xs + (m - 1) * w
            ax.bar(x, vals["now"][n][key], width=w - 0.03, color=NET[net_of(n)], zorder=3, label=n)
            ax.scatter(
                x,
                vals["sprint 26"][n][key],
                marker="D",
                s=34,
                facecolors=SURFACE,
                edgecolors=INK,
                linewidths=1.3,
                zorder=5,
                label="sprint 26 point" if m == 0 else None,
            )
            ax.scatter(
                x,
                vals["old"][n][key],
                marker="_",
                s=150,
                color=INK,
                linewidths=2.2,
                zorder=5,
                label="old point" if m == 0 else None,
            )
        for y, lab in crit:
            criterion(ax, y, lab, side="left" if y < 0.5 else "right", va="bottom")
        if key == "c":
            for x in xs[1::2]:
                ax.axvspan(x - 1.6 * w, x + 1.6 * w, color=LINE_2, zorder=0)
        ax.set_xticks(xs, labels, fontsize=11.5)
        pct(ax, 1.22)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        if k == 0:
            ax.set_ylabel("trials meeting the readout")
        ax.set_title(title, pad=8, fontsize=12.5)
        grid_y(ax)
        stamp(ax, verdict, 1.0, 1.0, note, size=11.5)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    legend(fig, handles, labels, ncol=5)
    return save(fig, "gates", out)


# ---------------------------------------------------------------- 3. ladder


def fig_ladder(out: Path) -> list[Path]:
    rep = DERIVED / "ladder_report" / "4d66e2d3e5b003be"
    df = pd.read_parquet(need(rep / "report.parquet"))
    man = load_yaml(rep / "manifest.yaml")
    fw = pd.read_parquet(need(DERIVED / "ladder_report" / "62f96d7626f5719c" / "report.parquet"))
    rungs = ["N5", "N1", "N3c"]
    df = df[df["rung"].isin(rungs)]
    n = df.groupby("rung").size()
    fwn = fw.loc[fw["rung"] == "N3c", "changed_share"]
    fig = page(
        7.2,
        "Every rung moves more than 30% of the input-to-DN weight",
        f"Male CNS, {n.min()} instances per rung (box plots; points are instances). "
        "Left: the validity floor, "
        "the changed share of effective VPN-to-DN weight. Right: edges changed, beside the most N3c's blocks "
        f"permit and what a random block-preserving graph changes: N1's 95% is a gate; N3c's cap and chance "
        "level are reported, not a gate (decision 14). "
        f"FlyWire, {len(fwn)} seeds: N3c median {100 * fwn.median():.0f}%, all clear.",
        "PASS",
        "docs/decisions/wp3-ladder-report-decided.md · data/derived/ladder_report/4d66e2d3e5b003be "
        "(FlyWire: 62f96d7626f5719c)",
    )
    gs = fig.add_gridspec(1, 2)
    rng = np.random.default_rng(0)

    def boxes(ax, col: str) -> None:
        data = [df.loc[df["rung"] == r, col].to_numpy() for r in rungs]
        for x, (r, v) in enumerate(zip(rungs, data, strict=True), 1):
            ax.scatter(x + rng.uniform(-0.22, 0.22, len(v)), v, s=12, color=NET[r], alpha=0.6, zorder=2, lw=0)
        ax.boxplot(
            data,
            widths=0.55,
            showfliers=False,
            zorder=3,
            medianprops={"color": INK, "lw": 2.2},
            boxprops={"color": INK_2},
            whiskerprops={"color": INK_2},
            capprops={"color": INK_2},
        )
        ax.set_xticks(range(1, 4), rungs)
        ax.set_xlabel("rung")
        grid_y(ax)

    ax = fig.add_subplot(gs[0, 0])
    boxes(ax, "changed_share")
    criterion(ax, 0.3, "floor 30%", side="right")
    ax.set_ylim(0, 3.2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("changed share of input-to-DN weight")
    ax.set_title("Validity: all clear the floor", pad=10)
    for x, r in enumerate(rungs, 1):
        med = df.loc[df["rung"] == r, "changed_share"].median()
        ax.text(x + 0.34, med, f"{100 * med:.0f}%", va="center", ha="left", size=12, color=INK_2)

    ax = fig.add_subplot(gs[0, 1])
    boxes(ax, "edges_changed")
    cap, chance = man["caps"]["N3c"]["max_changed_share"], man["caps"]["N3c"]["chance_changed_share"]
    ax.hlines(cap, 2.55, 3.45, color=INK, lw=2, zorder=4)
    ax.hlines(chance, 2.55, 3.45, color=INK, lw=1.6, ls="--", zorder=4)
    ax.text(2.5, cap, f"N3c block cap {100 * cap:.0f}%", ha="right", va="center", size=11.5, color=INK)
    ax.text(2.5, chance, f"chance {100 * chance:.0f}%", ha="right", va="center", size=11.5, color=INK)
    ax.hlines(0.95, 1.55, 2.45, color=INK, lw=2, zorder=4)  # N1's edges-changed gate (decision 14)
    ax.text(2.5, 0.95, "N1 gate 95%", ha="left", va="center", size=11.5, color=INK, weight="bold")
    med = df.loc[df["rung"] == "N3c", "edges_changed"].median()
    ax.text(3, med - 0.03, f"{100 * med:.0f}%", ha="center", va="top", size=12, color=INK_2)
    pct(ax, 1.08)
    ax.set_ylabel("edges changed (share of rewirable edges)")
    ax.set_title("Edges changed", pad=10)
    return save(fig, "ladder", out, w_pad=3)


# ---------------------------------------------------------------- 4. teacher quality bar

# From the records' tables (16 training and 8 evaluation rooms, CPU kinematic rehearsal). Rows: the old
# teacher (wp2-teacher-clutter.md "sweep base"), 28b final (it2; wp2-people-yield.md recomputes its training
# p5 as 0.34 m), 28c (1)+(2) (wp2-people-yield.md), 28d (1)+(2) (wp2-people-pass.md), 29a walkers >= 2.6 m
# (wp2-walkers-width.md), 29b as committed (wp2-standing-person.md), 29d (1)+(2)+(3) occupancy memory
# (wp2-yield-hysteresis.md), 29e the person turns back, the cone anchored, the teacher's bounded back-off
# (wp2-backing-off.md, the committed row with the review fix). Sprint 29c (wp2-spin-walking.md) was
# reverted and is not a step.
TEACHER = pd.DataFrame(
    [
        ("Old", 0, 16, 0, 8, 4, 1, 1, 1, 0.63, 0.82),
        ("28b", 4, 16, 1, 8, 0, 9, 0, 4, 0.34, 0.70),
        ("28c", 4, 16, 6, 8, 0, 9, 0, 1, 0.54, 0.73),
        ("28d", 2, 16, 4, 8, 0, 0, 0, 0, 0.55, 0.53),
        ("29a", 5, 16, 2, 8, 0, 0, 0, 0, 0.54, 0.56),
        ("29b", 7, 16, 2, 8, 0, 1, 0, 0, 0.53, 0.64),
        ("29d", 7, 16, 5, 8, 0, 0, 0, 0, 0.63, 0.69),
        ("29e", 6, 16, 6, 8, 0, 0, 0, 0, 0.63, 0.68),
    ],
    columns=[
        "step",
        "train",
        "n_train",
        "eval",
        "n_eval",
        "static_train",
        "person_train",
        "static_eval",
        "person_eval",
        "p5_train",
        "p5_eval",
    ],
)


def fig_teacher_bar(out: Path) -> list[Path]:
    for rec in (
        "wp2-teacher-clutter.md",
        "wp2-people-yield.md",
        "wp2-people-pass.md",
        "wp2-walkers-width.md",
        "wp2-standing-person.md",
        "wp2-spin-walking.md",
        "wp2-yield-hysteresis.md",
        "wp2-backing-off.md",
    ):
        need(ROOT / "docs" / "decisions" / rec)
    t = TEACHER
    fig = page(
        11.0,
        "The teacher no longer collides and reaches half the rooms; a person turning back freed three sealed "
        "rooms, the count did not move, and the bar is 95%",
        "Quality bar: success at least 95%, no collision, 5th-percentile people clearance at least 0.5 m, "
        "on a CPU kinematic rehearsal of 16 training and 8 evaluation rooms. Steps: 28b cost-to-go on the "
        "scan grid and stall recovery; 28c people yield, clutter-free route corridor; 28d people walk round, "
        "the teacher passes a standing person at 0.5 m; 29a walkers' paths kept off sections under 2.6 m; "
        "29b the teacher routes round a standing person; 29d yield-cone hysteresis, the step back clear of "
        "the robot, a 1 s occupancy memory; 29e the person turns back, the cone anchored at the first yield, "
        "the teacher's bounded back-off. No step meets all three.",
        "FAIL",
        "docs/decisions/wp2-teacher-clutter.md, wp2-people-yield.md, wp2-people-pass.md, "
        "wp2-walkers-width.md, wp2-standing-person.md, wp2-yield-hysteresis.md, wp2-backing-off.md (their "
        "tables on the 16 training and 8 evaluation rooms; pi-report.md). Contacts: every row sums its "
        "record's training and evaluation counts over all 24 rooms. 29d's and 29e's runs use the "
        "net-displacement stall cut (29b reads eval p5 0.66 m under it). Sprint 29c, a spin cost for "
        "walking people only, was tried and reverted (wp2-spin-walking.md) and is not a step.",
        legend_in=0.4,
    )
    gs = fig.add_gridspec(2, 2)  # eight steps: success across the top, contacts and clearance below
    xs = np.arange(len(t))
    w = 0.4
    split = {"train": ("#2a78d6", "training rooms (16)"), "eval": ("#eb6834", "evaluation rooms (8)")}

    ax = fig.add_subplot(gs[0, :])
    for m, s in enumerate(("train", "eval")):
        rate = t[s] / t[f"n_{s}"]
        ax.bar(xs + (m - 0.5) * w, rate, width=w - 0.04, color=split[s][0], zorder=3, label=split[s][1])
        for x, v, k in zip(xs + (m - 0.5) * w, rate, t[s], strict=True):
            ax.text(x, v + 0.015, f"{k}", ha="center", va="bottom", size=11, color=INK_2)
    criterion(ax, 0.95, "bar 95%", side="right")
    pct(ax, 1.05)
    ax.set_ylabel("rooms reaching the goal")
    ax.set_title("Success (room count on the bars)", pad=10)

    ax = fig.add_subplot(gs[1, 0])
    static = t["static_train"] + t["static_eval"]
    person = t["person_train"] + t["person_eval"]
    ax.bar(xs, static, width=0.6, color="#5f6a63", zorder=3, label="static")
    ax.bar(
        xs,
        person,
        width=0.6,
        bottom=static,
        color="#7a3fa0",
        zorder=3,
        label="person",
        edgecolor=SURFACE,
        linewidth=1.5,
    )
    for x, s_, p_ in zip(xs, static, person, strict=True):
        ok = s_ + p_ == 0
        ax.text(
            x,
            s_ + p_ + 0.25,
            "0" if ok else f"{s_} + {p_}",
            ha="center",
            va="bottom",
            size=11.5,
            color=PASS if ok else INK_2,
            weight="bold" if ok else "normal",
        )
    ax.set_ylim(0, 21)
    ax.set_ylabel("contacts in the 24 rooms")
    ax.set_title("Contacts (bar: none)", pad=10)
    ax.legend(loc="upper right", title="static + person", title_fontsize=11)

    ax = fig.add_subplot(gs[1, 1])
    for m, s in enumerate(("train", "eval")):
        ax.bar(xs + (m - 0.5) * w, t[f"p5_{s}"], width=w - 0.04, color=split[s][0], zorder=3)
    criterion(ax, 0.5, "bar\n0.5 m", side="out")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("5th-percentile people clearance (m)")
    ax.set_title("People clearance", pad=10)

    for ax in fig.axes:
        ax.set_xticks(xs, t["step"])
        ax.set_xlabel("teacher step")
        grid_y(ax)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    legend(fig, handles, labels, ncol=2)
    return save(fig, "teacher_bar", out, w_pad=4)


# ---------------------------------------------------------------- 5. a T1 room


def draw_room(ax, rects, clutter, route, people_paths, start, goal) -> None:
    for cx, cy, sx, sy in rects:
        ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color=INK, lw=0, zorder=2))
    for kind, x, y, size, *_ in clutter:
        shape = (
            Rectangle((x - size[0] / 2, y - size[1] / 2), *size) if kind == "box" else Circle((x, y), size[0])
        )
        shape.set(color="#9aa39d", lw=0, zorder=2)
        ax.add_patch(shape)
    for k, (xs, ys) in enumerate(people_paths):
        ax.plot(
            xs,
            ys,
            color=NET["N1"],
            lw=1.6,
            ls=(0, (4, 2)),
            zorder=3,
            label="walkers' paths" if k == 0 else None,
        )
    ax.plot(*np.asarray(route).T, color=NET["connectome"], lw=2.2, zorder=4, label="planner route")
    ax.plot(*start[:2], "s", color=NET["connectome"], ms=10, zorder=6, label="start")
    ax.plot(*goal[:2], "*", color=PASS, ms=17, zorder=6, mec=SURFACE, label="goal (0.5 m region)")
    ax.add_patch(Circle(goal[:2], 0.5, fill=False, ec=PASS, lw=1.2, zorder=5))
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def scale_bar(ax, x: float, y: float) -> None:
    ax.plot([x, x + 2], [y, y], color=INK, lw=2.5, clip_on=False, solid_capstyle="butt")
    ax.text(x + 1, y - 0.12, "2 m", ha="center", va="top", size=11, color=INK)


def fig_t1_room(out: Path) -> list[Path]:
    try:
        from sim.scenes import t1

        room = t1.draw(0, t1.seed("train", 0), "nominal")
        cfg = t1.CFG
    except Exception as exc:  # the scene module is under a sprint's edits: fall back to the stored figure
        room, info = (
            None,
            f"sim/scenes/t1.py failed ({type(exc).__name__}: {exc}); the stored figure is shown",
        )
    fig = page(
        7.6,
        f"A T1 room: a planner route of {room.path_m if room else 19.6:.1f} m among clutter and walkers "
        "(values proposed, not registered)",
        "Training seed 1,000,000 drawn at the current tree. Every scene value is a [design] proposal "
        "(experiments/E3_closedloop/t1_scenes.yaml).",
        "PROVISIONAL",
        "docs/decisions/wp2-t1-scenes.md, wp2-people-yield.md, wp2-walkers-width.md · "
        "sim/scenes/t1.py at the "
        "current tree",
    )
    gs = fig.add_gridspec(1, 2, width_ratios=[1.8, 1])
    ax = fig.add_subplot(gs[0, 0])
    if room is None:
        ax.imshow(plt.imread(need(FIGURES / "wp2-t1-scenes" / "t1_train_1000000.png")))
        ax.axis("off")
    else:
        corridor = t1.R_ROBOT + cfg["clutter"]["path_clear_m"]
        draw_room(
            ax,
            room.floor_rects(),
            room.clutter,
            room.path,
            [tuple(zip(*p.path, strict=True)) for p in room.people],
            room.start,
            room.goal,
        )
        # The clutter-free corridor: discs of the footprint radius plus path_clear_m along the route.
        s_m = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(room.path, axis=0).T))])
        at = np.arange(0, s_m[-1], 0.05)
        for x, y in zip(
            np.interp(at, s_m, room.path[:, 0]), np.interp(at, s_m, room.path[:, 1]), strict=True
        ):
            ax.add_patch(Circle((x, y), corridor, fc=BAND, ec="none", zorder=1))
        ax.add_patch(Rectangle((0, 0), 0, 0, fc=BAND, ec="none", label="clutter-free corridor"))
        lx, ly = room.size
        ax.set(xlim=(-lx / 2 - 0.3, lx / 2 + 0.3), ylim=(-ly / 2 - 0.3, ly / 2 + 0.3))
        scale_bar(ax, -lx / 2, -ly / 2 - 0.45)
        lo, hi = cfg["path_m"]
        pw = cfg["people"]
        wide = f" and keep to sections at least {pw['min_width_m']:g} m wide" if "min_width_m" in pw else ""
        info = "\n\n".join(
            [
                f"Room: {room.family}, {room.shape} plan,\n{lx:.1f} x {ly:.1f} m",
                f"Route: {room.path_m:.1f} m, the planner's\npath; the rule asks {lo:g} to {hi:g} m",
                f"Clutter: {len(room.clutter)} items, none within\n{corridor:.2f} m of the route "
                "(footprint\nradius plus 0.1 m)",
                f"Walkers: {len(room.people)}, at {pw['speed'][0]:g} to {pw['speed'][1]:g} m/s;\nthey yield "
                f"to the robot{wide.replace(' and keep', ',' + chr(10) + 'keep')}",
            ]
        )
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")
    ax2.text(
        0.03,
        0.98,
        info,
        transform=ax2.transAxes,
        va="top",
        ha="left",
        size=12.5,
        color=INK_2,
        linespacing=1.3,
        wrap=True,
        bbox={"fc": "#f5f6f3", "ec": LINE, "boxstyle": "round,pad=0.7"},
    )
    if room is not None:
        h, labels = ax.get_legend_handles_labels()
        ax2.legend(h, labels, loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=12)
    return save(fig, "t1_room", out, w_pad=1)


# ---------------------------------------------------------------- 6. closed loop, set aside


def fig_closed_loop(out: Path) -> list[Path]:
    run = DERIVED / "closed_loop_scores" / "2eefe33a5bbafaeb"
    ep = pd.read_csv(need(run / "episodes.csv"))
    res = load_yaml(run / "results.yaml")
    arms = ["connectome", *sorted(a for a in res["arms"] if a != "connectome")]
    contact = ep["ended_by"] != "arrival"
    rooms = sorted({r.rsplit("-", 1)[1] for r in ep.loc[contact, "room"]})
    fig = page(
        6.8,
        "The loop-room task asked nothing of the brain: every arrival scores near 1 (set aside, decision 24)",
        f"pSPL per episode, 16 rooms by nominal and T4.1 per arm. {int((~contact).sum())} of {len(ep)} "
        f"episodes arrive and score 1; the arms differ only through the contact rooms ({', '.join(rooms)}). "
        "The T1 flow replaces this task.",
        "SET ASIDE",
        "docs/decisions/wp3-closed-loop-arrival.md · data/derived/closed_loop_scores/2eefe33a5bbafaeb",
        legend_in=0.4,
    )
    ax = fig.add_subplot(fig.add_gridspec(1, 1)[0, 0])
    rng = np.random.default_rng(0)
    for x, a in enumerate(arms):
        e = ep[ep["arm"] == a]
        c = (e["ended_by"] != "arrival").to_numpy()
        jit = rng.uniform(-0.22, 0.22, len(e))
        ax.scatter(
            x + jit[~c],
            e.loc[~c, "pspl"],
            s=24,
            color="#9aa39d",
            zorder=3,
            label="arrived" if x == 0 else None,
        )
        ax.scatter(
            x + jit[c],
            e.loc[c, "pspl"],
            s=36,
            color=FAIL,
            marker="D",
            zorder=4,
            label=f"ended in a contact (rooms {' and '.join(rooms)})" if x == 0 else None,
        )
        ax.hlines(
            res["arms"][a]["statistic"],
            x - 0.32,
            x + 0.32,
            color=NET[net_of(a)],
            lw=3.5,
            zorder=5,
            label="arm mean under T4.1 (colour: rung)" if x == 0 else None,
        )
    ax.set_xticks(range(len(arms)), arms, rotation=30, ha="right", fontsize=11.5)
    ax.set_ylim(-0.03, 1.08)
    ax.set_xlim(-0.6, len(arms) - 0.4)
    ax.set_ylabel("pSPL per episode")
    ax.set_xlabel("arm (connectome, five N1 and five N3c instances)")
    grid_y(ax)
    handles, labels = ax.get_legend_handles_labels()
    legend(fig, handles, labels, ncol=3)
    return save(fig, "closed_loop_setaside", out)


# ---------------------------------------------------------------- 7. the two-room Isaac smoke


def fig_smoke_two_rooms(out: Path) -> list[Path]:
    batch = DERIVED / "twin_batches" / "20261013T111719Z"
    eps = []
    for e in ("e00", "e01"):
        d = batch / f"20261013T111719Z-{e}"
        eps.append((e, load_yaml(d / "manifest.yaml"), np.load(need(d / "streams.npz"))))
    fig = page(
        7.2,
        "The Isaac path works on T1 rooms: one arrival, one hover (a pipeline test)",
        "The teacher drives the twin in two T1 rooms (batch 20261013T111719Z, GPU). The rooms were drawn "
        "before sprint 28c's corridor rule. A pipeline test, no bar.",
        "PROVISIONAL",
        "docs/decisions/wp2-teacher-drive.md · data/derived/twin_batches/20261013T111719Z",
        legend_in=0.75,
    )
    gs = fig.add_gridspec(1, 2)
    driven_c = NET["N3c"]
    for k, (e, man, z) in enumerate(eps):
        ax = fig.add_subplot(gs[0, k])
        v = man["environment"]["variant"]
        pp = z["people_pose"]
        draw_room(
            ax,
            z["floor_rects"],
            v["clutter"],
            z["route"],
            [(pp[:, i, 0], pp[:, i, 1]) for i in range(pp.shape[1])],
            v["start"],
            v["goal"],
        )
        ax.plot(
            z["odom_pose"][:, 0], z["odom_pose"][:, 1], color=driven_c, lw=2.2, zorder=5, label="driven path"
        )
        ax.plot(*z["odom_pose"][-1, :2], "o", color=driven_c, ms=9, mec=SURFACE, zorder=7, label="end")
        b = z["floor_bounds"]
        ax.set(xlim=(b[0] - 0.2, b[2] + 0.2), ylim=(b[1] - 0.2, b[3] + 0.2))
        ax.set_aspect("equal", adjustable="datalim")  # same box for both rooms
        t = man["teacher"]
        route_m = float(np.sum(np.hypot(*np.diff(z["route"], axis=0).T)))
        driven = float(np.sum(np.hypot(*np.diff(z["odom_pose"][:, :2], axis=0).T)))
        arrived = t["ended_by"] == "arrival"
        ax.set_title(
            f"{e}, seed {t['seed']:,}: {'arrival' if arrived else 'time limit'} at {t['end_t']:.1f} s",
            pad=8,
            fontsize=12.5,
            loc="left",
        )
        ax.text(
            0,
            -0.02,
            f"{v['family']}, {v['shape']} plan. Route {route_m:.1f} m, driven {driven:.1f} m,\n"
            f"progress along the route {z['progress'][-1]:.1f} m",
            transform=ax.transAxes,
            ha="left",
            va="top",
            size=11.5,
            color=INK_2,
        )
    handles, labels = fig.axes[0].get_legend_handles_labels()
    legend(fig, handles, labels, ncol=3)
    return save(fig, "smoke_two_rooms", out, w_pad=2.5)


# ---------------------------------------------------------------- 8. replication


def fig_replication(out: Path) -> list[Path]:
    gate = DERIVED / "E1_engine_gate"
    mc = load_yaml(gate / "e1-shiu-malecns-gate_d3e285ce48db36df" / "results.yaml")
    fw = load_yaml(gate / "e1-shiu-v783-brian2-predictions-full_20261010T040449" / "results.yaml")
    sets = []
    for name, n, k, bar, by in (
        (
            "Male CNS (PI decisions 8, 16)",
            mc["summary"]["predictions_scored"],
            mc["summary"]["reproduced"],
            mc["summary"]["gate_min"],
            mc["summary"]["reproduced_by_expect"],
        ),
        ("FlyWire v783", fw["predictions_run"], fw["reproduced"], fw["gate_min"], fw["reproduced_by_expect"]),
    ):
        d = by["directional"]
        sets.append(
            (
                name,
                bar,
                [
                    ("all scored predictions", k / n, f"{k} of {n}", INK_2, "white"),
                    (
                        "directional rows (up, down)",
                        d["fraction"],
                        f"{d['reproduced']} of {d['n']}",
                        "#2a78d6",
                        "white",
                    ),
                    (
                        "a silent engine would score",
                        by["none"]["n"] / n,
                        f"{by['none']['n']} of {n}: the 'none' rows",
                        "#c9cfca",
                        INK,
                    ),
                ],
            )
        )
    fig = page(
        6.4,
        "Both connectomes reproduce Shiu's predictions at their bar, carried by the 'none' rows",
        "Share of Shiu et al.'s activation and silencing predictions reproduced, against each dataset's bar. "
        f"The directional rows reach {sets[0][2][1][1]:.3f} (male CNS) "
        f"and {sets[1][2][1][1]:.3f} (FlyWire); a "
        "silent engine already scores the 'none' rows.",
        "PASS",
        "docs/decisions/wp1-shiu-malecns-gate.md, d1-note-draft.md · data/derived/E1_engine_gate/"
        "e1-shiu-malecns-gate_d3e285ce48db36df and e1-shiu-v783-brian2-predictions-full_20261010T040449",
    )
    gs = fig.add_gridspec(2, 1)
    for k, (name, bar, rows) in enumerate(sets):
        ax = fig.add_subplot(gs[k, 0])
        ys = np.arange(len(rows))[::-1]
        for y, (_, v, txt, col, ink) in zip(ys, rows, strict=True):
            ax.barh(y, v, height=0.66, color=col, zorder=3)
            ax.text(0.012, y, f"{v:.3f}   {txt}", va="center", size=12, color=ink, zorder=4, weight="bold")
        ax.set_yticks(ys, [r[0] for r in rows], fontsize=12.5)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(-0.55, len(rows) - 0.3)
        ax.axvline(bar, color=INK, lw=1.8, zorder=5)
        ax.text(bar + 0.008, len(rows) - 0.4, f"bar {bar:g}", ha="left", va="bottom", size=12, weight="bold")
        ax.set_title(name, pad=12, fontsize=13)
        ax.xaxis.grid(True, color=LINE_2)
        ax.set_axisbelow(True)
        ax.set_xlabel("share of predictions reproduced" if k == 1 else "")
    return save(fig, "replication", out, h_pad=2.5)


FIGS: dict[str, Callable[[Path], list[Path]]] = {
    "regime": fig_regime,
    "gates": fig_gates,
    "ladder": fig_ladder,
    "teacher_bar": fig_teacher_bar,
    "t1_room": fig_t1_room,
    "closed_loop_setaside": fig_closed_loop,
    "smoke_two_rooms": fig_smoke_two_rooms,
    "replication": fig_replication,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", choices=sorted(FIGS), help="draw only these figures")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    missing = []
    for name in args.only or FIGS:
        try:
            for p in FIGS[name](args.out):
                print(p)
        except MissingSource as exc:
            missing.append(f"{name}: missing {exc}")
    for m in missing:
        print(m, file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
