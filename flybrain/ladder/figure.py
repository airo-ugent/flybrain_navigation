"""Ladder figures: the changed share per rung against the 30% floor; CCDF checks of degrees and weights."""

from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from flybrain.viz.figures import new_figure  # Agg figure with the theme tag that save_figure reads
from flybrain.viz.style import MARKERS, Theme, theme_context

from .floor import FLOOR

# (rung, palette slot or None for ink, dash pattern); swap rungs dash over the connectome where they match
STYLE = {
    "identity": (None, "-"),
    "N5": (1, "-"),
    "N1": (0, (0, (5, 3))),
    "N4": (4, (0, (3, 2))),
    "N4s": (5, (0, (6, 2, 1, 2))),
    "N3c": (3, (0, (2, 2))),
    "N3t": (2, (0, (4, 1, 1, 1))),
    "N3s": (2, (0, (1.5, 2.5))),
    "N9": (6, "-"),
    "N9c": (6, (0, (1, 1))),
    "N2": (7, (0, (8, 3))),
}
LABEL = {r: r for r in STYLE} | {
    "identity": "connectome (identity)",
    "N3s": "N3s (= N3t, sides fixed)",
    "N9c": "N9 compressed",
}


def changed_share(floor: pd.DataFrame, *, theme: Theme = "light") -> Figure:
    """One point per instance and tie rule, the median as a bar, the 30% floor dashed (docs/04 E2)."""
    rungs = [r for r in STYLE if r in set(floor["rung"])]
    ties = sorted(floor["tie_rule"].unique())
    with theme_context(theme) as p:
        fig = new_figure(theme, 7.0, 4.4)
        ax = fig.subplots()
        verdicts = []
        for i, rung in enumerate(rungs):
            for k, tie in enumerate(ties):
                d = floor[(floor["rung"] == rung) & (floor["tie_rule"] == tie)]["changed_share"]
                x = i + (k - (len(ties) - 1) / 2) * 0.22
                label = tie if i == 0 else None
                ax.scatter(
                    np.full(len(d), x), d, s=26, marker=MARKERS[k], color=p.series[k], zorder=3, label=label
                )
                ax.hlines(d.median(), x - 0.09, x + 0.09, color=p.ink, lw=1.6, zorder=4)
            if rung != "identity":
                med = floor[floor["rung"] == rung].groupby("tie_rule")["changed_share"].median()
                ok = (med >= FLOOR).all()
                verdicts.append(
                    f"{rung} {'clears' if ok else 'below'} ({', '.join(f'{m:.2f}' for m in med)})"
                )
        ax.axhline(FLOOR, color=p.ink, lw=0.8, ls=(0, (4, 3)), zorder=2)
        ax.annotate(
            "floor 30%",
            (len(rungs) - 0.5, FLOOR),
            xytext=(0, 4),
            textcoords="offset points",
            ha="right",
            fontsize=8,
            color=p.ink_secondary,
        )
        ax.set_xticks(range(len(rungs)), [LABEL[r] for r in rungs])
        ax.set_xlim(-0.6, len(rungs) - 0.4)
        ax.set_ylim(0, max(1.0, float(floor["changed_share"].max()) * 1.1))
        ax.yaxis.set_major_formatter(lambda v, _pos: f"{v:.0%}")
        ax.set_ylabel("changed share of effective VPN-to-DN weight\n(L1 over the connectome's total)")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper right", title="tie rule (bar: median)", title_fontsize=8)
        n = floor[floor["rung"] != "identity"].groupby(["rung", "tie_rule"]).size().min()
        ax.set_title(
            f"Interpretability floor, pilot instances ({n} or more per rung and tie rule)\n"
            + textwrap.fill("; ".join(verdicts) + " (median per tie rule)", 80),
            fontsize=9,
        )
    return fig


def _ccdf(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CCDF of ``x`` at at most about 3000 ranks, dense in the tail."""
    xs = np.sort(np.asarray(x, dtype=float))
    n = len(xs)
    idx = np.unique(np.concatenate([np.linspace(0, n - 1, 1500), n - np.geomspace(1, n, 1500)]).astype(int))
    return xs[idx], 1.0 - idx / n


def ccdf_panels(
    panels: list[tuple[str, dict[str, np.ndarray]]], *, title: str, theme: Theme = "light"
) -> Figure:
    """Side-by-side log-log CCDFs, one line per rung (keys of each panel's dict)."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 4.2 * len(panels), 4.0)
        axes = fig.subplots(1, len(panels), squeeze=False)[0]
        for ax, (xlabel, series) in zip(axes, panels, strict=True):
            for rung, x in series.items():
                slot, dash = STYLE[rung]
                xs, ps = _ccdf(x[x > 0])
                ax.plot(
                    xs,
                    ps,
                    color=p.ink if slot is None else p.series[slot],
                    ls=dash,
                    lw=1.6,
                    label=LABEL[rung],
                )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(xlabel)
        axes[0].set_ylabel("share of values above (CCDF)")
        axes[0].legend(loc="lower left")
        fig.suptitle(textwrap.fill(title, 55 * len(panels)), fontsize=9, x=0.02, ha="left")
    return fig
