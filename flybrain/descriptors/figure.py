"""Descriptor figures: values per rung with the connectome as a line, memory curves, IPC by degree."""

from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from flybrain.ladder.figure import LABEL, STYLE
from flybrain.viz.figures import new_figure
from flybrain.viz.style import MARKERS, Theme, theme_context


def _color(p, rung: str) -> str:
    slot = STYLE[rung][0]
    return p.ink if slot is None else p.series[slot]


def per_rung(table: pd.DataFrame, columns: dict[str, str], *, title: str, theme: Theme = "light") -> Figure:
    """One panel per descriptor column: a point per instance by rung, the identity rows as a dashed line."""
    rungs = [r for r in STYLE if r in set(table["rung"]) and r != "identity"]
    ncol = 4
    nrow = -(-len(columns) // ncol)
    with theme_context(theme) as p:
        fig = new_figure(theme, 3.0 * ncol, 2.6 * nrow + 0.6)
        axes = fig.subplots(nrow, ncol, squeeze=False).ravel()
        for ax, (col, label) in zip(axes, columns.items(), strict=False):
            for i, rung in enumerate(rungs):
                v = table.loc[table["rung"] == rung, col].astype(float)
                ax.scatter(
                    np.full(len(v), i), v, s=26, marker=MARKERS[i % 8], color=_color(p, rung), zorder=3
                )
            for v in table.loc[table["rung"] == "identity", col].astype(float):
                ax.axhline(v, color=p.ink, lw=1.2, ls=(0, (5, 3)), zorder=2)
            ax.set_xticks(range(len(rungs)), rungs)
            ax.set_xlim(-0.6, len(rungs) - 0.4)
            ax.set_title(label, fontsize=9)
            ax.grid(axis="x", visible=False)
        for ax in axes[len(columns) :]:
            ax.set_visible(False)
        fig.suptitle(
            textwrap.fill(title, 150) + "\ndashed: connectome (identity instance)",
            fontsize=9,
            x=0.01,
            ha="left",
        )
    return fig


def memory_curves(
    curves: list[tuple[str, np.ndarray, np.ndarray]], *, title: str, theme: Theme = "light"
) -> Figure:
    """Held-out capacity per input delay, one line per instance (rung, delays in ms, capacities)."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 7.0, 4.2)
        ax = fig.subplots()
        seen = set()
        for rung, delay_ms, c in sorted(curves, key=lambda r: r[0] == "identity"):
            ax.plot(
                delay_ms,
                c,
                color=_color(p, rung),
                ls=STYLE[rung][1],
                lw=2.2 if rung == "identity" else 1.2,
                label=None if rung in seen else LABEL[rung],
                zorder=4 if rung == "identity" else 3,
            )
            seen.add(rung)
        ax.axvline(0, color=p.muted, lw=0.8)
        ax.set_xlabel("input delay (ms; negative: future input, capacity 0 by causality)")
        ax.set_ylabel("capacity (held-out R², clipped at 0)")
        ax.legend(loc="upper right")
        ax.set_title(title, fontsize=9)
    return fig


def ipc_by_degree(results: list[tuple[str, str, dict]], *, title: str, theme: Theme = "light") -> Figure:
    """Stacked capacity per degree for each instance (rung, name, ``capacity.ipc`` result), total on top,
    the rank of the states under the name (the capacity's upper bound, off this scale)."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 7.0, 4.2)
        ax = fig.subplots()
        degrees = sorted({d for _, _, r in results for d in r["by_degree"]})
        for i, (_, _, r) in enumerate(results):
            bottom = 0.0
            for d in degrees:
                v = r["by_degree"].get(d, 0.0)
                ax.bar(
                    i,
                    v,
                    bottom=bottom,
                    color=p.series[(d - 1) % 8],
                    width=0.6,
                    label=f"degree {d}" if i == 0 else None,
                )
                bottom += v
            capped = r["by_degree"][max(r["by_degree"])] > 0  # stopped at the degree cap: a lower bound
            ax.text(i, bottom, f"{'≥ ' if capped else ''}{bottom:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(results)), [f"{n}\nrank {r['rank']}" for _, n, r in results])
        ax.set_ylabel("capacity (sum over targets)")
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=9)
    return fig
