"""Open-loop pilot figures (light and dark through flybrain.viz.figures.save_themed)."""

from __future__ import annotations

import numpy as np

from flybrain.teacher.run_labels import OUTPUTS
from flybrain.viz.figures import new_figure
from flybrain.viz.style import MARKERS, theme_context

FLOOR = -0.5  # I below this is drawn on the floor with its value
I_LABEL = "information retained I (unclipped R² on e⊥, mean of v_x and ω)"


def information(
    info: dict,
    conditions: list[str],
    note: str,
    ylabel: str = I_LABEL,
    title: str = "E3 open-loop pilot per substrate and condition",
    legend: str = "condition (refit)",
    *,
    theme: str,
):
    """I (or ``ylabel``) per substrate and condition; the connectome marked; ``note`` under ``title``."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 10.0, 5.0)
        ax = fig.subplots()
        names = list(info)
        for j, c in enumerate(conditions):
            x = np.arange(len(names)) + (j - 0.5 * (len(conditions) - 1)) * min(0.25, 0.8 / len(conditions))
            y = np.array([info[n][c] for n in names])
            ax.plot(x, np.maximum(y, FLOOR), ls="none", marker=MARKERS[j], ms=7, color=p.series[j], label=c)
            for xi, yi in zip(x[y < FLOOR], y[y < FLOOR], strict=True):  # off scale: drawn on the floor
                ax.annotate(f"{yi:.2g}", (xi, FLOOR), (0, 8 + 11 * j), textcoords="offset points",
                            ha="center", fontsize=7, color=p.ink_secondary)  # fmt: skip
        k = names.index("connectome")
        ax.axvspan(k - 0.45, k + 0.45, color=p.surface_alt, zorder=0)
        ax.text(k, 0.99, "connectome", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8,
                color=p.ink)  # fmt: skip
        ax.axhline(0.0, color=p.baseline, lw=0.8)
        vals = [v for d in info.values() for v in d.values()]
        ax.set_ylim(max(FLOOR, min(0.0, min(vals))) - 0.05, max(0.1, max(vals) + 0.05))
        ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=8, title=legend, title_fontsize=8, loc="best")
        ax.set_title(f"{title}\n{note}", fontsize=9, color=p.ink)
    return fig


def prediction(t, y, u_goal, pred_cmd, ep, pred_ep, note: str, *, theme: str):
    """Teacher command against u_goal and u_goal + W'x (top); e⊥ against W'x (bottom); outer-fold preds."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 12.0, 7.0)
        axs = fig.subplots(2, 2, sharex=True)
        for j, (n, unit) in enumerate(zip(OUTPUTS, ("m/s", "rad/s"), strict=True)):
            a = axs[0, j]
            a.plot(t, y[:, j], color=p.series[0], lw=2, label="teacher y")
            a.plot(t, u_goal[:, j], color=p.series[1], lw=1.2, ls="--", label="u_goal = y_free + ĝ")
            a.plot(t, pred_cmd[:, j], color=p.series[2], lw=1.2, label="u_goal + W'x (connectome)")
            a.set_title(f"command {n} ({unit})", fontsize=9, color=p.ink)
            a = axs[1, j]
            a.plot(t, ep[:, j], color=p.series[0], lw=2, label="e⊥ = y − u_goal")
            a.plot(t, pred_ep[:, j], color=p.series[2], lw=1.2, label="W'x (outer folds)")
            a.set_title(f"e⊥ {n} ({unit})", fontsize=9, color=p.ink)
            a.set_xlabel("robot time (s)")
        axs[0, 0].legend(frameon=False, fontsize=7)
        axs[1, 0].legend(frameon=False, fontsize=7)
        fig.suptitle(note, fontsize=10, color=p.ink)
    return fig


def column_maps(az, el, panels: list, note: str, *, theme: str):
    """T4 camera loss: one frame's adapted columns of both eyes in azimuth and elevation per condition;
    ``panels`` = [(title, values (2, 721), covered (2, 721))], uncovered (grey) columns marked."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 13.0, 6.0)
        axs = fig.subplots(2, (len(panels) + 1) // 2, sharex=True, sharey=True).ravel()
        for ax, (title, v, cov) in zip(axs, panels, strict=False):
            ax.scatter(az[cov], el[cov], c=v[cov], s=5, cmap="gray", vmin=0.0, vmax=1.0, linewidths=0)
            ax.scatter(az[~cov], el[~cov], s=3, color=p.series[1], linewidths=0, label="grey (no camera)")
            ax.set_title(f"{title}: {int(cov.sum())} of {cov.size} covered", fontsize=8, color=p.ink)
            ax.set_xlim(185, -185)
        for ax in axs[len(panels) :]:
            ax.set_visible(False)
        axs[0].legend(frameon=False, fontsize=7, loc="lower left", markerscale=3)
        fig.supxlabel("azimuth (deg, left positive)", fontsize=8)
        fig.supylabel("elevation (deg)", fontsize=8)
        fig.suptitle(note, fontsize=9, color=p.ink)
    return fig


def traces(t, rows: list, note: str, *, theme: str):
    """Nominal beside degraded over time; ``rows`` = [(title, ylabel, [(label, y)], shaded mask or None)]."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 12.0, 2.4 * len(rows) + 0.8)
        axs = np.atleast_1d(fig.subplots(len(rows), 1, sharex=True))
        for ax, (title, ylabel, lines, shade) in zip(axs, rows, strict=True):
            for j, (label, y) in enumerate(lines):
                ax.plot(t, y, color=p.series[j], lw=1.6 if j == 0 else 1.0, ls="-" if j == 0 else "--",
                        label=label)  # fmt: skip
            if shade is not None and shade.any():
                ax.fill_between(t, 0, 1, where=shade, transform=ax.get_xaxis_transform(), color=p.baseline,
                                alpha=0.6, step="mid", lw=0, label="lost (held)")  # fmt: skip
            ax.set_title(title, fontsize=8, color=p.ink)
            ax.set_ylabel(ylabel, fontsize=8)
            ax.legend(frameon=False, fontsize=7, loc="upper right")
        axs[-1].set_xlabel("robot time (s)")
        fig.suptitle(note, fontsize=9, color=p.ink)
    return fig


def frames(panels: list, note: str, *, theme: str):
    """Camera frames side by side; ``panels`` = [(title, uint8 RGB image)]."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 4.0 * len(panels), 3.2)
        for ax, (title, im) in zip(np.atleast_1d(fig.subplots(1, len(panels))), panels, strict=True):
            ax.imshow(im)
            ax.set_axis_off()
            ax.set_title(title, fontsize=8, color=p.ink)
        fig.suptitle(note, fontsize=9, color=p.ink)
    return fig
