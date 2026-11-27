"""Audit figures: input synapses per VPN type by source class (flybrain.viz style, light and dark)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from flybrain.viz.figures import new_figure  # shared Agg figure with the theme tag that save_figure reads
from flybrain.viz.style import Theme, theme_context

# (column, legend label, palette slot or None for muted, hatch)
SEGMENTS: tuple[tuple[str, str, int | None, str], ...] = (
    ("flyvis", "flyvis types", 0, ""),
    ("missing_added", "missing optic-lobe: LPi and Li", 1, ""),
    ("missing_other", "missing optic-lobe: other types", 1, "////"),
    ("core", "core (central and other VPNs)", 2, ""),
    ("unknown", "unknown (fragments, unclassified bodies)", None, ""),
)


def _segments(by_type: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(index=by_type["type"].to_numpy())
    den = by_type["input_syn"].clip(lower=1).to_numpy()
    d["flyvis"] = by_type["flyvis"].to_numpy() / den
    d["missing_added"] = (by_type["missing_LPi"] + by_type["missing_Li"]).to_numpy() / den
    d["missing_other"] = by_type["missing_other"].to_numpy() / den
    d["core"] = by_type["core"].to_numpy() / den
    d["unknown"] = by_type["unknown"].to_numpy() / den
    return d


def _label(row: pd.Series) -> str:
    tags = []
    if row["h3_target"]:
        tags.append("H3")
    if row["extra_target"]:
        tags.append("named")
    if row["dn_projecting"]:
        tags.append("DN")
    return f"{row['type']} ({'/'.join(tags)})" if tags else str(row["type"])


def audit_stacked_bar(
    by_type: pd.DataFrame,
    *,
    title: str | None = None,
    source: str = "male-cns v1.0, all partners at minconf 0.5",
    theme: Theme = "light",
) -> Figure:
    """Horizontal stacked bar per VPN type: share of input synapses per source class, sorted by flyvis share.

    ``by_type`` is the audit table of :func:`flybrain.frontend.vpn_interface.build.audit`, already restricted
    to the rows to draw. A dashed line marks 50% (docs/05 2.5: papers list types under 50% covered).
    """
    df = by_type.sort_values("share_flyvis", ascending=False, kind="stable").reset_index(drop=True)
    seg = _segments(df)
    n = len(df)
    y = np.arange(n)
    with theme_context(theme) as p:
        fig = new_figure(theme, 8.0, 1.6 + 0.17 * n)
        ax = fig.subplots()
        left = np.zeros(n)
        handles = []
        for col, label, slot, hatch in SEGMENTS:
            color = p.muted if slot is None else p.series[slot]
            v = seg[col].to_numpy()
            ax.barh(
                y,
                v,
                left=left,
                height=0.78,
                color=color,
                edgecolor=p.surface,
                linewidth=0.6,
                hatch=hatch or None,
                zorder=2,
            )
            handles.append(Patch(facecolor=color, edgecolor=p.surface, hatch=hatch or None, label=label))
            left += v
        ax.axvline(0.5, color=p.ink_secondary, lw=0.8, ls=(0, (4, 3)), zorder=3)
        ax.set_yticks(y, [_label(r) for _, r in df.iterrows()], fontsize=7 if n > 40 else 8.5)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(n - 0.5, -0.6)
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 6), [f"{int(100 * t)}%" for t in np.linspace(0, 1, 6)])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"share of input synapses ({source})")
        fig.legend(handles=handles, loc="outside lower center", ncol=3)
        tot = df[["input_syn", "flyvis", "missing_ol", "core", "unknown"]].sum()
        sh = {k: tot[k] / max(tot["input_syn"], 1) for k in ("flyvis", "missing_ol", "core", "unknown")}
        under = int((df["share_flyvis"] < 0.5).sum())
        head = title or "VPN-input audit"
        ax.set_title(
            f"{head}: {n} types, {int(tot['input_syn']):,} input synapses\n"
            f"flyvis {sh['flyvis']:.0%}, missing optic-lobe {sh['missing_ol']:.0%}, core {sh['core']:.0%}, "
            f"unknown {sh['unknown']:.0%}\n{under} of {n} types under 50% flyvis input (dashed line); "
            "tags: H3 target, named (LC10a), DN (DN-projecting)",
            fontsize=9,
        )
    return fig


def missing_types_bar(missing: pd.DataFrame, *, theme: Theme = "light") -> Figure:
    """The top 30 optic-lobe types flyvis lacks, ranked by their share of the audited VPN types' input."""
    df = missing[missing["syn_audited"] > 0].head(30).reset_index(drop=True)
    n = len(df)
    y = np.arange(n)
    with theme_context(theme) as p:
        fig = new_figure(theme, 7.0, 1.4 + 0.22 * max(n, 1))
        ax = fig.subplots()
        added = df["family"].isin(("LPi", "Li")).to_numpy()
        for yi, v, a in zip(y, df["share_audited_input"], added, strict=True):
            hatch = None if a else "////"
            ax.barh(yi, v, height=0.7, color=p.series[1], edgecolor=p.surface, lw=0.6, hatch=hatch, zorder=2)
            ax.annotate(
                f"{v:.2%}",
                (v, yi),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.5,
                color=p.ink_secondary,
            )
        labels = [f"{r['rank']}. {r['type']}  ({r['top_audited_targets']})" for _, r in df.iterrows()]
        ax.set_yticks(y, labels, fontsize=7.5)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(n - 0.5, -0.6)
        ax.grid(axis="y", visible=False)
        xmax = float(df["share_audited_input"].max()) if n else 1.0
        ax.set_xlim(0, xmax * 1.25)
        ax.xaxis.set_major_formatter(lambda v, _pos: f"{v:.1%}")
        ax.set_xlabel("share of all input synapses of the audited VPN types")
        ax.legend(
            handles=[
                Patch(facecolor=p.series[1], edgecolor=p.surface, label="LPi or Li family"),
                Patch(facecolor=p.series[1], edgecolor=p.surface, hatch="////", label="other missing type"),
            ],
            loc="lower right",
        )
        ax.set_title(
            f"Optic-lobe types flyvis lacks: top {n} by share\nof the audited VPN types' input "
            "(in brackets: main audited targets)",
            fontsize=9,
        )
    return fig
