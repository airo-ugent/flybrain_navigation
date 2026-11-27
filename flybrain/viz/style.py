"""One visual system for every flybrain figure: palette, ink, marks, light and dark variants.

The palette is the validated reference instance of the chart-design method (categorical slots in fixed
order, never cycled; the status colour reserved for failures; text always in ink, never in a series
colour). Slots 1 to 3 pass the colour-vision checks on all pairs in both themes (scatter-safe), so any
figure with more than three coloured series also carries a second encoding (marker shape or a direct
label). Light slot 3 (aqua) is under 3:1 on the light surface: wherever it is used, a legend and direct
labels carry identity.

Each figure is built twice, once per theme, from the same data (``save_themed``); the dark variant is its
own set of steps validated against the dark surface, not an inverted image.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import matplotlib

Theme = Literal["light", "dark"]
THEMES: tuple[Theme, ...] = ("light", "dark")


@dataclass(frozen=True)
class Palette:
    surface: str
    surface_alt: str  # one step off the surface: group bands, tolerance bands
    ink: str  # primary text, reference lines
    ink_secondary: str
    muted: str  # axis labels, ticks, inactive points
    grid: str
    baseline: str
    series: tuple[str, ...]  # categorical slots, fixed order
    critical: str


LIGHT = Palette(
    surface="#fcfcfb",
    surface_alt="#f0efec",
    ink="#0b0b0b",
    ink_secondary="#52514e",
    muted="#898781",
    grid="#e1e0d9",
    baseline="#c3c2b7",
    series=("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"),
    critical="#d03b3b",
)

DARK = Palette(
    surface="#1a1a19",
    surface_alt="#262624",
    ink="#ffffff",
    ink_secondary="#c3c2b7",
    muted="#898781",
    grid="#2c2c2a",
    baseline="#383835",
    series=("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"),
    critical="#d03b3b",
)

# Marker shapes in slot order: the second encoding for series identity (never colour alone).
MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")

LINE_W = 2.0  # data lines
HAIR_W = 0.8  # grid, axes, reference lines
MARKER_SIZE = 6.0  # points (>= 8 px at dpi 150)
# DejaVu Sans ships with matplotlib, so PNGs render the same on every machine (and no font warnings).
FONT_FAMILY = ["DejaVu Sans"]


def palette(theme: Theme = "light") -> Palette:
    if theme == "light":
        return LIGHT
    if theme == "dark":
        return DARK
    raise ValueError(f"theme must be 'light' or 'dark', got {theme!r}")


def series_color(slot: int, theme: Theme = "light") -> str:
    """Colour of categorical slot ``slot`` (0-based). A ninth series is an error, never a generated hue."""
    p = palette(theme)
    if not 0 <= slot < len(p.series):
        raise ValueError(f"only {len(p.series)} categorical slots; fold extra series into 'other' or facet")
    return p.series[slot]


def rc_params(theme: Theme = "light") -> dict[str, object]:
    p = palette(theme)
    return {
        "figure.facecolor": p.surface,
        "figure.edgecolor": p.surface,
        "savefig.facecolor": p.surface,
        "savefig.edgecolor": p.surface,
        "axes.facecolor": p.surface,
        "axes.edgecolor": p.baseline,
        "axes.linewidth": HAIR_W,
        "axes.labelcolor": p.ink_secondary,
        "axes.titlecolor": p.ink,
        "axes.titlesize": 10.5,
        "axes.titleweight": "regular",
        "axes.titlelocation": "left",
        "axes.titlepad": 8.0,
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": matplotlib.cycler(color=list(p.series)),
        "grid.color": p.grid,
        "grid.linewidth": HAIR_W,
        "grid.linestyle": "-",
        "xtick.color": p.muted,
        "ytick.color": p.muted,
        "xtick.labelcolor": p.ink_secondary,
        "ytick.labelcolor": p.ink_secondary,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.major.width": HAIR_W,
        "ytick.major.width": HAIR_W,
        "xtick.minor.width": HAIR_W * 0.75,
        "ytick.minor.width": HAIR_W * 0.75,
        "text.color": p.ink,
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
        "font.size": 9.0,
        "lines.linewidth": LINE_W,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.markersize": MARKER_SIZE,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "legend.labelcolor": p.ink_secondary,
        "patch.linewidth": 0.0,
        "svg.fonttype": "none",
        "figure.dpi": 100,
        "savefig.dpi": 150,
        # pinned because importing flyvis loads its matplotlibrc (savefig.bbox tight) process-wide
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.1,
    }


@contextmanager
def theme_context(theme: Theme = "light") -> Iterator[Palette]:
    """Apply the theme's rcParams while a figure is built; yields the palette."""
    with matplotlib.rc_context(rc_params(theme)):
        yield palette(theme)
