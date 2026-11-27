"""Cell-type vocabularies of the VPN interface: flyvis types, their male-cns names, VPN superclasses, targets.

Names follow the male-cns v1.0 annotation table (``type``, ``superclass``) as listed from the file, never
assumed (docs/05 section 7). The 65 flyvis types are those of the pinned member flow/0000/000
(docs/decisions/wp1-flyvis-pin.md; ``FlyvisFrontEnd.cell_types``); this module keeps them as constants so
that the anatomy side needs neither flyvis nor torch.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
import pandas as pd

# The 65 cell types of the pinned flyvis member, flyvis order (input, intermediate, output).
FLYVIS_CELL_TYPES: tuple[str, ...] = (
    *("R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"),
    *("L1", "L2", "L3", "L4", "L5", "Lawf1", "Lawf2", "Am", "C2", "C3", "CT1(Lo1)", "CT1(M10)"),
    *("Mi1", "Mi2", "Mi3", "Mi4", "Mi9", "Mi10", "Mi11", "Mi12", "Mi13", "Mi14", "Mi15"),
    *("T1", "T2", "T2a", "T3", "T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d"),
    *("Tm1", "Tm2", "Tm3", "Tm4", "Tm5Y", "Tm5a", "Tm5b", "Tm5c", "Tm9", "Tm16", "Tm20", "Tm28", "Tm30"),
    *("TmY3", "TmY4", "TmY5a", "TmY9", "TmY10", "TmY13", "TmY14", "TmY15", "TmY18"),
)

# male-cns v1.0 type -> flyvis type(s) where the names differ. A male-cns neuron of one of these types is
# represented by a flyvis cell (docs/05 section 2.5); the photoreceptor and CT1 entries map one male-cns
# type onto several flyvis types (R1 to R6 share one male-cns type; CT1 has two flyvis compartments).
MALECNS_TO_FLYVIS_RENAMED: dict[str, tuple[str, ...]] = {
    "R1-R6": ("R1", "R2", "R3", "R4", "R5", "R6"),
    "R7p": ("R7",),
    "R7y": ("R7",),
    "R7d": ("R7",),
    "R7_unclear": ("R7",),
    "R8p": ("R8",),
    "R8y": ("R8",),
    "R8d": ("R8",),
    "R8_unclear": ("R8",),
    "R7R8_unclear": ("R7", "R8"),
    "Am1": ("Am",),
    "CT1": ("CT1(Lo1)", "CT1(M10)"),
    "TmY9a": ("TmY9",),
    "TmY9b": ("TmY9",),
}
# Mi3, Mi11, Mi12 and Tm28 (FIB-25 era names) have no male-cns v1.0 type of that name and stay unmapped.

# Superclasses (male-cns v1.0 ``superclass`` values).
VPN_SUPERCLASSES: tuple[str, ...] = ("visual_projection", "visual_projection_tbc")
OPTIC_LOBE_SUPERCLASSES: tuple[str, ...] = ("ol_intrinsic", "ol_sensory")
DN_SUPERCLASSES: tuple[str, ...] = ("descending_neuron", "descending_neuron_tbc")

# Audit targets named by the plan (docs/04 E1 item 2, docs/05 section 2.5).
H3_TARGETS: tuple[str, ...] = ("LPLC1", "LC16", "LPLC2", "LC4")
EXTRA_TARGETS: tuple[str, ...] = ("LC10a",)

UNTYPED_OL = "<untyped optic-lobe>"
ADDED_UNIT_FAMILIES: tuple[str, ...] = ("LPi", "Li")  # docs/05 2.5: "at least LPi and Li"

_REGION_UNCLEAR = re.compile(r"^(LA|ME|LO|LOP|LpMe)_.*unclear$")
_PREFIX = re.compile(r"^[A-Za-z]+")


def malecns_flyvis_map(types: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """male-cns type -> flyvis type(s) for every name in ``types`` that maps (identical or renamed)."""
    fv = set(FLYVIS_CELL_TYPES)
    out: dict[str, tuple[str, ...]] = {}
    for t in types:
        if t in MALECNS_TO_FLYVIS_RENAMED:
            out[t] = MALECNS_TO_FLYVIS_RENAMED[t]
        elif t in fv:
            out[t] = (t,)
    return out


def is_flyvis_type(types: pd.Series) -> np.ndarray:
    """True where a male-cns type is represented by a flyvis cell type."""
    names = set(FLYVIS_CELL_TYPES) | set(MALECNS_TO_FLYVIS_RENAMED)
    return types.isin(names).to_numpy()


def type_family(t: str | None) -> str:
    """Family of an optic-lobe type: leading letters (``LPi12`` -> LPi, ``Li22`` -> Li, ``TmY10`` -> TmY).

    Region-only placeholders (``LO_unclear``, ``ME_LOP_unclear``) form the family ``unclear``.
    """
    if t is None or (isinstance(t, float) and np.isnan(t)) or t == UNTYPED_OL:
        return "untyped"
    if _REGION_UNCLEAR.match(t):
        return "unclear"
    m = _PREFIX.match(t)
    return m.group(0) if m else t


def classify_sources(neurons: pd.DataFrame) -> pd.Series:
    """Source class per neuron (index aligned with ``neurons``; columns ``type``, ``superclass``).

    flyvis: a type represented by a flyvis cell type (whatever its superclass; TmY14 is a
    ``visual_projection`` in male-cns but a flyvis output type). missing_ol: other neurons of an optic-lobe
    superclass (``ol_intrinsic``, ``ol_sensory``), typed or not. core: every other neuron of the set.
    Bodies outside the neuron set are "unknown" and never appear here.
    """
    fv = is_flyvis_type(neurons["type"])
    ol = neurons["superclass"].isin(OPTIC_LOBE_SUPERCLASSES).to_numpy()
    cls = np.where(fv, "flyvis", np.where(ol, "missing_ol", "core"))
    return pd.Series(cls, index=neurons.index, name="source_class")
