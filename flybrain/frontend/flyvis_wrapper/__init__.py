"""Pinned flyvis ensemble at its native step (docs/06 section 2.1).

``lattice`` and ``stimuli`` are pure numpy; ``model`` needs the ``frontend`` extra (flyvis 1.2.0) and the
unpacked ensemble under data/derived/flyvis/v1.2.0 (docs/decisions/wp1-flyvis-pin.md).
"""

from .lattice import LATTICE
from .pin import N_COLUMNS, NATIVE_DT_S

__all__ = ["LATTICE", "NATIVE_DT_S", "N_COLUMNS"]
