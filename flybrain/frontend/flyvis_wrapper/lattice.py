"""The flyvis hexagonal lattice: 721 columns at extent 15, in flyvis order (docs/06 section 2.1).

Pure numpy, no flyvis import. Column order is flyvis ``get_hex_coords(15)`` (u outer, v inner), which is
the order of every 721-column cell type and of the photoreceptor input. Planar positions follow flyvis
``hex_to_pixel`` (default mode, used by its plots), rescaled so neighbouring columns are 1 apart:
x = 1.5 v / sqrt(3), y = -(u + v / 2). Angles are in degrees at 5.8 deg per column.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pin import EXTENT, INTER_COLUMN_DEG, N_COLUMNS


def hex_coords(extent: int = EXTENT) -> tuple[np.ndarray, np.ndarray]:
    """Axial (u, v) of a regular hexagon of radius ``extent``, in flyvis order."""
    u, v = [], []
    for q in range(-extent, extent + 1):
        for r in range(max(-extent, -extent - q), min(extent, extent - q) + 1):
            u.append(q)
            v.append(r)
    return np.asarray(u, dtype=np.int64), np.asarray(v, dtype=np.int64)


@dataclass(frozen=True)
class HexLattice:
    """Column coordinates of the front-end lattice."""

    u: np.ndarray
    v: np.ndarray

    @property
    def n_columns(self) -> int:
        return len(self.u)

    @property
    def xy(self) -> np.ndarray:
        """(n, 2) planar positions in column spacings; neighbours are exactly 1 apart."""
        x = 1.5 * self.v / np.sqrt(3.0)
        y = -(self.u + self.v / 2.0)
        return np.stack([x, y], axis=1).astype(np.float64)

    @property
    def xy_deg(self) -> np.ndarray:
        """(n, 2) positions in degrees of visual angle (small-angle, 5.8 deg per column)."""
        return self.xy * INTER_COLUMN_DEG

    @property
    def central_index(self) -> int:
        return int(np.flatnonzero((self.u == 0) & (self.v == 0))[0])

    @property
    def radius(self) -> np.ndarray:
        """Hex distance of each column from the centre (0 to extent)."""
        return np.maximum.reduce([np.abs(self.u), np.abs(self.v), np.abs(self.u + self.v)])

    def index_of(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Lattice index of each (u, v); raises if a pair is not on the lattice."""
        lookup = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(self.u, self.v, strict=True))}
        try:
            return np.asarray([lookup[(int(a), int(b))] for a, b in zip(u, v, strict=True)], dtype=np.int64)
        except KeyError as err:
            raise ValueError(f"coordinate {err.args[0]} is not on the lattice") from None


LATTICE = HexLattice(*hex_coords())
assert LATTICE.n_columns == N_COLUMNS
