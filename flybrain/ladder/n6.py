"""N6, no core (docs/04 section 1.6): every filtered VPN front-end current I_k reduced to N_DN dimensions
by one fixed, seeded random projection. Here the matrix: Gaussian entries with variance 1/n_in [design],
rows in the input map's VPN order (times four, kernel by kernel, for the four-kernel variant), columns in
DN-pool order; and a block's stored state for the closed-loop bundle (``features``). The filtering belongs
to the readout (features.n6_vector; online, features.n6_step in sim/tasks/controller.NoCore).
"""

from __future__ import annotations

import zlib

import numpy as np


def projection(n_in: int, n_dn: int, seed: int = 0) -> np.ndarray:
    """(n_in, n_dn) projection: features = filtered currents @ projection."""
    rng = np.random.default_rng([seed, zlib.crc32(b"N6")])
    return rng.standard_normal((n_in, n_dn)) / np.sqrt(n_in)


def features(held: np.ndarray, n_dn: int, seed: int) -> np.ndarray:
    """N6's stored state of one scene block (rows, T, n_dn) from its held currents (rows, T, n_vpn): each
    row filtered (readout.features.n6_vector) and projected. Saved as ``features`` with its ``seed`` under
    <pilot>/states_n6/N6-s<seed>/<episode>.npz, the file contract of the pilot's core states."""
    from flybrain.readout.features import n6_vector

    proj = projection(held.shape[-1], n_dn, seed)
    return np.stack([n6_vector(row) @ proj for row in held])
