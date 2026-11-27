"""Graph descriptors of a core weight matrix (pre x post): path-length profile and Laplacian spectral gap
[@pex2026stability]. The raw spectral radius is flybrain.core.regime_check.spectral_radius."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh


def hops_from(w: sp.csr_matrix, sources: np.ndarray) -> np.ndarray:
    """Fewest synapses from any of ``sources`` (indices) to each neuron along w's edges; -1 if unreachable."""
    a = (w != 0).T.tocsr().astype(np.int8)  # post x pre: a @ frontier reaches the postsynaptic partners
    dist = np.full(w.shape[0], -1)
    frontier = np.zeros(w.shape[0], dtype=bool)
    frontier[sources] = True
    d = 0
    while frontier.any():
        dist[frontier] = d
        frontier = ((a @ frontier.astype(np.int8)) > 0) & (dist < 0)
        d += 1
    return dist


def path_length_profile(w: sp.csr_matrix, sources: np.ndarray, targets: np.ndarray) -> dict:
    """Count of ``targets`` per fewest-synapse distance from ``sources``, the unreachable count, the mean."""
    h = hops_from(w, sources)[targets]
    ok = h >= 0
    return {
        "counts": np.bincount(h[ok]).tolist(),
        "unreachable": int((~ok).sum()),
        "mean": float(h[ok].mean()) if ok.any() else float("nan"),
    }


def spectral_gap(w: sp.csr_matrix) -> dict:
    """Second-smallest eigenvalue of the normalised Laplacian of |w| + |w|' on its largest connected
    component (synapse counts as weights), and that component's size."""
    a = abs(w)
    a = (a + a.T).tocsr()
    _, label = connected_components(a, directed=False)
    keep = label == np.bincount(label).argmax()
    a = a[keep][:, keep]
    s = sp.diags(1.0 / np.sqrt(np.asarray(a.sum(1)).ravel()))
    top = eigsh(s @ a @ s, k=2, which="LA", return_eigenvectors=False, tol=1e-8)
    return {"gap": float(1.0 - np.sort(top)[0]), "component": int(keep.sum())}
