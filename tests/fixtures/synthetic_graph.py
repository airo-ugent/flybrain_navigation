"""Seeded synthetic LIF graph for engine parity tests (docs/06 section 5, unit and parity tier).

A few hundred neurons with Dale's law per presynaptic neuron and signed synapse counts, in the units of
the Shiu weight rule (``count x sign``; the engines apply ``w_syn``). A block of input neurons receives
Poisson drive (as Shiu's stimulated neurons do) and projects into a sparse recurrent excitatory and
inhibitory population, which settles at moderate, heterogeneous rates. No real connectome data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

SEED = 20261007
N_NEURONS, N_INPUT = 300, 30
FRAC_INHIBITORY = 0.25
P_INPUT, MEAN_COUNT_INPUT = 0.12, 8.0  # connection probability and mean synapse count from inputs
P_RECURRENT, MEAN_COUNT_RECURRENT = 0.06, 6.0


@dataclass(frozen=True)
class SyntheticGraph:
    weights: sp.csr_matrix  # pre x post, signed synapse counts
    input_idx: np.ndarray  # neurons that receive Poisson drive

    @property
    def n_neurons(self) -> int:
        return int(self.weights.shape[0])

    def poisson_rates(self, rate_hz: float) -> np.ndarray:
        r = np.zeros(self.n_neurons)
        r[self.input_idx] = rate_hz
        return r


def make_synthetic_graph() -> SyntheticGraph:
    """Build the fixture; every call gives the same matrix."""
    rng = np.random.default_rng(SEED)
    n = N_NEURONS
    sign = np.ones(n, dtype=np.int64)
    rest = np.arange(N_INPUT, n)
    sign[rng.choice(rest, size=round(FRAC_INHIBITORY * rest.size), replace=False)] = -1

    rows, cols, vals = [], [], []
    for pre in range(n):
        if pre < N_INPUT:
            p_conn, mean_count = P_INPUT, MEAN_COUNT_INPUT
        else:
            p_conn, mean_count = P_RECURRENT, MEAN_COUNT_RECURRENT
        post = rest[rng.random(rest.size) < p_conn]
        post = post[post != pre]
        counts = rng.geometric(1.0 / mean_count, size=post.size)
        rows.append(np.full(post.size, pre))
        cols.append(post)
        vals.append(sign[pre] * counts)
    w = sp.csr_matrix(
        (np.concatenate(vals).astype(np.float64), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )
    w.sort_indices()
    return SyntheticGraph(weights=w, input_idx=np.arange(N_INPUT))
