"""The interpretability floor (docs/04 E2): effective VPN-to-DN weight and the changed share.

The effective weight of a VPN-DN pair sums, over paths of at most three synapses through core neurons,
the products of in-strength-normalised absolute weights (each edge's |w| over the postsynaptic neuron's
total |w| from all its inputs). It is computed from the DN columns backwards, so nothing larger than
(core neurons x DNs) is ever dense. A rung clears the floor when the median changed share over its
instances is at least 30%; below it the rung is "too close to the connectome to test".
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .rewire import Instance
from .source import Source

FLOOR = 0.30


def effective_weight(src: Source, inst: Instance) -> np.ndarray:
    """(VPN x DN) effective weight of the instance, rows and columns in neuron-index order.

    The core matrix is the fixed core edges plus the instance's edges, or for compressed N9 its dense
    block means, kept factored as (pre groups) x (block means) x (post groups) and never expanded."""
    nb = src.neurons
    core = nb["core"].to_numpy()
    local = np.cumsum(core) - 1
    nc = int(core.sum())
    fixed = ~src.rewirable
    grouped = inst.groups is not None
    pre, post, w = src.pre[fixed], src.post[fixed], src.count[fixed].astype(float)
    if not grouped:
        pre = np.concatenate([pre, inst.pre])
        post = np.concatenate([post, inst.post])
        w = np.concatenate([w, np.abs(inst.weight)])
    w_in = np.bincount(post, weights=w, minlength=src.n)
    keep = core[pre] & core[post]
    f = sp.csr_matrix((w[keep], (local[pre[keep]], local[post[keep]])), shape=(nc, nc))
    if grouped:  # core neuron -> pre group (e_p), block means (m), post group -> core neuron (e_q)
        gp, gq = inst.groups[core, 0], inst.groups[core, 1]
        e_p = sp.csr_matrix((np.ones(nc), (np.arange(nc), gp)), shape=(nc, gp.max() + 1))
        on = gq >= 0
        e_q = sp.csr_matrix((np.ones(int(on.sum())), (np.flatnonzero(on), gq[on])), shape=(nc, gq.max() + 1))
        m = sp.csr_matrix((np.abs(inst.weight), (inst.pre, inst.post)), shape=(e_p.shape[1], e_q.shape[1]))
        w_in[core] += e_q @ (m.T @ np.asarray(e_p.sum(axis=0)).ravel())
    d_inv = np.divide(1.0, w_in[core], out=np.zeros(nc), where=w_in[core] > 0)

    def mul(x, rows=slice(None)):
        """(A @ x)[rows] for A the in-strength-normalised core matrix."""
        y = sp.diags(d_inv) @ x if sp.issparse(x) else x * d_inv[:, None]
        out = f[rows] @ y
        return out + e_p[rows] @ (m @ (e_q.T @ y)) if grouped else out

    v = local[nb["vpn"].to_numpy()]
    d = local[nb["dn"].to_numpy()]
    c1 = mul(sp.csr_matrix((np.ones(len(d)), (d, np.arange(len(d)))), shape=(nc, len(d))))
    c1 = c1.toarray() if sp.issparse(c1) else np.asarray(c1)
    return c1[v] + mul(c1 + mul(c1), v)


def changed_share(ref: np.ndarray, x: np.ndarray) -> float:
    """L1 distance between two effective-weight matrices over the reference's total."""
    return float(np.abs(x - ref).sum() / ref.sum())
