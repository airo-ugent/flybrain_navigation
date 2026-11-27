"""VPN receptive-field bins (N3s): NOT BUILT YET. A stub that names what is missing.

docs/05 section 2.5 and docs/06 section 2.1: a VPN neuron's receptive-field centre is the
synapse-weighted mean direction v_c of its interface synapses from columnar front-end neurons, in the eye
supplying most of them, binned per eye into 6 azimuth x 3 elevation bins [design]. Building it needs
two things this sprint does not have (docs/decisions/wp1-vpn-input-audit.md, "Receptive-field bins"):

1. A column per presynaptic synapse. male-cns v1.0 annotates a column (``assignedOlHex1``,
   ``assignedOlHex2``) for only some columnar types (L1, L2, L3 (half), L5, Mi1, Mi4, Mi9, T1, Tm1, Tm2,
   Tm9, Tm20, C2 (half), C3, Tm4 (half)); T4, T5, Tm3, TmY and the other multi-columnar inputs of LPLC2,
   LC4, LPLC1 and LC16 carry none, so their synapses need positions: the syn-points table (not fetched;
   docs/06 section 4.1 excluded it) or the presynaptic coordinates in the syn-partners table, mapped to
   columns through a medulla, lobula and lobula plate column volume.
2. A direction per column: the male-cns hex coordinates mapped onto the eye map of Zhao et al.
   (``reiserlab/eyemap_T4``, GPL-3.0), regenerated at run time and never committed (docs/06 principle 3).

Until both exist, :func:`receptive_field_bins` raises; nothing downstream may substitute a guess.
"""

from __future__ import annotations

MISSING = (
    "VPN receptive-field bins are not built: they need per-synapse columns for multi-columnar inputs "
    "(T4, T5, Tm3, TmY: no assignedOlHex in male-cns v1.0; syn-points or syn-partners coordinates plus a "
    "column volume) and the run-time column-direction map from the GPL eye map. See "
    "docs/decisions/wp1-vpn-input-audit.md."
)


class ReceptiveFieldBinsNotBuilt(NotImplementedError):
    """Raised by the stub until the per-synapse column map and the eye-map directions exist."""


def receptive_field_bins(*_args, **_kwargs):
    """Stub: VPN neuron -> (eye, azimuth bin, elevation bin). Raises :class:`ReceptiveFieldBinsNotBuilt`."""
    raise ReceptiveFieldBinsNotBuilt(MISSING)
