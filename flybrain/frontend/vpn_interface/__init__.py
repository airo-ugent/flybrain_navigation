"""Every edge onto a VPN; VPN receptive-field bins; frozen and hashed (docs/06 section 2.1, docs/05 2.5).

- ``types``: flyvis cell types and their male-cns names, VPN and DN superclasses, audit targets.
- ``build``: VPN set with the DN-projecting subset, the frozen interface edge set, the VPN-input audit.
- ``flywire``: the same build on FlyWire v783 with the mapping table (N7).
- ``figure``: audit figures (stacked bars per VPN type, missing optic-lobe types).
- ``rf_bins``: receptive-field bins, a stub until the column map exists (raises).
- ``run``: command line (``python -I -m flybrain.frontend.vpn_interface.run``).

Per-neuropil counts come from :mod:`flybrain.connectome.neuropils`.
"""

from .rf_bins import ReceptiveFieldBinsNotBuilt, receptive_field_bins
from .types import FLYVIS_CELL_TYPES, H3_TARGETS, malecns_flyvis_map

__all__ = [
    "FLYVIS_CELL_TYPES",
    "H3_TARGETS",
    "ReceptiveFieldBinsNotBuilt",
    "malecns_flyvis_map",
    "receptive_field_bins",
]
