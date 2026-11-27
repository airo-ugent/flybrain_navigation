"""Shared, frozen visual front end, part of L1: eye sampler, flyvis wrapper, optic-lobe units and the
VPN interface (docs/06 section 2.1).

The chain is: four fisheye images -> :mod:`eye_sampler` (W, (2, 721) column values) -> the pinned flyvis
member (:mod:`flyvis_wrapper`) -> VPN currents through the frozen interface (:mod:`vpn_interface`). The
pieces are frozen together in the hashed input map, :mod:`flybrain.interfaces.input_map`, whose
``FrontEndChain`` runs the whole path.

Light names import eagerly (numpy, scipy). ``FlyvisFrontEnd`` (torch and flyvis, the ``frontend`` extra)
and ``load_interface`` (pandas and pyarrow) import on first use.
"""

from __future__ import annotations

from typing import Any

from .eye_sampler import (
    CAMERA_IDS,
    EYES,
    EyeDirections,
    FisheyeCamera,
    SamplerMatrix,
    SamplerParams,
    base_cameras,
    build_sampler,
    cached_sampler,
    calibration_sha256,
    default_directions,
    render,
)
from .flyvis_wrapper import LATTICE, N_COLUMNS, NATIVE_DT_S
from .vpn_interface import (
    FLYVIS_CELL_TYPES,
    H3_TARGETS,
    ReceptiveFieldBinsNotBuilt,
    malecns_flyvis_map,
    receptive_field_bins,
)

_LAZY = {
    "FlyvisFrontEnd": ("flybrain.frontend.flyvis_wrapper.model", "FlyvisFrontEnd"),
    "load_interface": ("flybrain.frontend.vpn_interface.build", "load_interface"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        module, attr = _LAZY[name]
        return getattr(importlib.import_module(module), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CAMERA_IDS",
    "EYES",
    "FLYVIS_CELL_TYPES",
    "H3_TARGETS",
    "LATTICE",
    "NATIVE_DT_S",
    "N_COLUMNS",
    "EyeDirections",
    "FisheyeCamera",
    "FlyvisFrontEnd",
    "ReceptiveFieldBinsNotBuilt",
    "SamplerMatrix",
    "SamplerParams",
    "base_cameras",
    "build_sampler",
    "cached_sampler",
    "calibration_sha256",
    "default_directions",
    "load_interface",
    "malecns_flyvis_map",
    "receptive_field_bins",
    "render",
]
