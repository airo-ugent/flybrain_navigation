"""One pinned flyvis ensemble member at its native step, CPU or CUDA (docs/06 2.1, 3.1; docs/04 E1 D1 (a)).

Safety: downloaded files are untrusted, so the wrapper never calls flyvis' own checkpoint loader (it
unpickles with ``weights_only=False``). It reads the member's ``_meta.yaml`` with ``yaml.safe_load``, loads
``best_chkpt`` with ``torch.load(weights_only=True)`` (tensors only), checks both SHA-256 values against
:mod:`pin`, and builds ``flyvis.network.Network`` from the installed package's own connectome file.

flyvis side effects on import, contained here: it moves torch's default device to CUDA when one is
visible (the wrapper hides CUDA during the import and restores the previous default device), loads a
``.env`` file found from the working directory upwards, sets up root logging at INFO, and caches its
connectome under ``FLYVIS_ROOT_DIR`` (set to ``data/frontend_cache/flyvis/v1.2.0`` before the import).

``load(device)``: CPU is the pinned form (the golden's). On CUDA the network is built on the device (flyvis
makes its index tensors on torch's default device and draws its initial parameters, overwritten by the
checkpoint, with a generator on ``flyvis.network.initialization.device``; both point at the device for the
build only) and every call runs under ``torch.device`` of it, so the stimulus buffer and the state live there.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .lattice import LATTICE, HexLattice
from .pin import (
    CACHE_DIR,
    DERIVED_DIR,
    ENSEMBLE_ARCHIVE,
    ENSEMBLE_NAME,
    ENSEMBLE_SHA256,
    FLYVIS_COMMIT,
    FLYVIS_VERSION,
    MEMBER_CHECKPOINT,
    MEMBER_CHECKPOINT_SHA256,
    MEMBER_DIR,
    MEMBER_ID,
    MEMBER_META_SHA256,
    N_COLUMNS,
    NATIVE_DT_S,
    RAW_DIR,
)
from .stimuli import GREY

log = logging.getLogger(__name__)

BATCH_CHUNK = 8  # sequences integrated per call to the network (memory bound on the CPU)


class ChecksumError(RuntimeError):
    """A pinned file does not match its recorded SHA-256."""


def _check(path: Path, expected: str) -> None:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    got = h.hexdigest()
    if got != expected:
        raise ChecksumError(f"{path}: sha256 {got} != pinned {expected}")


def ensure_unpacked() -> None:
    """Unpack the pinned ensemble archive into DERIVED_DIR once (checksum and path checks first)."""
    if (MEMBER_DIR / MEMBER_CHECKPOINT).exists():
        return
    archive = RAW_DIR / ENSEMBLE_ARCHIVE
    _check(archive, ENSEMBLE_SHA256)
    root = DERIVED_DIR.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            dest = (root / name).resolve()
            if not dest.is_relative_to(root):
                raise ValueError(f"unsafe path in {archive}: {name}")
        zf.extractall(root)


def _import_flyvis_on_cpu() -> Any:
    """Import flyvis with CUDA hidden from it; restore torch's default device afterwards."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("FLYVIS_ROOT_DIR", str(CACHE_DIR))
    prev_default = torch.get_default_device()
    real_is_available = torch.cuda.is_available
    torch.cuda.is_available = lambda: False  # flyvis picks its device at import time
    try:
        import flyvis
    finally:
        torch.cuda.is_available = real_is_available
        torch.set_default_device(prev_default)
    if flyvis.__version__ != FLYVIS_VERSION:
        raise RuntimeError(f"flyvis {flyvis.__version__} installed, {FLYVIS_VERSION} pinned")
    flyvis.device = torch.device("cpu")
    for name in ("flyvis", "datamate"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return flyvis


@dataclass(frozen=True)
class FlyvisResponse:
    """Responses per cell type and column at the run step.

    ``data`` is (batch, n_frames, n_types, 721) float32 in lattice order; a cell type without a node at
    a column (Lawf1 and Lawf2 have 123 columns) holds NaN there. Frame k is the state after integrating
    input frame k.
    """

    data: np.ndarray
    cell_types: tuple[str, ...]
    dt: float

    def __getitem__(self, cell_type: str) -> np.ndarray:
        """(batch, n_frames, 721) for one cell type."""
        return self.data[:, :, self.cell_types.index(cell_type), :]

    def central(self, cell_type: str) -> np.ndarray:
        """(batch, n_frames) of the cell at the central column."""
        return self[cell_type][:, :, LATTICE.central_index]


class FlyvisFrontEnd:
    """The pinned flyvis member: cell types, lattice, native step and ``run``.

    >>> fe = FlyvisFrontEnd.load()                                   # doctest: +SKIP
    >>> r = fe.run(frames)       # frames (n_frames, 721) or (batch, n_frames, 721), dt = fe.dt
    >>> r.central("T4a")                                            # doctest: +SKIP
    """

    def __init__(self, network: Any, device: str) -> None:
        self.network = network
        self.device = torch.device(device)
        self.dt = NATIVE_DT_S
        self.lattice: HexLattice = LATTICE
        c = network.connectome
        self.cell_types: tuple[str, ...] = tuple(str(t) for t in c.unique_cell_types[:].astype(str))
        types = np.asarray(c.nodes.type[:]).astype(str)
        # node index -> (type slot, lattice column)
        self._type_slot = np.empty(len(types), dtype=np.int64)
        for i, t in enumerate(self.cell_types):
            self._type_slot[types == t] = i
        self._column = self.lattice.index_of(np.asarray(c.nodes.u[:]), np.asarray(c.nodes.v[:]))

    @classmethod
    def load(cls, device: str = "cpu") -> FlyvisFrontEnd:
        """The pinned member on ``device`` ("cpu", the pinned form, or a CUDA device)."""
        ensure_unpacked()
        meta_path, ckpt_path = MEMBER_DIR / "_meta.yaml", MEMBER_DIR / MEMBER_CHECKPOINT
        _check(meta_path, MEMBER_META_SHA256)
        _check(ckpt_path, MEMBER_CHECKPOINT_SHA256)
        with open(meta_path, encoding="utf-8") as fh:
            meta = yaml.safe_load(fh)
        trained_dt = float(meta["config"]["task"]["dataset"]["dt"])
        if abs(trained_dt - NATIVE_DT_S) > 1e-12:
            raise RuntimeError(f"member trained at dt={trained_dt}, pin says {NATIVE_DT_S}")
        flyvis = _import_flyvis_on_cpu()
        from datamate import namespacify

        init = importlib.import_module("flyvis.network.initialization")  # flyvis.network is shadowed
        prev, init.device = init.device, torch.device(device)
        try:
            with torch.device(device):
                network = flyvis.network.Network(**namespacify(meta["config"]["network"]))
                state = torch.load(ckpt_path, map_location=device, weights_only=True)
                network.load_state_dict(state["network"], strict=True)
        finally:
            init.device = prev
        network.eval()
        for p in network.parameters():
            p.requires_grad_(False)
        if network.stimulus.n_input_elements != N_COLUMNS:
            raise RuntimeError(f"input lattice has {network.stimulus.n_input_elements} columns")
        return cls(network, device)

    @torch.no_grad()
    def run(self, frames: np.ndarray) -> FlyvisResponse:
        """Integrate ``frames`` ((n_frames, 721) or (batch, n_frames, 721), values in [0, 1]) at ``self.dt``.

        The state starts from the steady state after 1 s of uniform grey (flyvis' default initial
        state). Returns all cell types at all columns, one sample per input frame.
        """
        x = np.asarray(frames, dtype=np.float32)
        if x.ndim == 2:
            x = x[None]
        if x.ndim != 3 or x.shape[2] != N_COLUMNS:
            raise ValueError(f"frames must be (batch, n_frames, {N_COLUMNS}), got {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("frames contain non-finite values")
        out = np.full((x.shape[0], x.shape[1], len(self.cell_types), N_COLUMNS), np.nan, dtype=np.float32)
        net = self.network
        for s in range(0, x.shape[0], BATCH_CHUNK):
            chunk = torch.from_numpy(x[s : s + BATCH_CHUNK]).to(self.device)[:, :, None, :]
            with torch.device(self.device):
                init = net.steady_state(1.0, self.dt, chunk.shape[0], value=GREY)
                act = net.simulate(chunk, self.dt, initial_state=init).cpu().numpy()
            out[s : s + chunk.shape[0], :, self._type_slot, self._column] = act
        return FlyvisResponse(out, self.cell_types, self.dt)

    def provenance(self) -> dict[str, Any]:
        """Values for run cards and the D1 note."""
        return {
            "flyvis_version": FLYVIS_VERSION,
            "flyvis_commit": FLYVIS_COMMIT,
            "ensemble_sha256": ENSEMBLE_SHA256,
            "member": f"{ENSEMBLE_NAME}/{MEMBER_ID}",
            "member_checkpoint_sha256": MEMBER_CHECKPOINT_SHA256,
            "native_dt_s": self.dt,
            "n_columns": N_COLUMNS,
            "n_cell_types": len(self.cell_types),
        }
