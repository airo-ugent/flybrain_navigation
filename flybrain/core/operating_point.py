"""The LIF core at one operating point: its neurons, its weights and the gain-drive grid.

docs/05 section 4.1: the core is every male-cns neuron that is neither optic-lobe intrinsic nor a
photoreceptor (here: not of superclass ``ol_intrinsic`` or ``ol_sensory``, and not a flyvis type, so
TmY14 stays in the front end as in docs/decisions/wp1-vpn-input-audit.md), as Shiu LIF units with
weights ``g x sign x count``. Background drive is one constant current into every core neuron, or one of
the docs/04 E1 item 4 fallbacks: Poisson background into every core neuron, or Poisson input onto the
sensory afferents only as in the Shiu model. docs/04 section 1.3 sets gain and drive on one 4 x 4 grid;
E1 item 4 checks the regime over it. A Poisson drive's kicks are Shiu's ``w_syn x f_poi``, or, with
``kick_frac``, that fraction of the rest-to-threshold distance (PI decision 58: a sub-threshold background;
docs/decisions/wp1-subthreshold-drive.md).
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from flybrain.connectome.graph import ConnectomeGraph
from flybrain.core.engine import SpikeEvents, as_signed_csr
from flybrain.core.params import LIFParams
from flybrain.core.torch_csr import TorchCSREngine
from flybrain.frontend.vpn_interface.types import classify_sources
from flybrain.ladder.instance import read as read_instance
from flybrain.ladder.source import Source, load_source

#: Drives of the regime check and the unit of their grid value (docs/04 E1 item 4).
DRIVE_UNITS = {"constant": "mV", "poisson": "Hz", "afferent": "Hz"}
#: Sensory afferents of the core (``afferent`` drive; ``*_tbc`` read as the parent) [design].
AFFERENT_SUPERCLASSES = ("cb_sensory", "vnc_sensory", "sensory_ascending", "sensory_descending")


def core_neurons(graph: ConnectomeGraph) -> pd.DataFrame:
    """Core neurons in graph order, with their row ``graph_index`` in the graph's neuron table."""
    keep = (classify_sources(graph.neurons) == "core").to_numpy()
    core = graph.neurons.loc[keep, ["neuron_id", "type", "superclass", "side", "nt", "sign"]]
    return core.reset_index(drop=True).assign(graph_index=np.flatnonzero(keep))


def connectome_weights(graph: ConnectomeGraph, core: pd.DataFrame) -> sp.csr_matrix:
    """Pre x post signed synapse counts among core neurons (every core-to-core edge, no threshold)."""
    idx = core["graph_index"].to_numpy()
    w = graph.to_csr(values="weight", orientation="pre_post", dtype=np.float64)
    return as_signed_csr(w[idx][:, idx])


def edge_list_weights(edges: pd.DataFrame, core: pd.DataFrame) -> sp.csr_matrix:
    """Pre x post weights from an edge table in body ids (``pre``, ``post``, signed ``weight``), both
    ends in the core; duplicate pairs are summed."""
    ids = core["neuron_id"].to_numpy()
    ends = []
    for col in ("pre", "post"):
        q = edges[col].to_numpy(np.int64)
        pos = np.minimum(np.searchsorted(ids, q), len(ids) - 1)
        if not (ids[pos] == q).all():
            raise ValueError(f"{col} ids outside the core, e.g. {q[ids[pos] != q][:5].tolist()}")
        ends.append(pos)
    n = len(ids)
    return as_signed_csr(sp.csr_matrix((edges["weight"].to_numpy(np.float64), tuple(ends)), shape=(n, n)))


def fixed_core_edges(src: Source) -> pd.DataFrame:
    """Core-to-core edges a ladder rung keeps (not rewirable): ``pre``, ``post`` (body ids), ``weight``."""
    nb = src.neurons
    core = nb["core"].to_numpy()
    keep = core[src.pre] & core[src.post] & ~src.rewirable
    ids = nb["neuron_id"].to_numpy()
    sign = nb["sign"].to_numpy().astype(np.int64)
    pre, post = src.pre[keep], src.post[keep]
    return pd.DataFrame({"pre": ids[pre], "post": ids[post], "weight": sign[pre] * src.count[keep]})


@lru_cache(maxsize=1)  # callers group instances by tie rule; one source in memory at a time
def _ladder_source(tie_rule: str) -> Source:
    return load_source(tie_rule)


def instance_weights(path: Path | str, core: pd.DataFrame) -> tuple[sp.csr_matrix, dict]:
    """Core weights of a ladder instance directory (``flybrain.ladder.instance``) and its manifest.

    The instance holds the rewired edges only; the source's fixed core-to-core edges, under the tie rule
    the instance was generated with, are added back. File and content hashes are checked on reading.
    """
    doc, rewired = read_instance(Path(path))
    # ladder/0.3 manifests predate the key; every instance before ladder/0.4 holds neuron edges
    edges_are = doc.get("edges_are", "neurons (body ids)")
    if edges_are != "neurons (body ids)":
        raise ValueError(f"{path}: holds {edges_are} (compressed N9), not neuron edges")
    src = _ladder_source(doc["sources"]["tie_rule"])
    if src.sha256() != doc["source_sha256"]:
        raise ValueError(f"{path}: generated from another source than the one loaded now")
    edges = pd.concat([fixed_core_edges(src), rewired[["pre", "post", "weight"]]], ignore_index=True)
    return edge_list_weights(edges, core), doc


def kick_params(gain_mv: float, kick_frac: float | None = None) -> LIFParams:
    """Shiu's parameters at gain ``gain_mv``. Every input kick (Poisson or scheduled) is ``w_syn x f_poi``
    on v: Shiu's ``f_poi`` (250) when ``kick_frac`` is None, else the ``f_poi`` that makes the kick
    ``kick_frac x (v_th - v_0)`` (of 7 mV). No engine change: both steps read the kick from the params."""
    params = replace(LIFParams(), w_syn_mv=gain_mv)
    if kick_frac is None:
        return params
    if not kick_frac > 0:
        raise ValueError(f"kick_frac must be positive, got {kick_frac}")
    return replace(params, f_poi=kick_frac * (params.v_th_mv - params.v_0_mv) / gain_mv)


def core_engine(
    w: sp.csr_matrix,
    gain_mv: float,
    drive_mv: float,
    *,
    dt_ms: float,
    batch: int,
    seed: int,
    device: str = "cpu",
    cls: type[TorchCSREngine] = TorchCSREngine,
    kick_frac: float | None = None,
    **engine_kw,
) -> TorchCSREngine:
    """Torch CSR engine (``cls``, with its own ``engine_kw``) with gain ``gain_mv`` per synapse,
    ``drive_mv`` into every neuron and input kicks of ``kick_params(gain_mv, kick_frac)``.

    v starts uniform in [v_reset, v_th) per trial and neuron (seeded), so trials start from different
    states and the uniform drive does not make every neuron fire in the same step.
    """
    params = kick_params(gain_mv, kick_frac)
    eng = cls(w, params, dt_ms=dt_ms, batch=batch, seed=seed, device=device, **engine_kw)
    eng.set_input(current_mv=np.full(eng.n_neurons, drive_mv))
    v0 = np.random.default_rng(seed).uniform(params.v_rst_mv, params.v_th_mv, (batch, eng.n_neurons))
    eng.v.copy_(torch.as_tensor(v0, dtype=eng.dtype, device=eng.device))
    return eng


def drive_targets(drive: str, superclass: pd.Series) -> np.ndarray:
    """Core neurons a drive reaches: the sensory afferents for ``afferent``, every neuron otherwise."""
    if drive == "afferent":
        return superclass.fillna("").str.removesuffix("_tbc").isin(AFFERENT_SUPERCLASSES).to_numpy()
    if drive in DRIVE_UNITS:
        return np.ones(len(superclass), dtype=bool)
    raise ValueError(f"unknown drive {drive!r}")


def poisson_events(targets: np.ndarray, rate_hz: float, n_steps: int, *, dt_ms: float, batch: int, seed: int):
    """Poisson events (probability ``rate x dt`` per step) on ``targets``, the same in every trial."""
    rng = np.random.default_rng((seed, 1))
    idx = np.flatnonzero(targets)
    p = rate_hz * dt_ms / 1000.0
    steps, neurons = [], []
    for s0 in range(0, n_steps, 256):  # chunks keep the draw small
        s, j = np.nonzero(rng.random((min(256, n_steps - s0), idx.size)) < p)
        steps.append(s + s0)
        neurons.append(idx[j])
    step, neuron = np.concatenate(steps), np.concatenate(neurons)
    trial = np.repeat(np.arange(batch), step.size)
    return SpikeEvents(trial, np.tile(neuron, batch), np.tile(step, batch))


def driven_engine(
    w: sp.csr_matrix,
    gain_mv: float,
    drive: str,
    value: float,
    targets: np.ndarray,
    *,
    dt_ms: float,
    n_steps: int,
    seed: int,
    batch: int = 1,
    device: str = "cpu",
    cls: type[TorchCSREngine] = TorchCSREngine,
    kick_frac: float | None = None,
    **engine_kw,
) -> TorchCSREngine:
    """``core_engine`` (``cls``, ``engine_kw``) under one drive (docs/04 E1 item 4): ``constant`` puts
    ``value`` mV into the targets; ``poisson`` and ``afferent`` give them Poisson kicks at ``value`` Hz for
    ``n_steps``.

    Kicks are Shiu's ``w_syn x f_poi`` on v (17 mV or more at every grid gain, so each fires the neuron
    unless it is refractory), or ``kick_frac`` of the 7 mV from rest to threshold (below 1: a kick alone
    never fires a resting neuron). They are drawn once from ``seed`` and shared by every trial (common
    random numbers), so trials differ only in their initial state, and they use the engine's
    scheduled-input path, so the targets keep their refractory period (Shiu's Poisson targets have none).
    """
    eng = core_engine(
        w, gain_mv, 0.0, dt_ms=dt_ms, batch=batch, seed=seed, device=device, cls=cls,
        kick_frac=kick_frac, **engine_kw,
    )  # fmt: skip
    if drive == "constant":
        eng.set_input(current_mv=value * targets)
    else:
        eng.set_input(
            input_spikes=poisson_events(targets, value, n_steps, dt_ms=dt_ms, batch=batch, seed=seed)
        )
    return eng


def run_point(
    w: sp.csr_matrix,
    gain_mv: float,
    value: float,
    *,
    dt_ms: float,
    warmup_ms: float,
    record_ms: float,
    drive: str = "constant",
    targets: np.ndarray | None = None,
    seed: int = 0,
    kick_frac: float | None = None,
) -> tuple[np.ndarray, float]:
    """Rates (Hz, per neuron) over ``record_ms`` after ``warmup_ms`` under ``drive`` at ``value`` into
    ``targets`` (default every neuron), kicks of ``kick_frac`` (``driven_engine``), and the qRTF of the
    recording."""
    n_warm, n_rec = round(warmup_ms / dt_ms), round(record_ms / dt_ms)
    targets = np.ones(w.shape[0], dtype=bool) if targets is None else targets
    eng = driven_engine(
        w, gain_mv, drive, value, targets, dt_ms=dt_ms, n_steps=n_warm + n_rec, seed=seed, kick_frac=kick_frac
    )
    eng.step(n_warm)
    eng.reset_recording()
    eng.step(n_rec)
    return eng.rates_hz()[0], eng.qrtf(window=True)
