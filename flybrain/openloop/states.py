"""State collection: a core instance driven by cached VPN currents, DN-pool features per frame (docs/06
section 2.1; docs/05 sections 2.5 and 6.1).

Conditions run as the batch of one engine with the same initial state and the same Poisson background
events (common random numbers), so they differ only in their currents. Each core step adds
dt / tau_syn x g_fe x I_k to g of the VPNs (the 5 ms synaptic filter, time average g_fe I_k); the currents
of frame k - 1 are held through frame k (grey steady state before frame 0), as in the D1 chain. Features
are the filtered DN rates of flybrain/readout/features.py, sampled at the end of every frame.

On cuda the core steps with the graph-captured sync-free step (docs/decisions/wp1-engine-throughput.md),
compiled or deterministic (``gpu_step``; wp1-deterministic-step.md): one captured chunk per frame, the
frame's current written to ``g_drive`` (added to g every step, the same update) and the spikes read back
once per frame.
"""

from __future__ import annotations

from typing import get_args

import numpy as np
import torch

from flybrain.config import Step
from flybrain.core.torch_csr import SyncFreeCSREngine
from flybrain.readout.features import TAU_R

FRAME_MS = 20.0  # flyvis native step = the twin's control period


def gpu_step(batch: int, dt_ms: float, cap: int = 1, step: Step = "compiled") -> dict:
    """``driven_engine`` keywords for the GPU step, one chunk per frame; ``cap`` multiplies the spike and
    edge capacities (1,024 and 262,144 per trial at dt 1 ms: twice the throughput record's start, which
    overflowed in the pilot's first steps). ``step`` (the config's ``step``): "compiled" (torch.compile) or
    "deterministic" (not compiled, deterministic algorithms on; docs/decisions/wp1-deterministic-step.md)."""
    if step not in get_args(Step):
        raise ValueError(f"unknown GPU step {step!r}")
    det = step == "deterministic"
    return {"device": "cuda", "cls": SyncFreeCSREngine, "chunk_steps": round(FRAME_MS / dt_ms),
            "cuda_graph": True, "compile_step": not det, "deterministic": det,
            "max_spikes": 1024 * batch * cap, "max_edges": 262144 * batch * cap}  # fmt: skip


def held(cur: np.ndarray, grey: np.ndarray) -> np.ndarray:
    """(T, n) currents applied during frame k: those of frame k - 1, grey before frame 0."""
    return np.concatenate([grey[None], cur[:-1]]).astype(np.float32)


def filter_frame(r, trial, pos, step, end: int, n_steps: int, dt_ms: float, s: float) -> np.ndarray:
    """Advance filtered rates r (batch, n) over the ``n_steps`` steps ending before step ``end``, given the
    spikes (trial, position, step) in them; equals features.filter_rates sampled at the last step."""
    a = np.exp(-s * dt_ms / 1000.0 / TAU_R)
    r = r * a**n_steps
    np.add.at(r, (trial, pos), s / TAU_R * a ** (end - 1 - step))
    return r


def run_frames(eng, currents: np.ndarray, vpn_idx, dn_idx, g_fe, warmup_steps: int, s: float = 1.0):
    """Drive ``eng`` (batch = conditions) with ``currents`` (C, T, n_vpn) of I_k / g_fe, already held.

    ``g_fe`` is a scalar or one value per batch row. Returns DN features (C, T, n_dn) and spike counts per
    neuron (C, n) over the frames.
    """
    spf = round(FRAME_MS / eng.dt_ms)
    k = eng.dt_ms / eng.params.tau_ms
    g_fe = np.broadcast_to(np.asarray(g_fe, np.float64), (eng.batch,)) * k
    scale = torch.as_tensor(g_fe, dtype=eng.dtype, device=eng.device)[:, None]
    idx = torch.as_tensor(vpn_idx, device=eng.device)
    pos = np.full(eng.n_neurons, -1)
    pos[dn_idx] = np.arange(len(dn_idx))

    def drive(cur: np.ndarray, n_steps: int) -> None:
        x = torch.as_tensor(np.ascontiguousarray(cur), dtype=eng.dtype, device=eng.device) * scale
        if isinstance(eng, SyncFreeCSREngine):
            eng.g_drive[:, idx] = x
            eng.step(n_steps)
            return
        for _ in range(n_steps):
            eng.g[:, idx] += x
            eng.step(1)

    drive(currents[:, 0], warmup_steps)
    n_c, n_t = currents.shape[:2]
    feats = np.empty((n_c, n_t, len(dn_idx)), np.float32)
    counts = np.zeros((n_c, eng.n_neurons), np.int64)
    r = np.zeros((n_c, len(dn_idx)))
    for t in range(n_t):
        eng.reset_recording()
        drive(currents[:, t], spf)
        ev = eng.spike_events()
        np.add.at(counts, (ev.trial, ev.neuron), 1)
        p = pos[ev.neuron]
        keep = p >= 0
        r = filter_frame(r, ev.trial[keep], p[keep], ev.step[keep], eng.step_count, spf, eng.dt_ms, s)
        feats[:, t] = r
    return feats, counts
