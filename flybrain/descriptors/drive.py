"""DN-pool states of the core under a scalar input through the VPN set, at the Poisson stand-in drive.

Each VPN i receives amp x sign_i x u(f) through the core's 5 ms synaptic filter (dt / tau x that added to
g every step, as the D1 chain adds front-end currents), u held for one frame; sign_i = +1 or -1 at random.
Every core neuron also gets the Poisson background (the regime-check stand-in, docs/decisions/
wp1-regime-fallback.md): Shiu kicks shared by all trials, drawn per chunk of frames. DN states are the
DN filtered rates (tau_r of flybrain.readout.features, s = 1) at the end of each frame.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from scipy.signal import lfilter

from flybrain.core.engine import SpikeEvents
from flybrain.core.operating_point import core_engine, poisson_events
from flybrain.readout.features import TAU_R


def rank_inputs(
    washout: np.ndarray, trials: int, frames: int, noise: float, rng: np.random.Generator
) -> np.ndarray:
    """Inputs (frames, 2 x trials) of the kernel and generalisation ranks [@legenstein2007edge]: every
    trial gets ``washout`` first; then the first ``trials`` get independent i.i.d. segments and the rest
    one template segment plus Gaussian noise of SD ``noise`` (clipped to [-1, 1])."""
    kernel = rng.uniform(-1.0, 1.0, (frames, trials))
    template = rng.uniform(-1.0, 1.0, (frames, 1))
    noisy = np.clip(template + rng.normal(0.0, noise, (frames, trials)), -1.0, 1.0)
    head = np.repeat(washout[:, None], 2 * trials, axis=1)
    return np.concatenate([head, np.concatenate([kernel, noisy], axis=1)])


def run_states(
    w: sp.csr_matrix,
    vpn: np.ndarray,
    dn: np.ndarray,
    u: np.ndarray,
    amp_mv: np.ndarray,
    signs: np.ndarray,
    *,
    gain_mv: float,
    rate_hz: float,
    dt_ms: float,
    frame_ms: float,
    chunk_frames: int,
    seed: int,
    copy_start: tuple[int, ...] = (),
    extra: SpikeEvents | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """DN states (batch, frames, n_dn) and mean VPN rate per trial (Hz) for input u (frames, batch).

    Trials start from random v (seeded); trials in ``copy_start`` start from trial 0's. ``extra`` adds
    kicks (absolute steps) to the Poisson ones, e.g. one perturbing spike in one trial.
    """
    n_frames, batch = u.shape
    spf = round(frame_ms / dt_ms)
    eng = core_engine(w, gain_mv, 0.0, dt_ms=dt_ms, batch=batch, seed=seed)
    for b in copy_start:
        eng.v[b] = eng.v[0]
    every = np.ones(w.shape[0], dtype=bool)
    sign = torch.as_tensor(signs, dtype=eng.dtype)
    gain = torch.as_tensor(np.ones(batch) * amp_mv, dtype=eng.dtype)[:, None] * dt_ms / eng.params.tau_ms
    vpn_t = torch.as_tensor(vpn)
    col = np.full(w.shape[0], -1)
    col[dn] = np.arange(dn.size)
    decay = np.exp(-dt_ms / 1000.0 / TAU_R)
    zi = np.zeros((batch, 1, dn.size))
    states = np.zeros((batch, n_frames, dn.size), dtype=np.float32)
    vpn_spikes = np.zeros(batch)
    for c, f0 in enumerate(range(0, n_frames, chunk_frames)):
        nf = min(chunk_frames, n_frames - f0)
        n, s0 = nf * spf, f0 * spf
        chunk_seed = int(np.random.SeedSequence((seed, 20, c)).generate_state(1)[0])
        ev = poisson_events(every, rate_hz, n, dt_ms=dt_ms, batch=batch, seed=chunk_seed)
        if extra is not None:
            m = (extra.step >= s0) & (extra.step < s0 + n)
            ev = SpikeEvents(
                np.concatenate([ev.trial, extra.trial[m]]),
                np.concatenate([ev.neuron, extra.neuron[m]]),
                np.concatenate([ev.step, extra.step[m] - s0]),
            )
        eng.set_input(input_spikes=ev)
        eng.reset_recording()
        drive = torch.as_tensor(u[f0 : f0 + nf], dtype=eng.dtype)[:, :, None] * gain[None] * sign[None, None]
        for k in range(n):
            eng.g[:, vpn_t] += drive[k // spf]
            eng.step(1)
        vpn_spikes += eng.spike_counts()[:, vpn].sum(1)
        out = eng.spike_events()
        keep = col[out.neuron] >= 0
        spikes = np.zeros((batch, n, dn.size))
        np.add.at(spikes, (out.trial[keep], out.step[keep] - eng.step_count + n, col[out.neuron[keep]]), 1.0)
        rates, zi = lfilter([1.0 / TAU_R], [1.0, -decay], spikes, axis=1, zi=zi)
        states[:, f0 : f0 + nf] = rates[:, spf - 1 :: spf]
    return states, vpn_spikes / vpn.size / (n_frames * frame_ms / 1000.0)


def calibrate_amplitude(
    w_vpn: sp.csr_matrix, amps_mv: list[float], target_hz: float, u: np.ndarray, signs: np.ndarray, **kw
) -> tuple[float, list[float]]:
    """The amplitude whose mean VPN rate is nearest ``target_hz`` (in log) on the VPNs alone (``w_vpn``:
    VPN-to-VPN weights, central input cut, as g_fe in the D1 gates), one trial per amplitude."""
    batch = len(amps_mv)
    idx = np.arange(w_vpn.shape[0])
    _, rate = run_states(
        w_vpn, idx, idx[:0], np.repeat(u[:, None], batch, 1), np.asarray(amps_mv), signs, **kw
    )
    i = int(np.argmin(np.abs(np.log(np.maximum(rate, 1e-9) / target_hz))))
    return float(amps_mv[i]), rate.tolist()
