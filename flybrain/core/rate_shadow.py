"""Rate shadow: a mean-field rate model of the LIF core on the same graph (docs/06 core/, docs/04 E1).

The fallback core if the spiking engine fails parity or qRTF (docs/04 E1 table), and the substrate of R2,
R3 and the descriptors (docs/01). Each neuron's rate relaxes toward the stationary LIF rate under its
mean input and input noise, from the presynaptic rates through the same weights ``w_syn x sign x count``:

- mean ``mu = v_0 + I + tau_s sum_j w_ij r_j`` (a spike moves g by w, and the area under its PSP on v is
  ``w tau_s``);
- noise ``sigma^2 = tau_s^2 / t_m sum_j w_ij^2 r_j`` (the diffusion limit of the same shot noise);
- rate ``phi(mu, sigma)``: the Siegert formula with the refractory period, its integration bounds shifted
  by ``sigma alpha / 2 sqrt(tau_s / t_m)`` for the 5 ms synaptic filter (Fourcaud and Brunel 2002);
- both scaled by the share of input a neuron keeps at its own rate r, ``(1 - r t_ref) / (1 + r tau_s)``
  [design]: input in the refractory period is dropped and a spike resets g to 0 (Brian2 and the engines);
- scheduled suprathreshold kicks (the Poisson stand-in) fire their target, so their rate is added, less
  the kicks that land in the refractory period (``k / (1 + k t_ref)``).

Each step ``r += (1 - exp(-dt / t_m)) (phi + kicks - r)`` [design: the relaxation constant is the
membrane time constant]; the default step is 20 ms. The delay and any dynamics within a step are not
modelled; only the fixed point is meant to match the spiking core.
"""

from __future__ import annotations

import math
import time
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
import torch

from flybrain.core.params import LIFParams

ALPHA = math.sqrt(2.0) * 1.4603545088095868  # sqrt(2) |zeta(1/2)|, Fourcaud and Brunel 2002
_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


@lru_cache
def _nodes(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauss-Legendre nodes and weights on the device (a host copy per call would synchronise)."""
    return tuple(torch.as_tensor(a, dtype=dtype, device=device) for a in (_GL_X, _GL_W))


def erfcx(z: torch.Tensor) -> torch.Tensor:
    """``exp(z^2) erfc(z)``: directly up to z = 8, the asymptotic series beyond (relative error < 1e-6).

    ``torch.special.erfcx`` is about 40 times slower on the GPU.
    """
    zz = torch.clamp(z, min=8.0) ** -2
    series = (1.0 - 0.5 * zz * (1.0 - 1.5 * zz * (1.0 - 2.5 * zz))) / (z.clamp(min=8.0) * math.sqrt(math.pi))
    return torch.where(z > 8.0, series, torch.exp(z * z) * torch.erfc(z))


def siegert(mu: torch.Tensor, sigma: torch.Tensor, p: LIFParams) -> torch.Tensor:
    """Stationary LIF rate (Hz) for mean input ``mu`` and noise ``sigma`` (mV), filtered-synapse bounds.

    ``1 / (t_ref + t_m sqrt(pi) int_{y_r}^{y_th} erfcx(-u) du)`` with ``y = (V - mu) / sigma`` plus the
    filter shift, by 64-point Gauss-Legendre in the dtype of ``mu``. A zero rate where the integrand
    overflows (in float32 from about 9 noise SDs below threshold, where the rate is below 1e-30 Hz).
    """
    sigma = sigma.clamp(min=1e-6)
    shift = 0.5 * ALPHA * math.sqrt(p.tau_ms / p.t_mbr_ms)
    lo = (p.v_rst_mv - mu) / sigma + shift
    hi = (p.v_th_mv - mu) / sigma + shift
    x, gw = _nodes(mu.device, mu.dtype)
    half = 0.5 * (hi - lo)
    u = (0.5 * (hi + lo)).unsqueeze(-1) + half.unsqueeze(-1) * x
    integral = half * (erfcx(-u) * gw).sum(-1)
    t = p.t_rfc_ms / 1000.0 + p.t_mbr_ms / 1000.0 * math.sqrt(math.pi) * integral
    return (1.0 / t).nan_to_num(0.0, posinf=0.0)


class RateShadow:
    """``batch`` trials of the rate shadow of a pre x post signed-count matrix (``as_signed_csr``)."""

    def __init__(
        self,
        weights: sp.csr_matrix,
        params: LIFParams,
        *,
        dt_ms: float = 20.0,
        batch: int = 1,
        device: str | torch.device = "cpu",
    ):
        self.params, self.dt_ms, self.batch = params, float(dt_ms), int(batch)
        self.n_neurons = n = int(weights.shape[0])
        self.device, self.dtype = torch.device(device), torch.float32
        post_pre = sp.csr_matrix(weights.T) * params.w_syn_mv
        post_pre.sort_indices()

        def csr(data):
            return torch.sparse_csr_tensor(
                torch.as_tensor(post_pre.indptr, dtype=torch.int64),
                torch.as_tensor(post_pre.indices, dtype=torch.int64),
                torch.as_tensor(data, dtype=self.dtype),
                size=(n, n),
                check_invariants=False,
            ).to(self.device)

        self._w, self._w2 = csr(post_pre.data), csr(post_pre.data**2)
        self._a = 1.0 - math.exp(-dt_ms / params.t_mbr_ms)
        kw = {"dtype": self.dtype, "device": self.device}
        self.rates = torch.zeros((batch, n), **kw)
        self.current = torch.zeros((batch, n), **kw)
        self.kick_hz = torch.zeros((batch, n), **kw)
        self.wall_s = 0.0  # wall-clock seconds spent in step (the qRTF harness reads and resets it)

    def set_input(self, *, current_mv: np.ndarray | None = None, kick_rate_hz: np.ndarray | None = None):
        """Constant drive (mV, as the engines' ``current_mv``) and suprathreshold kick rates (Hz); shape
        (n,) or (batch, n); None keeps the previous value."""
        for x, t in ((current_mv, self.current), (kick_rate_hz, self.kick_hz)):
            if x is not None:
                t.copy_(torch.as_tensor(np.broadcast_to(x, t.shape).copy(), dtype=self.dtype))

    @torch.no_grad()
    def step(self, n: int = 1) -> None:
        t0 = time.perf_counter()
        p, tau_s, t_ref = self.params, self.params.tau_ms / 1000.0, self.params.t_rfc_ms / 1000.0
        for _ in range(n):
            r = self.rates.T  # (n, batch)
            kept = (1.0 - self.rates * t_ref).clamp(min=0.0) / (1.0 + self.rates * tau_s)
            mu = p.v_0_mv + self.current + kept * tau_s * (self._w @ r).T
            sigma = torch.sqrt(kept * (tau_s**2 / (p.t_mbr_ms / 1000.0)) * (self._w2 @ r).T.clamp(min=0.0))
            target = siegert(mu, sigma, p) + self.kick_hz / (1.0 + self.kick_hz * t_ref)
            self.rates += self._a * (target - self.rates)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.wall_s += time.perf_counter() - t0

    def rates_hz(self) -> np.ndarray:
        return self.rates.cpu().numpy().copy()
