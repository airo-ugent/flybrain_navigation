"""PyTorch CSR engine: the Shiu LIF model stepped on a sparse weight matrix (docs/06 section 2.1, docs/04 E1).

Event-driven: each step only the rows of neurons that spiked ``delay_steps`` steps ago are read
from the pre-major CSR matrix and scatter-added into g. The delay and refractory period are whole steps
(delay rounded by ``steps_for``, refractory period floored by ``refractory_steps_for`` as in Brian2:
18 and 22 at dt 0.1 ms, 2 and 2 at dt 1 ms, docs/04 E1 item 1). v and g are integrated
exactly over dt (the propagator of Brian2's ``linear`` method), so dt only enters through the step grid.

Brian2 discards synaptic input to ``(unless refractory)`` variables of a refractory neuron (its
generated code adds only at ``_postsynaptic_idx[not_refractory]``), and the threshold marks a neuron
refractory in the step it spikes. This engine applies the same gate to recurrent, Poisson and scheduled
input. ``input_order`` sets how the spike step itself is treated:

- ``"brian2"`` (default): input is delivered before the reset and is dropped for every neuron that is
  refractory or spiked this step, exactly as in Brian2, so the engines agree spike for spike at equal dt.
  A neuron with a zero refractory period (Shiu's Poisson targets) still loses input that lands in its
  spike step, a fraction of about ``rate x dt`` of its kicks: 1.5% at 0.1 ms, 15% at 1 ms for 150 Hz.
- ``"after_reset"``: the reset comes first and the gate is taken after it, so a neuron with a zero
  refractory period keeps input that lands in its spike step, as in continuous time; neurons with a
  refractory period of one step or more are treated as in ``"brian2"``.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import scipy.sparse as sp
import torch

from flybrain.core.engine import Engine, SpikeEvents
from flybrain.core.params import LIFParams, refractory_steps_for, steps_for

_NEVER = -(2**40)


class TorchCSREngine(Engine):
    name = "torch_csr"

    def __init__(
        self,
        weights: sp.csr_matrix,
        params: LIFParams,
        *,
        dt_ms: float,
        batch: int = 1,
        seed: int = 0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        input_order: Literal["brian2", "after_reset"] = "brian2",
    ):
        super().__init__(weights, params, dt_ms, batch, seed)
        if input_order not in ("brian2", "after_reset"):
            raise ValueError("input_order must be 'brian2' or 'after_reset'")
        self.input_order = input_order
        self.device = torch.device(device)
        self.dtype = dtype
        n, b, p = self.n_neurons, self.batch, params

        self.delay_steps = steps_for(p.t_dly_ms, dt_ms)
        self.refractory_steps = refractory_steps_for(p.t_rfc_ms, dt_ms)
        if self.delay_steps < 1:
            raise ValueError(f"dt {dt_ms} ms is longer than the synaptic delay")

        # Exact propagator of dv/dt = (v_0 + I - v + g) / t_mbr, dg/dt = -g / tau over one step.
        em = math.exp(-dt_ms / p.t_mbr_ms)
        eg = math.exp(-dt_ms / p.tau_ms)
        if math.isclose(p.tau_ms, p.t_mbr_ms):
            cg = (dt_ms / p.t_mbr_ms) * em
        else:
            cg = p.tau_ms / (p.tau_ms - p.t_mbr_ms) * (eg - em)
        self._em, self._eg, self._cg = em, eg, cg

        kw = {"device": self.device}
        self._crow = torch.as_tensor(weights.indptr, dtype=torch.int64, **kw)
        self._col = torch.as_tensor(weights.indices, dtype=torch.int64, **kw)
        self._val = torch.as_tensor(weights.data * p.w_syn_mv, dtype=dtype, **kw)
        self._out_deg = self._crow[1:] - self._crow[:-1]

        self.v = torch.full((b, n), p.v_0_mv, dtype=dtype, **kw)
        self.g = torch.zeros((b, n), dtype=dtype, **kw)
        self.current = torch.zeros((b, n), dtype=dtype, **kw)
        self._last = torch.full((b, n), _NEVER, dtype=torch.int64, **kw)
        self._ref = torch.full((b, n), self.refractory_steps, dtype=torch.int64, **kw)
        self._p_poisson: torch.Tensor | None = None
        self._kicks: dict[int, torch.Tensor] = {}
        self._queue: list[torch.Tensor] = [torch.empty(0, dtype=torch.int64, **kw)] * self.delay_steps

        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(self.seed)

        self._counts = torch.zeros((b, n), dtype=torch.int64, **kw)
        self._events: list[tuple[np.ndarray, np.ndarray]] = []  # (steps, flat spikes b * n + i)

    # drive ------------------------------------------------------------------------------------
    def _set_poisson(self, rate_hz: np.ndarray) -> None:
        p = torch.as_tensor(rate_hz * self.dt_ms / 1000.0, dtype=self.dtype, device=self.device)
        self._p_poisson = p if bool((p > 0).any()) else None
        ref = torch.full_like(self._ref, self.refractory_steps)
        ref[p > 0] = 0  # Poisson targets are refractory-free (Shiu model.py line 92)
        self._ref = ref

    def _set_current(self, current_mv: np.ndarray) -> None:
        self.current = torch.as_tensor(current_mv, dtype=self.dtype, device=self.device).clone()

    def _set_input_spikes(self, events: SpikeEvents) -> None:
        self._kicks = {}
        if not len(events):
            return
        flat = events.trial * self.n_neurons + events.neuron
        order = np.lexsort((flat, events.step))
        steps, flat = events.step[order], flat[order]
        uniq, first = np.unique(steps, return_index=True)
        for s, idx in zip(uniq, np.split(flat, first[1:]), strict=True):
            self._kicks[self.step_count + int(s)] = torch.as_tensor(
                idx, dtype=torch.int64, device=self.device
            )

    # stepping ---------------------------------------------------------------------------------
    def _propagate(self, flat_idx: torch.Tensor, gate_flat: torch.Tensor) -> None:
        """g[b, post] += w[pre, post] for every (b, pre) in ``flat_idx`` (= b * n + pre), where gated."""
        n = self.n_neurons
        b = torch.div(flat_idx, n, rounding_mode="floor")
        pre = flat_idx - b * n
        lens = self._out_deg[pre]
        total = int(lens.sum())
        if total == 0:
            return
        starts = self._crow[pre]
        offs = torch.cumsum(lens, 0) - lens
        edge = torch.arange(total, device=self.device) + torch.repeat_interleave(starts - offs, lens)
        target = torch.repeat_interleave(b, lens) * n + self._col[edge]
        keep = gate_flat[target]
        self.g.view(-1).index_add_(0, target[keep], self._val[edge][keep])

    @torch.no_grad()
    def _advance(self, n_steps: int) -> None:
        p = self.params
        start = self.step_count
        for i in range(n_steps):
            k = start + i
            # 1. exact integration where not refractory (Brian2 'unless refractory')
            active = (k - self._last) >= self._ref
            base = p.v_0_mv + self.current
            v_new = base + (self.v - base) * self._em + self.g * self._cg
            g_new = self.g * self._eg
            self.v = torch.where(active, v_new, self.v)
            self.g = torch.where(active, g_new, self.g)
            # 2. threshold, gated by not-refractory as in Brian2
            spk = (self.v > p.v_th_mv) & active
            flat = torch.nonzero(spk.view(-1), as_tuple=False).squeeze(1)
            # 3. synapses and inputs, gated by not-refractory; 4. reset (order per input_order)
            if self.input_order == "brian2":
                self._deliver(k, flat, active & ~spk)
                self._reset(k, flat)
            else:
                self._reset(k, flat)
                self._deliver(k, flat, (k - self._last) >= self._ref)

    def _deliver(self, k: int, flat: torch.Tensor, gate: torch.Tensor) -> None:
        """Deliver spikes from step k - delay, queue this step's spikes, add Poisson and scheduled kicks.

        Only neurons where ``gate`` is true receive input (Brian2 drops input to refractory neurons).
        """
        p = self.params
        gate_flat = gate.view(-1)
        slot = k % self.delay_steps
        arriving = self._queue[slot]
        self._queue[slot] = flat
        if arriving.numel():
            self._propagate(arriving, gate_flat)
        if self._p_poisson is not None:
            hit = torch.rand(self.v.shape, generator=self._gen, device=self.device, dtype=self.dtype)
            self.v = self.v + ((hit < self._p_poisson) & gate).to(self.dtype) * p.w_poisson_mv
        kick = self._kicks.pop(k, None)
        if kick is not None:
            kick = kick[gate_flat[kick]]
            self.v.view(-1).index_add_(
                0, kick, torch.full(kick.shape, p.w_poisson_mv, dtype=self.dtype, device=self.device)
            )

    def _reset(self, k: int, flat: torch.Tensor) -> None:
        if not flat.numel():
            return
        vf, gf, lf = self.v.view(-1), self.g.view(-1), self._last.view(-1)
        vf[flat] = self.params.v_rst_mv
        gf[flat] = 0.0
        lf[flat] = k
        self._counts.view(-1).index_add_(0, flat, torch.ones_like(flat))
        self._events.append((np.full(flat.numel(), k, dtype=np.int64), flat.cpu().numpy()))

    # recording --------------------------------------------------------------------------------
    def _reset_recording(self) -> None:
        self._counts.zero_()
        self._events = []

    def spike_counts(self) -> np.ndarray:
        return self._counts.cpu().numpy().copy()

    def spike_events(self) -> SpikeEvents:
        steps = np.concatenate([np.empty(0, dtype=np.int64)] + [k for k, _ in self._events])
        flat = np.concatenate([np.empty(0, dtype=np.int64)] + [f for _, f in self._events])
        return SpikeEvents(flat // self.n_neurons, flat % self.n_neurons, steps)


class SyncFreeCSREngine(TorchCSREngine):
    """The torch CSR model stepped without host synchronisation (throughput option, docs/04 E1 item 5).

    Same model and Brian2 slot order as :class:`TorchCSREngine` (``input_order="brian2"``), with static
    shapes in every step: each step's spikes are listed with ``nonzero_static`` in ``max_spikes`` slots
    (all trials together) and the out-edges of the arriving list in ``max_edges`` slots; the delay ring
    holds these lists, indexed by a step counter on the device; the refractory state is a countdown;
    scheduled kicks come from a dense per-chunk buffer. The spike lists are read back once per
    ``chunk_steps`` steps, where a step that filled a capacity raises. With ``cuda_graph`` a full chunk
    is captured once and replayed; ``compile_step`` fuses the step's elementwise work (``torch.compile``).
    ``deterministic`` steps (and captures) under ``torch.use_deterministic_algorithms``: the scatter-add
    without atomics, so a row's states are bit-identical on a repeat and at any batch shape
    (docs/decisions/wp1-deterministic-step.md); it excludes ``compile_step``, whose deterministic form drops
    the recurrent input at batch > 1 (wp1-gpu-step-spread.md).
    ``weight_dtype`` stores the weights (float16 or bfloat16 halve them); v and g stay in ``dtype``.
    ``g_drive`` (batch, n) is added to g every step (the front end's filtered VPN input, written in place
    between chunks). Poisson rates are not supported (use scheduled input); ``refractory_free`` lists the
    neurons without a refractory period (as Poisson targets are in Shiu model.py line 92).
    """

    name = "torch_csr_syncfree"

    def __init__(
        self,
        weights: sp.csr_matrix,
        params: LIFParams,
        *,
        dt_ms: float,
        batch: int = 1,
        seed: int = 0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        weight_dtype: torch.dtype | None = None,
        max_spikes: int = 4096,
        max_edges: int = 1 << 20,
        chunk_steps: int = 100,
        cuda_graph: bool = False,
        compile_step: bool = False,
        deterministic: bool = False,
        refractory_free: np.ndarray | None = None,
    ):
        if compile_step and deterministic:
            raise ValueError("compile_step with deterministic algorithms is wrong at batch > 1")
        super().__init__(weights, params, dt_ms=dt_ms, batch=batch, seed=seed, device=device, dtype=dtype)
        self.deterministic = deterministic
        kw = {"device": self.device}
        b, n = self.batch, self.n_neurons
        if compile_step:
            self._step_into = torch.compile(self._step_into, dynamic=False, fullgraph=True)
        self._bn = b * n  # fill value of the spike lists
        if weight_dtype is not None:
            self._val = self._val.to(weight_dtype)
        self.max_spikes, self.max_edges, self.chunk_steps = max_spikes, max_edges, chunk_steps
        self.cuda_graph = cuda_graph and self.device.type == "cuda"
        self.g_drive = torch.zeros((b, n), dtype=dtype, **kw)
        self._rc = torch.zeros((b, n), dtype=torch.int32, **kw)  # refractory steps left
        if refractory_free is not None:
            self._ref[:, torch.as_tensor(refractory_free, dtype=torch.int64, device=self.device)] = 0
        self._ref32 = self._ref.to(torch.int32)
        self._ring = torch.full((self.delay_steps, max_spikes), self._bn, dtype=torch.int64, **kw)
        self._k = torch.zeros(1, dtype=torch.int64, **kw)
        self._edge_ids = torch.arange(max_edges, **kw)
        self._kick_buf = torch.zeros((chunk_steps, b * n), dtype=torch.bool, **kw)
        self._ev_steps = np.empty(0, dtype=np.int64)  # scheduled kicks: absolute steps (host, sorted)
        self._ev_pos = torch.empty(0, dtype=torch.int64, **kw)  # step * b * n + flat (device)
        self._rec = torch.full((chunk_steps, max_spikes), self._bn, dtype=torch.int64, **kw)
        self._rec_from = 0  # first chunk row not yet read back
        self._host_counts = np.zeros(b * n, dtype=np.int64)
        self._overflow = torch.zeros(1, dtype=torch.bool, **kw)
        self._graph: torch.cuda.CUDAGraph | None = None

    # drive ------------------------------------------------------------------------------------
    def _set_poisson(self, rate_hz: np.ndarray) -> None:
        raise NotImplementedError("SyncFreeCSREngine takes scheduled input, not Poisson rates")

    def _set_current(self, current_mv: np.ndarray) -> None:
        self.current.copy_(torch.as_tensor(current_mv, dtype=self.dtype, device=self.device))

    def _set_input_spikes(self, events: SpikeEvents) -> None:
        order = np.argsort(events.step, kind="stable")
        self._ev_steps = self.step_count + events.step[order]
        pos = self._ev_steps * self._bn + (events.trial * self.n_neurons + events.neuron)[order]
        self._ev_pos = torch.as_tensor(pos, device=self.device)
        self._fill_kicks(self.step_count - self.step_count % self.chunk_steps)

    def _fill_kicks(self, k0: int) -> None:
        """Dense kicks of the chunk starting at step ``k0`` (outside any captured graph)."""
        self._kick_buf.zero_()
        lo, hi = np.searchsorted(self._ev_steps, [k0, k0 + self.chunk_steps])
        if hi > lo:
            self._kick_buf.view(-1).index_fill_(0, self._ev_pos[lo:hi] - k0 * self._bn, True)

    # stepping ---------------------------------------------------------------------------------
    def _propagate_static(self, flat: torch.Tensor, gate_flat: torch.Tensor) -> None:
        """g[b, post] += w[pre, post] for each (b, pre) in the spike list ``flat`` (b * n + pre, filled
        with b x n), where gated. Spike j owns edge slots [cum[j] - len[j], cum[j])."""
        n, bn = self.n_neurons, self._bn
        pre = flat % n
        lens = torch.where(flat < bn, self._out_deg[pre], 0)
        cum = torch.cumsum(lens, 0)
        first = self._crow[pre] - cum + lens  # edge index of slot 0 for each spike
        base = flat - pre  # trial offset b * n
        e = self._edge_ids
        j = torch.searchsorted(cum, e, right=True).clamp_(max=self.max_spikes - 1)
        ok = e < cum[-1]
        edge = torch.where(ok, first[j] + e, 0)
        # unused slots add 0 to spread targets (one shared target would serialise the atomic adds)
        target = torch.where(ok, base[j] + self._col[edge], e % bn)
        self.g.view(-1).index_add_(0, target, self._val[edge].to(self.dtype) * (ok & gate_flat[target]))
        self._overflow |= cum[-1] > self.max_edges

    def _step_into(self, kick: torch.Tensor, rec: torch.Tensor) -> None:
        """One step with its row of kicks and of the spike record; in place on fixed tensors, so a chunk
        of them can be captured."""
        p = self.params
        self.g += self.g_drive
        self._rc.sub_(1).clamp_(min=0)
        active = self._rc == 0
        base = p.v_0_mv + self.current
        v_new = base + (self.v - base) * self._em + self.g * self._cg
        self.v.copy_(torch.where(active, v_new, self.v))
        self.g.copy_(torch.where(active, self.g * self._eg, self.g))
        spk = (self.v > p.v_th_mv) & active
        gate = active & ~spk
        flat = torch.nonzero_static(spk.view(-1), size=self.max_spikes, fill_value=self._bn).squeeze(1)
        self._overflow |= flat[-1] < self._bn  # a full list counts as an overflow
        slot = self._k % self.delay_steps
        arriving = self._ring.index_select(0, slot).squeeze(0)
        self._ring.index_copy_(0, slot, flat.unsqueeze(0))
        self._propagate_static(arriving, gate.view(-1))
        self.v += (kick.view(self.v.shape) & gate).to(self.dtype) * p.w_poisson_mv
        self.v.masked_fill_(spk, p.v_rst_mv)
        self.g.masked_fill_(spk, 0.0)
        self._rc.copy_(torch.where(spk, self._ref32, self._rc))
        rec.copy_(flat)
        self._k += 1

    def _chunk(self) -> None:
        for i in range(self.chunk_steps):
            self._step_into(self._kick_buf[i], self._rec[i])

    @torch.no_grad()
    def _advance(self, n_steps: int) -> None:
        if not self.deterministic:
            return self._advance_steps(n_steps)
        det = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            self._advance_steps(n_steps)
        finally:
            torch.use_deterministic_algorithms(det, warn_only=warn)

    def _advance_steps(self, n_steps: int) -> None:
        c = self.chunk_steps
        k, end = self.step_count, self.step_count + n_steps
        while k < end:
            if k % c == 0:
                self._fill_kicks(k)
            if k % c == 0 and end - k >= c and self.cuda_graph:
                if self._graph is None:
                    self._capture()
                self._graph.replay()
                k += c
            else:
                self._step_into(self._kick_buf[k % c], self._rec[k % c])
                k += 1
            if k % c == 0:
                self._read_back(k, c)

    def _capture(self) -> None:
        """Capture one chunk. Warm-up on a side stream first; state is restored after both."""
        state = [self.v, self.g, self._rc, self._ring, self._k, self._rec, self._overflow]
        saved = [t.clone() for t in state]
        s = torch.cuda.Stream(self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            self._chunk()
        torch.cuda.current_stream(self.device).wait_stream(s)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._chunk()
        for t, x in zip(state, saved, strict=True):
            t.copy_(x)

    def _read_back(self, k: int, upto: int) -> None:
        """Move the spike lists of chunk rows [rec_from, upto) to the host (one synchronisation); ``k``
        is the step after row ``upto - 1``."""
        if bool(self._overflow):
            raise RuntimeError(f"spike or edge capacity exceeded ({self.max_spikes}, {self.max_edges})")
        rows = self._rec[self._rec_from : upto].cpu().numpy()
        r, j = np.nonzero(rows < self._bn)
        flat = rows[r, j]
        self._events.append((k - upto + self._rec_from + r, flat))
        self._host_counts += np.bincount(flat, minlength=self._bn)
        self._rec_from = upto % self.chunk_steps

    # recording --------------------------------------------------------------------------------
    def _pending(self) -> None:
        upto = self.step_count % self.chunk_steps
        if upto > self._rec_from:
            self._read_back(self.step_count, upto)

    def _reset_recording(self) -> None:
        self._pending()
        self._host_counts[:] = 0
        self._events = []

    def spike_counts(self) -> np.ndarray:
        self._pending()
        return self._host_counts.reshape(self.batch, self.n_neurons).copy()

    def spike_events(self) -> SpikeEvents:
        self._pending()
        return super().spike_events()
