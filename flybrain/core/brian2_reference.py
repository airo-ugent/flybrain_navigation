"""Brian2 reference engine: the Shiu et al. 2024 model as published (docs/04 E1, docs/06 section 2.1).

Mirrors ``create_model`` and ``poi`` in the pinned Shiu ``model.py`` (commit 91bdd1e7, lines 129 to 188
and 58 to 106): the same equations, threshold, reset string, refractory variable ``rfc``, exact
``linear`` integration, one homogeneous delay and ``w = count x sign x w_syn``. Two deliberate
differences, neither of which changes the dynamics:

- Poisson drive uses one PoissonGroup with per-neuron rates and one-to-one synapses ``v += w_syn x f_poi``
  instead of one PoissonInput (N = 1) per target neuron. Both give each target an independent
  Bernoulli(rate x dt) kick per step, applied in the ``synapses`` slot before the reset.
- ``batch`` trials are block-diagonal copies of the network in one NeuronGroup, so trials run in one
  Brian2 network instead of one joblib process each.

The default dt is 0.1 ms (Shiu never sets ``defaultclock.dt``). Brian2 is in the optional ``reference``
extra; it is imported on construction only.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from flybrain.core.engine import Engine, SpikeEvents
from flybrain.core.params import SHIU_DT_MS, LIFParams

# model.py lines 44 to 52, plus a constant drive term I_ext (zero reproduces Shiu exactly).
_EQS = """
dv/dt = (v_0 - v + g + I_ext) / t_mbr : volt (unless refractory)
dg/dt = -g / tau                      : volt (unless refractory)
I_ext                                 : volt
rfc                                   : second
"""
_THRESHOLD = "v > v_th"
_RESET = "v = v_rst; w = 0; g = 0 * mV"  # verbatim; 'w = 0' only assigns a temporary in Brian2


class Brian2ReferenceEngine(Engine):
    name = "brian2_reference"

    def __init__(
        self,
        weights,
        params: LIFParams,
        *,
        dt_ms: float = SHIU_DT_MS,
        batch: int = 1,
        seed: int = 0,
        codegen_target: str = "numpy",
    ):
        super().__init__(weights, params, dt_ms, batch, seed)
        import brian2 as b2

        self._b2 = b2
        b2.prefs.codegen.target = codegen_target
        b2.seed(self.seed)
        mV, ms, Hz = b2.mV, b2.ms, b2.Hz
        p, n, b = params, self.n_neurons, self.batch
        total = n * b

        self._clock = b2.Clock(dt=dt_ms * ms)
        ns: dict[str, Any] = {
            "v_0": p.v_0_mv * mV,
            "v_rst": p.v_rst_mv * mV,
            "v_th": p.v_th_mv * mV,
            "t_mbr": p.t_mbr_ms * ms,
            "tau": p.tau_ms * ms,
            "w_poi": p.w_poisson_mv * mV,
        }
        neu = b2.NeuronGroup(
            total,
            model=_EQS,
            method="linear",
            threshold=_THRESHOLD,
            reset=_RESET,
            refractory="rfc",
            namespace=ns,
            clock=self._clock,
            name="neurons",
        )
        neu.v = p.v_0_mv * mV
        neu.g = 0 * mV
        neu.rfc = p.t_rfc_ms * ms

        syn = b2.Synapses(
            neu, neu, "w : volt", on_pre="g += w", delay=p.t_dly_ms * ms, clock=self._clock, name="synapses"
        )
        coo = weights.tocoo()
        offs = np.repeat(np.arange(b, dtype=np.int64) * n, coo.nnz)
        if coo.nnz:
            syn.connect(
                i=np.tile(coo.row.astype(np.int64), b) + offs, j=np.tile(coo.col.astype(np.int64), b) + offs
            )
            syn.w = np.tile(coo.data * p.w_syn_mv, b) * mV
        else:
            syn.active = False  # Brian2 refuses a Synapses object without synapses

        poi = b2.PoissonGroup(total, rates=np.zeros(total) * Hz, clock=self._clock, name="poisson")
        poi_syn = b2.Synapses(
            poi, neu, on_pre="v += w_poi", namespace=ns, clock=self._clock, name="poisson_syn"
        )
        poi_syn.connect(j="i")
        gen = b2.SpikeGeneratorGroup(
            total, np.array([], dtype=int), np.array([]) * ms, clock=self._clock, name="gen"
        )
        gen_syn = b2.Synapses(gen, neu, on_pre="v += w_poi", namespace=ns, clock=self._clock, name="gen_syn")
        gen_syn.connect(j="i")
        mon = b2.SpikeMonitor(neu, name="spikes")

        self._neu, self._poi, self._gen, self._mon = neu, poi, gen, mon
        self._net = b2.Network(neu, syn, poi, poi_syn, gen, gen_syn, mon)
        self._count0 = np.zeros(total, dtype=np.int64)
        self._event0 = 0

    # drive ------------------------------------------------------------------------------------
    def _set_poisson(self, rate_hz: np.ndarray) -> None:
        b2 = self._b2
        flat = rate_hz.reshape(-1)
        self._poi.rates = flat * b2.Hz
        rfc = np.full(flat.shape, self.params.t_rfc_ms)
        rfc[flat > 0] = 0.0  # model.py line 92
        self._neu.rfc = rfc * b2.ms

    def _set_current(self, current_mv: np.ndarray) -> None:
        self._neu.I_ext = current_mv.reshape(-1) * self._b2.mV

    def _set_input_spikes(self, events: SpikeEvents) -> None:
        b2 = self._b2
        idx = events.trial * self.n_neurons + events.neuron
        steps = self.step_count + events.step
        order = np.lexsort((idx, steps))
        self._gen.set_spikes(idx[order], (steps[order] * self.dt_ms) * b2.ms)

    # stepping ---------------------------------------------------------------------------------
    def _advance(self, n: int) -> None:
        self._net.run(n * self.dt_ms * self._b2.ms)
        done = round(float(self._clock.t / self._b2.ms) / self.dt_ms)
        if done != self.step_count + n:
            raise RuntimeError(f"Brian2 clock at step {done}, expected {self.step_count + n}")

    # recording --------------------------------------------------------------------------------
    def _reset_recording(self) -> None:
        self._count0 = np.asarray(self._mon.count[:], dtype=np.int64).copy()
        self._event0 = int(self._mon.num_spikes)

    def spike_counts(self) -> np.ndarray:
        c = np.asarray(self._mon.count[:], dtype=np.int64) - self._count0
        return c.reshape(self.batch, self.n_neurons)

    def spike_events(self) -> SpikeEvents:
        i = np.asarray(self._mon.i[:], dtype=np.int64)[self._event0 :]
        t_ms = np.asarray(self._mon.t[:] / self._b2.ms)[self._event0 :]
        steps = np.rint(t_ms / self.dt_ms).astype(np.int64)
        return SpikeEvents(i // self.n_neurons, i % self.n_neurons, steps)
