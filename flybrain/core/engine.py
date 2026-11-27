"""One stepping API for every LIF engine (docs/06 section 2.1, docs/04 E1).

An engine holds ``batch`` independent copies (trials) of one network built from a weight matrix in CSR
form. Rows are presynaptic and columns postsynaptic neurons; entries are signed synapse counts
(``count x sign``), and the one global gain ``LIFParams.w_syn_mv`` turns them into mV
(Shiu et al. 2024 weight rule). Each step:

1. integrates v and g exactly over dt for neurons that are not refractory;
2. emits a spike where ``v > v_th`` and the neuron is not refractory;
3. delivers spikes emitted ``delay_steps`` steps earlier (``g += w``), adds Poisson and scheduled
   input kicks to v;
4. resets neurons that spiked this step (``v = v_rst``, ``g = 0``).

This is Brian2's slot order (groups, thresholds, synapses, resets), so the torch engine can match the
Brian2 reference spike for spike at the same dt when given the same input events.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import scipy.sparse as sp

from flybrain.core.params import LIFParams


@dataclass(frozen=True)
class SpikeEvents:
    """Recorded spikes as flat arrays: trial index, neuron index and step index (absolute)."""

    trial: np.ndarray
    neuron: np.ndarray
    step: np.ndarray

    def __len__(self) -> int:
        return int(self.neuron.size)


def qrtf(wall_s: float, model_ms: float, s: float = 1.0) -> float:
    """Quotient of real-time factor: wall-clock seconds over simulated seconds.

    ``s`` is the time-scaling factor of docs/05 section 1.2 (one model ms stands for ``s`` ms of robot
    time); with ``s = 1`` this is wall-clock over model time. qRTF <= 1 is real time.
    """
    if model_ms <= 0:
        raise ValueError("model_ms must be positive")
    return wall_s / (model_ms * s / 1000.0)


def as_signed_csr(weights) -> sp.csr_matrix:
    """Validate and canonicalise a square pre x post weight matrix of signed synapse counts.

    ``weights`` is a matrix (sparse or dense, presynaptic rows) or a loaded graph with a ``to_csr``
    method (``flybrain.connectome.ConnectomeGraph``), which is read as
    ``to_csr(values="weight", orientation="pre_post")`` so the orientation cannot be confused.
    """
    to_csr = getattr(weights, "to_csr", None)
    if callable(to_csr):
        weights = to_csr(values="weight", orientation="pre_post", dtype=np.float64)
    w = sp.csr_matrix(weights, dtype=np.float64)
    if w.shape[0] != w.shape[1]:
        raise ValueError(f"weights must be square (pre x post), got {w.shape}")
    w.sum_duplicates()
    w.eliminate_zeros()
    w.sort_indices()
    if not np.all(np.isfinite(w.data)):
        raise ValueError("weights contain non-finite entries")
    return w


class Engine:
    """LIF engine base with the common stepping API.

    Construct with :meth:`from_graph`; set drive with :meth:`set_input`; advance with :meth:`step`;
    read :meth:`spike_counts`, :meth:`rates_hz` and :meth:`spike_events` over the recording window
    opened by the last :meth:`reset_recording` (or construction). :attr:`wall_s` accumulates the
    wall-clock time spent in :meth:`step`, and :meth:`qrtf` reports it over model time. Subclasses
    implement ``_set_poisson``, ``_set_current``, ``_set_input_spikes``, ``_advance``,
    ``_reset_recording``, ``spike_counts`` and ``spike_events``.
    """

    name: ClassVar[str]

    def __init__(self, weights: sp.csr_matrix, params: LIFParams, dt_ms: float, batch: int, seed: int):
        if dt_ms <= 0:
            raise ValueError("dt_ms must be positive")
        if batch < 1:
            raise ValueError("batch must be >= 1")
        self.weights = weights
        self.params = params
        self.dt_ms = float(dt_ms)
        self.batch = int(batch)
        self.seed = int(seed)
        self.n_neurons = int(weights.shape[0])
        self.step_count = 0
        self.wall_s = 0.0
        self._rec_start_step = 0
        self._wall_at_rec_start = 0.0

    @classmethod
    def from_graph(cls, weights, params: LIFParams | None = None, **kwargs) -> Engine:
        """Build the engine from a pre x post matrix of signed synapse counts, or a ConnectomeGraph.

        ``kwargs`` are the subclass's keyword arguments (``dt_ms``, ``batch``, ``seed`` and its own).
        """
        return cls(as_signed_csr(weights), params or LIFParams(), **kwargs)

    # drive ------------------------------------------------------------------------------------
    def set_input(
        self,
        *,
        poisson_rate_hz: np.ndarray | None = None,
        current_mv: np.ndarray | None = None,
        input_spikes: SpikeEvents | None = None,
    ) -> None:
        """Set the drive; arguments left as None keep their previous value.

        - ``poisson_rate_hz``: shape (n,) or (batch, n). Each step a neuron with rate r receives a kick
          of ``w_syn x f_poi`` on v with probability ``r x dt`` (Shiu's PoissonInput with N = 1).
          Neurons with r > 0 get no refractory period (Shiu's Poisson targets).
        - ``current_mv``: constant drive, shape (n,) or (batch, n), in mV of steady-state
          depolarisation: ``dv/dt = (v_0 - v + g + I) / t_mbr`` (the docs/06 constant-current
          background; zero in the Shiu model).
        - ``input_spikes``: scheduled kicks of ``w_syn x f_poi`` on v; ``step`` is relative to the
          current step (0 = the next step taken). Replaces any kicks not yet delivered.
        """
        if poisson_rate_hz is not None:
            rate = self._broadcast(poisson_rate_hz, "poisson_rate_hz")
            if np.any(rate < 0) or np.any(rate * self.dt_ms / 1000.0 > 1.0):
                raise ValueError("poisson_rate_hz must lie in [0, 1000 / dt_ms]")
            self._set_poisson(rate)
        if current_mv is not None:
            self._set_current(self._broadcast(current_mv, "current_mv"))
        if input_spikes is not None:
            ev = SpikeEvents(
                np.asarray(input_spikes.trial, dtype=np.int64),
                np.asarray(input_spikes.neuron, dtype=np.int64),
                np.asarray(input_spikes.step, dtype=np.int64),
            )
            if len(ev) and (
                ev.step.min() < 0
                or ev.trial.min() < 0
                or ev.trial.max() >= self.batch
                or ev.neuron.min() < 0
                or ev.neuron.max() >= self.n_neurons
            ):
                raise ValueError("input_spikes out of range")
            self._set_input_spikes(ev)

    def _broadcast(self, x: np.ndarray, what: str) -> np.ndarray:
        a = np.asarray(x, dtype=np.float64)
        if a.shape == (self.n_neurons,):
            a = np.broadcast_to(a, (self.batch, self.n_neurons))
        if a.shape != (self.batch, self.n_neurons):
            raise ValueError(f"{what} must have shape (n,) or (batch, n)")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{what} must be finite")
        return np.array(a, dtype=np.float64, copy=True)

    # stepping ---------------------------------------------------------------------------------
    def step(self, n: int = 1) -> None:
        """Advance every trial by ``n`` steps of ``dt_ms``."""
        if n < 0:
            raise ValueError("n must be >= 0")
        if n == 0:
            return
        t0 = time.perf_counter()
        self._advance(int(n))
        self.wall_s += time.perf_counter() - t0
        self.step_count += int(n)

    @property
    def t_ms(self) -> float:
        return self.step_count * self.dt_ms

    # recording --------------------------------------------------------------------------------
    def reset_recording(self) -> None:
        """Open a new recording window at the current step (e.g. after a warm-up)."""
        self._rec_start_step = self.step_count
        self._wall_at_rec_start = self.wall_s
        self._reset_recording()

    @property
    def recorded_ms(self) -> float:
        return (self.step_count - self._rec_start_step) * self.dt_ms

    def rates_hz(self) -> np.ndarray:
        """Mean rate per trial and neuron over the recording window, shape (batch, n)."""
        if self.recorded_ms <= 0:
            raise RuntimeError("empty recording window")
        return self.spike_counts() / (self.recorded_ms / 1000.0)

    def qrtf(self, *, window: bool = False) -> float:
        """Wall-clock over model time for all steps so far, or for the recording window only.

        One engine steps ``batch`` trials at once, so this is the cost of the whole batch.
        """
        if window:
            return qrtf(self.wall_s - self._wall_at_rec_start, self.recorded_ms)
        return qrtf(self.wall_s, self.t_ms)
