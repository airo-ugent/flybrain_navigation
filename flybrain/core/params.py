"""Shiu et al. 2024 LIF parameters, shared by every engine (docs/04 E1, docs/06 section 2.1).

Source: ``data/raw/shiu_model/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960/model.py`` (MIT,
``philshiu/Drosophila_brain_model``), pinned in ``data/manifests/shiu_model.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import floor

#: Shiu's model.py never sets ``defaultclock.dt``, so it runs at the Brian2 default of 0.1 ms.
SHIU_DT_MS: float = 0.1


@dataclass(frozen=True)
class LIFParams:
    """LIF neuron and synapse constants of the Shiu et al. 2024 whole-brain model.

    All values are copied from ``model.py`` at commit 91bdd1e7 (``default_params``, lines 15 to 53),
    in mV, ms and Hz:

    - ``v_0_mv`` resting potential, line 22; ``v_rst_mv`` reset potential, line 23; ``v_th_mv``
      threshold, line 24 (Kakaria and de Bivort 2017).
    - ``t_mbr_ms`` membrane time constant, line 25.
    - ``tau_ms`` synaptic decay of the conductance-like variable g, line 28 (Juergensen et al.).
    - ``t_rfc_ms`` refractory period, line 31 (Lazar et al.); during it v and g are frozen
      (``unless refractory``, lines 45 to 46), the threshold is disabled, and Brian2 discards synaptic
      and Poisson input to them (also in the spike step itself).
    - ``t_dly_ms`` one homogeneous synaptic delay, line 34 (Paul et al. 2015), applied on line 175.
    - ``w_syn_mv`` weight per synapse, line 37: the one global gain of the weight rule
      ``w = count x sign x w_syn`` (line 183, column ``Excitatory x Connectivity``).
    - ``r_poi_hz`` default Poisson input rate, line 39; ``f_poi`` Poisson weight factor, line 41.
      Poisson events add ``w_syn x f_poi`` straight to v (lines 85 to 91), and Poisson targets get a
      zero refractory period (line 92), as in both engines.

    Dynamics (lines 44 to 52): ``dv/dt = (v_0 - v + g) / t_mbr``, ``dg/dt = -g / tau``, spike when
    ``v > v_th``, then ``v = v_rst`` and ``g = 0``; a presynaptic spike adds w to the postsynaptic g after
    the delay (line 175). Integration is Brian2's exact ``linear`` method (line 163).
    """

    v_0_mv: float = -52.0
    v_rst_mv: float = -52.0
    v_th_mv: float = -45.0
    t_mbr_ms: float = 20.0
    tau_ms: float = 5.0
    t_rfc_ms: float = 2.2
    t_dly_ms: float = 1.8
    w_syn_mv: float = 0.275
    r_poi_hz: float = 150.0
    f_poi: float = 250.0

    @property
    def w_poisson_mv(self) -> float:
        """Jump of v per Poisson input event (``w_syn x f_poi``, model.py line 90)."""
        return self.w_syn_mv * self.f_poi


def steps_for(duration_ms: float, dt_ms: float) -> int:
    """A duration in whole steps, rounded to nearest (docs/04 E1 item 1: 1.8 and 2.2 ms are 2 steps at 1 ms).

    Used for the synaptic delay and run lengths; the refractory period uses
    :func:`refractory_steps_for`, which follows Brian2's floor.

    The 1e-9 guard keeps 2.2 / 0.1 = 22.000000000000004 at 22, matching Brian2's own step counting.
    """
    if dt_ms <= 0:
        raise ValueError("dt_ms must be positive")
    return round(duration_ms / dt_ms + 1e-9)


def refractory_steps_for(duration_ms: float, dt_ms: float) -> int:
    """A refractory period in whole steps, floored as Brian2 does.

    Brian2 tests ``timestep(t - lastspike, dt) >= timestep(rfc, dt)`` with
    ``timestep(x, dt) = floor(x / dt + 1e-3)`` (neurongroup.py line 223), so the period is floored with
    a small fudge rather than rounded: 22, 4 and 2 steps at dt 0.1, 0.5 and 1 ms (same as
    :func:`steps_for`), but 5 rather than 6 at 0.4 ms.
    """
    if dt_ms <= 0:
        raise ValueError("dt_ms must be positive")
    return floor(duration_ms / dt_ms + 1e-3)
