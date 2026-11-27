"""The HM-c command stages (docs/05 sections 6.3 and 6.7): one copy for the twin, the teacher and the readout.

numpy only, so the simulator's Python imports it too. HM-c: v_y = kappa_c omega. Saturation [stand-in,
open for the PI]: omega is kept (up to v_cap / kappa_c) and v_x is cut so that ||(v_x, v_y)|| <= v_cap,
which keeps v_y = kappa_c omega at the cap; docs/05 6.7 as written scales (v_x, v_y) by
v_cap / ||(v_x, v_y)|| and so breaks HM-c there. Smoothing: c_k = c_(k-1) + min(1, T / tau_cmd)(raw -
c_(k-1)).
"""

from __future__ import annotations

import numpy as np

V_CAP = 0.4  # m/s, the platform's design maximum (docs/05 6.7)
TAU_CMD = 0.040  # s (docs/05 6.7) [design]
KAPPA_C = 0.25  # m [placeholder: the fly's slope, docs/05 6.3, unregistered]


def hm_c(cmd) -> np.ndarray:
    """(..., 2) commands (v_x, omega) to twists (..., 3) (v_x, v_y, omega) with v_y = kappa_c omega."""
    cmd = np.asarray(cmd, dtype=float)
    return np.stack([cmd[..., 0], KAPPA_C * cmd[..., 1], cmd[..., 1]], -1)


def saturate(cmd) -> np.ndarray:
    """(v_x, omega) with |kappa_c omega| <= v_cap and v_x cut so that ||(v_x, kappa_c omega)|| <= v_cap."""
    cmd = np.asarray(cmd, dtype=float)
    om = np.clip(cmd[..., 1], -V_CAP / KAPPA_C, V_CAP / KAPPA_C)
    vmax = np.sqrt(np.maximum(V_CAP**2 - (KAPPA_C * om) ** 2, 0.0))
    return np.stack([np.clip(cmd[..., 0], -vmax, vmax), om], -1)


def smooth(prev, raw, period: float) -> np.ndarray:
    """First-order smoothing with gain min(1, period / tau_cmd)."""
    prev = np.asarray(prev, dtype=float)
    return prev + min(1.0, period / TAU_CMD) * (np.asarray(raw, dtype=float) - prev)
