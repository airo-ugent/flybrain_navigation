"""Information retained, I_ego, cross-modal transfer, robustness without refit, navigation, detection
and compute metrics (qRTF, latency, cost, energy) (docs/06 section 2.1).
"""

from flybrain.readout.ridge import information_retained  # docs/06 section 2.1 places it here

__all__ = ["information_retained"]
