"""IL-N5 and IL-N6 (docs/04 sections 1.4 and 1.6; docs/05 sections 6.4 and 6.6): the core's 2(N_DN + 1)-
parameter readout W'x + b, a residual on u_goal, fitted on the DAgger schedule. x is the DN-pool features of
the median N5 instance (IL-N5) or the N6 vector (IL-N6); the label is y - u_goal.

The schedule: a fit on teacher data, then ROUNDS rounds of EPISODES_PER_ROUND learner rollouts, each
labelled by the teacher and aggregated with all earlier data before the refit (Ross et al. 2011). In
open-loop form only the teacher round exists (stored labels); the closed-loop rounds need the twin's
rollouts. Each fit is RO-lin's ``ridge.refit`` (the closed-loop bundle's): lambda by the inner
scene-block rule, then one ridge on all samples.
"""

from __future__ import annotations

import numpy as np

from flybrain.readout.ridge import refit

ROUNDS, EPISODES_PER_ROUND = 3, 20  # docs/04 1.4


def dagger(rounds: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> list[dict]:
    """One readout per round on the aggregate of that round and every earlier one; rounds are (x, y, blocks)
    with block ids distinct across rounds, the teacher round first."""
    fits = []
    for k in range(len(rounds)):
        x, y, blocks = (np.concatenate(a) for a in zip(*rounds[: k + 1], strict=True))
        fits.append(refit(x, y, blocks))
    return fits


def median_instance(scores: dict[str, float]) -> str:
    """The median instance by score; the lower median for an even count [design]."""
    names = sorted(scores, key=lambda n: (scores[n], n))
    return names[(len(names) - 1) // 2]
