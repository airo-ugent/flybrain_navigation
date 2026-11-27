"""H4 power by simulation of the mixed model (docs/04 E7 "Power"): the minimum detectable contrast (MDC) of
delta(GRU) - delta(core) at 80% power, one-sided alpha 0.05, with delta = pSPL(twin) - pSPL(real) per arm.

Per-trial pSPL = arm x domain mean + course (within environment; the twin is the same course) + seed
(nested in arm) + seed x domain + trial noise. Each of n_seeds seeds per arm runs once on each of n_courses
courses in each domain. The test is the balanced design's seed stratum: per seed the drop d = mean over
courses (twin - real), the contrast the difference of the two arms' mean d, t with 2(n_seeds - 1) degrees
of freedom; for this balanced design it is the mixed model's test of the contrast when the seed-by-domain
variance estimate is positive [design]. Course and seed intercepts cancel in d.

The data are drawn once at a contrast of zero; the contrast shifts every estimate by the same amount, so
simulation i rejects at contrast c exactly when c > t_crit se_i - est_i, and the MDC is the POWER
quantile of that threshold over simulations (common random numbers, exact for the simulation).
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats

ALPHA, POWER, BAR = 0.05, 0.8, 0.1  # one-sided alpha, power, the docs/04 bar in pSPL


def simulate(
    var_course: float,
    var_trial: float,
    var_seed: float,
    var_seed_domain: float,
    *,
    n_seeds: int,
    n_courses: int,
    n_sim: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """(est, se) of the contrast per simulation, data drawn at a true contrast of zero."""
    rng = np.random.default_rng(seed)
    sd = np.sqrt([var_course, var_seed, var_seed_domain, var_trial])
    course = rng.standard_normal((n_sim, 1, 1, n_courses, 1)) * sd[0]
    icpt = rng.standard_normal((n_sim, 2, n_seeds, 1, 1)) * sd[1]
    seed_dom = rng.standard_normal((n_sim, 2, n_seeds, 1, 2)) * sd[2]
    trial = rng.standard_normal((n_sim, 2, n_seeds, n_courses, 2)) * sd[3]
    y = course + icpt + seed_dom + trial  # (sim, arm, seed, course, domain: twin, real)
    d = (y[..., 0] - y[..., 1]).mean(-1)  # per-seed drop (sim, arm, seed)
    est = d[:, 1].mean(1) - d[:, 0].mean(1)  # arm 1 (GRU) minus arm 0 (core)
    pooled = d.var(2, ddof=1).mean(1)
    return est, np.sqrt(pooled * 2 / n_seeds)


def mdc(
    var_course: float,
    var_trial: float,
    var_seed: float,
    var_seed_domain: float,
    *,
    n_seeds: int = 3,
    n_courses: int = 10,
    n_sim: int = 20000,
    seed: int = 0,
) -> float:
    """Minimum detectable contrast in pSPL at POWER (one-sided ALPHA), by simulation."""
    est, se = simulate(
        var_course,
        var_trial,
        var_seed,
        var_seed_domain,
        n_seeds=n_seeds,
        n_courses=n_courses,
        n_sim=n_sim,
        seed=seed,
    )
    t_crit = stats.t.ppf(1 - ALPHA, 2 * (n_seeds - 1))
    return float(np.quantile(t_crit * se - est, POWER))


def mdc_exact(var_trial: float, var_seed_domain: float, *, n_seeds: int = 3, n_courses: int = 10) -> float:
    """The same MDC from the noncentral t (the known answer the simulation must reproduce)."""
    df = 2 * (n_seeds - 1)
    se = np.sqrt(2 * (2 * var_seed_domain + 2 * var_trial / n_courses) / n_seeds)
    t_crit = stats.t.ppf(1 - ALPHA, df)
    return float(optimize.brentq(lambda c: stats.nct.sf(t_crit, df, c / se) - POWER, 0.0, 100 * se + 1e-9))
