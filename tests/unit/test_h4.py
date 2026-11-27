"""H4 with known answers: the power simulation against the noncentral t, the IL-N5 and IL-N6 readout on
the DAgger schedule, the design table and its Latin square (docs/04 E7)."""

import itertools

import numpy as np
import pytest
import torch

from analysis import h4_design as h4
from analysis import power
from baselines import il_core
from baselines.common import gru_params
from flybrain.readout.ridge import refit


def test_simulated_mdc_matches_the_noncentral_t():
    for v_trial, v_sd, n_seeds, n_courses in (
        (0.01, 0.0, 3, 10),
        (0.004, 0.001, 3, 10),
        (0.01, 0.002, 5, 20),
    ):
        sim = power.mdc(0.02, v_trial, 0.003, v_sd, n_seeds=n_seeds, n_courses=n_courses, n_sim=40000)
        assert sim == pytest.approx(power.mdc_exact(v_trial, v_sd, n_seeds=n_seeds, n_courses=n_courses),
                                    rel=0.03)  # fmt: skip


def test_course_and_seed_intercepts_cancel_and_mdc_scales_with_sd():
    base = power.mdc(0.0, 0.01, 0.0, 0.001, n_sim=5000)
    assert power.mdc(0.5, 0.01, 0.3, 0.001, n_sim=5000) == pytest.approx(base, rel=1e-9)
    assert power.mdc(0.0, 0.04, 0.0, 0.004, n_sim=5000) == pytest.approx(2 * base, rel=1e-9)
    assert power.mdc(0.0, 0.01, 0.0, 0.001, n_sim=5000, seed=1) != base  # the seed is registered, not inert


def test_simulated_power_at_the_mdc_is_eighty_percent():
    c = power.mdc_exact(0.01, 0.001)
    est, se = power.simulate(0.02, 0.01, 0.003, 0.001, n_seeds=3, n_courses=10, n_sim=40000, seed=7)
    t_crit = power.stats.t.ppf(1 - power.ALPHA, 4)
    assert np.mean((c + est) / se > t_crit) == pytest.approx(0.8, abs=0.01)
    assert np.mean(est / se > t_crit) == pytest.approx(power.ALPHA, abs=0.005)  # size under the null


def test_dagger_recovers_a_planted_readout_and_aggregates_rounds():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(20, 2))
    rounds = []
    for r in range(3):
        x = rng.normal(size=(800, 20)) * 3
        y = x @ w + 0.5 + 0.01 * rng.normal(size=(800, 2))
        rounds.append((x, y, np.repeat(np.arange(8) + 8 * r, 100)))
    fits = il_core.dagger(rounds)
    assert len(fits) == 3
    for m in fits:
        x = rng.normal(size=(100, 20))
        assert np.allclose(((x - m["mu"]) / m["sd"]) @ m["W"] + m["b"], x @ w + 0.5, atol=0.05)
    both = refit(*(np.concatenate(a) for a in zip(*rounds[:2], strict=True)))
    assert all(np.array_equal(fits[1][k], both[k]) for k in both)


def test_median_instance_is_the_lower_median():
    assert il_core.median_instance({"a": 0.3, "b": 0.1, "c": 0.2}) == "c"
    assert il_core.median_instance({"N5-a9f549": -0.060, "N5-695045": -0.070}) == "N5-695045"


def test_gru_parameter_count_matches_torch_the_modules_and_the_design_totals():
    import baselines.ppo_gru as ppo
    from baselines import il_gru

    for n_in, h in ((70, 11), (1448, 202), (5, 3)):
        mods = (torch.nn.GRU(n_in, h), torch.nn.Linear(h, 2))
        assert gru_params(n_in, h) == sum(p.numel() for m in mods for p in m.parameters())
    table = h4.arms(1316)
    params = {a["arm"]: a["params"] for a in table}
    assert params["core-IL"] == 2 * 1317 and params["GRU-IL"] == 2763 and params["GRU-RL"] == 2765
    assert params["GRU-IL"] == sum(p.numel() for p in il_gru.Net(70, 11).parameters())
    assert params["GRU-RL"] == params["PPO-GRU-fv"] == ppo.ActorCritic(4160, 9, "matched", 0).actor_params()
    assert params["PPO-GRU-std"] == ppo.ActorCritic(1442, 9, "standard", 0).actor_params()
    t = h4.totals(table)
    assert t["real_trials"] == 6 * 3 * 10 + 10  # docs/04 robot ledger: six arms x 3 seeds x 10 courses + 10


@pytest.mark.parametrize("n", [4, 7, 19])
def test_williams_square_is_latin_and_carryover_balanced(n):
    sq = h4.williams(n)
    assert all(sorted(r) == list(range(n)) for r in sq)
    assert all(sorted(c) == list(range(n)) for c in sq[:n].T)
    pairs = np.zeros((n, n), int)
    for r in sq:
        for a, b in itertools.pairwise(r):
            pairs[a, b] += 1
    off = ~np.eye(n, dtype=bool)
    assert (pairs[off] == len(sq) // n).all()


def test_schedule_runs_every_robot_policy_once_per_course():
    table = h4.arms(1316)
    sched = h4.schedule(table, seed=0)
    assert [c["env"] for c in sched] == ["A"] * 5 + ["B"] * 5
    pol = sorted(p for c in sched[:1] for p in c["order"])
    assert len(pol) == 19 and all(sorted(c["order"]) == pol for c in sched)
    assert len({tuple(c["order"]) for c in sched}) == 10 and h4.schedule(table, seed=0) == sched


def test_the_ten_rows_run_are_not_balanced():
    """What the design record claims of the schedule actually run: every policy once per course and at most
    once per position, but each position holds 10 of the 19 policies and first-order carryover is not
    balanced (ten rows of a 38-row square)."""
    sched = h4.schedule(h4.arms(1316), seed=0)
    pol = sorted(sched[0]["order"])
    idx = np.array([[pol.index(q) for q in c["order"]] for c in sched])
    assert all(len(set(col)) == 10 for col in idx.T)  # 10 of 19 policies per position, none twice
    pairs = np.zeros((19, 19), int)
    for r in idx:
        for a, b in itertools.pairwise(r):
            pairs[a, b] += 1
    off = pairs[~np.eye(19, dtype=bool)]
    assert off.min() == 0 and off.max() == 2
