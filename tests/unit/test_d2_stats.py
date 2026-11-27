"""D2 pilot statistics with known answers: SESOI, reliability, target variance, handicap, classes, forecast
(docs/04 section 1.2 and E3)."""

import numpy as np
import pytest

from analysis import directional as dr
from analysis import handicap as hc
from analysis import reliability as rl
from analysis import sesoi as se
from analysis.rank_test import effect, holm, lower_p, rank_p
from flybrain.readout.ridge import fit, predict, r2


def test_sesoi_planted_gap_floor_and_n6_fallback():
    d = se.sesoi({"N1": 0.30, "N3c": 0.25}, n5_median=0.10, i_n6=0.5)
    assert d["delta"] == pytest.approx(0.04) and d["best_rung"] == "N1" and d["branch"] == "best rung"
    assert se.sesoi({"N1": 0.12}, 0.10, 0.5)["delta"] == pytest.approx(0.01)  # 0.004 floored
    d = se.sesoi({"N1": 0.05, "N3c": 0.08}, 0.10, 0.6)
    assert d["delta"] == pytest.approx(0.1) and d["branch"] == "N6"
    assert se.sesoi({"N1": 0.05}, 0.10, 0.0)["delta"] == pytest.approx(0.01)


def test_split_half_noise_gives_the_expected_episode_count_and_replay():
    rng = np.random.default_rng(0)
    sigma, n = 0.0025 * np.sqrt(60), 40  # episode noise SD; target 0.25 x 0.01 needs 60 episodes
    d = rng.normal(0.0, 0.05, (4000, 1)) + rng.normal(0.0, sigma, (4000, n))  # instance offsets + noise
    noise = dr.split_half_noise_sd(d[:, : n // 2].mean(1), d[:, n // 2 :].mean(1))
    assert noise == pytest.approx(sigma / np.sqrt(n), rel=0.03)
    count, cap = dr.episode_count(noise, n, null_sd=0.01, delta=0.005)
    assert abs(count - 60) <= 4 and not cap
    length, cap = rl.replay_length(noise, measured_s=n * 30.0, null_sd=0.01, delta=0.005, planned_s=900.0)
    assert length == pytest.approx(1800.0, rel=0.07) and not cap
    assert rl.replay_length(noise, n * 30.0, 0.001, 0.002, 900.0) == (2700.0, True)
    assert rl.replay_length(noise, n * 30.0, 0.1, 0.0, 900.0) == (900.0, False)


def test_split_half_reliability_and_target_variance():
    rng = np.random.default_rng(1)
    true = rng.normal(0.0, 1.0, 200_000)
    a, b = true + rng.normal(0.0, 1.0, true.size), true + rng.normal(0.0, 1.0, true.size)
    assert rl.split_half_reliability(a, b) == pytest.approx(2.0 / 3.0, abs=0.01)
    assert rl.target_variance([0.39, 0.90])["passes"]
    assert not rl.target_variance([0.19, 0.90])["passes"]


def test_handicap_recovers_a_planted_subsampling_curve():
    rng = np.random.default_rng(2)
    n, t, noise = 40, 40_000, 0.5
    x = rng.normal(0.0, 1.0, (t, n)) * 10.0  # Hz scale, above the standardiser's 1 Hz floor
    y = (x @ np.full(n, 0.1 / np.sqrt(n)) + rng.normal(0.0, noise, t))[:, None]  # signal variance 1
    order, levels = rng.permutation(n), np.linspace(0.0, 0.9, 10)
    tr = np.arange(t) < t // 2
    curve = []
    for lv in levels:
        xs = hc.subsample(x, lv, order)
        curve.append(r2(y[~tr], predict(fit(xs[tr], y[tr], 1e-3), xs[~tr]))[0])
    np.testing.assert_allclose(curve, (1.0 - levels) / (1.0 + noise**2), atol=0.02)  # the planted curve
    for want in (0.6, 0.4, 0.2):
        assert hc.level_for(levels, curve, want) == pytest.approx(1.0 - want * (1.0 + noise**2), abs=0.03)
    assert hc.level_for(levels, curve, 0.9) == 0.0
    assert np.isnan(hc.level_for(levels, curve, -0.1))
    assert hc.subsample(x, 0.5, order).shape == (t, 20)
    g = hc.gaussian(np.zeros((50_000, 2)), 2.0, np.array([1.0, 3.0]), rng)
    np.testing.assert_allclose(g.std(0), [2.0, 6.0], rtol=0.02)


@pytest.mark.filterwarnings("ignore:invalid value")  # z of an all-tied set; only the percentile is used
def test_handicap_null_calibration_and_side():
    nom = np.arange(19.0)
    deg = 0.5 * nom  # under the null the handicap moves I_deg along the same line

    def along(i, t):
        return 0.5 * min(nom[i], t)

    cal = hc.calibration(nom, deg, along)
    assert cal["passes"] and cal["k"] == 4 and abs(cal["highest_to_median"] - 0.5) < 0.05
    # the lowest are ranked only against instances above them, all handicapped to a tie: exactly 0.5
    # (against every other instance, the three below each would pull it to 0.542)
    assert cal["lowest_against_matched"] == 0.5
    assert not hc.calibration(nom, deg, lambda i, t: deg[i])["passes"]  # lowers I_nom only
    assert not hc.calibration(nom, deg, lambda i, t: np.nan)["passes"]
    assert hc.target(9.0, nom) is None
    assert hc.target(30.0, nom) == {"side": "connectome", "nominal": 9.0}
    assert hc.target(-1.0, nom) == {"side": "instances", "nominal": -1.0}


def _classify(s0, nulls, delta, ci):
    p = holm(np.array([rank_p(s0, v) for v in nulls]))
    return [
        se.outcome_class(p[j], effect(s0, v)["D"], ci, delta, lower_p(s0, v)) for j, v in enumerate(nulls)
    ]


def test_classes_from_constructed_score_tables():
    null = np.linspace(0.0, 0.2, 99)  # median 0.1
    assert _classify(0.5, [null, null], 0.05, (0.3, 0.5)) == ["above", "above"]
    assert _classify(0.21, [null, null], 0.15, (0.1, 0.12)) == ["significant, below the SESOI"] * 2
    assert _classify(0.11, [null], 0.05, (-0.02, 0.03)) == ["equivalent"]
    assert _classify(0.08, [null], 0.01, (-0.05, -0.02)) == ["inferior"]  # interval below -Delta
    assert _classify(0.0, [null], 0.5, (-0.6, 0.6)) == ["inferior"]  # lower-tail p 0.02
    assert _classify(0.15, [null], 0.02, (-0.01, 0.12)) == ["unresolved"]
    assert se.outcome_class(0.01, 1.0, (0.9, 1.1), 0.05, 1.0, confounded=True) == "unresolved"


def test_d_interval_and_forecast():
    rng = np.random.default_rng(3)
    assert se.d_interval(np.ones(500), np.zeros((500, 9)), rng) == (1.0, 1.0)
    lo, hi = se.d_interval(rng.normal(1.0, 0.1, 20_000), np.zeros((20_000, 9)), rng)
    assert lo == pytest.approx(1.0 - 0.1645, abs=0.01) and hi == pytest.approx(1.0 + 0.1645, abs=0.01)
    rung = {"median": 0.1, "null_sd": 0.02, "noise_sd": 0.002}
    f = se.forecast({"N1": rung, "N3c": rung}, delta=0.04, i_n6=1.0, n=1000)
    assert sum(f["N1"]["classes"].values()) == pytest.approx(1.0) and f["N1"]["p_dI_N6_le_delta"] == 1.0
    assert 0.2 < f["N1"]["classes"]["above"] < 0.5 and not f["N1"]["revise_design"]  # z > ~2.3 of U(0, 3)
    small = se.forecast({"N1": rung}, delta=0.01, i_n6=1.0, n=1000)["N1"]  # Delta half a null SD
    assert small["classes"]["unresolved"] > f["N1"]["classes"]["unresolved"] + 0.2  # mid z fits no class
    noisy = rung | {"noise_sd": 0.01}  # paired noise half a null SD, Delta half a null SD
    assert se.forecast({"N1": noisy, "N3c": noisy}, delta=0.01, i_n6=1.0, n=500)["N1"]["revise_design"]


def test_metric_names_fit_mlflow():
    import importlib.util
    from pathlib import Path

    from mlflow.utils.validation import path_not_unique, validate_param_and_metric_name

    path = Path(__file__).resolve().parents[2] / "scripts" / "run_d2_pilot_stats.py"
    spec = importlib.util.spec_from_file_location("run_d2_pilot_stats", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    names = [mod.metric_name(f"forecast.per_rung.N1.classes.{c}") for c in se.CLASSES]
    assert names[1] == "forecast.per_rung.N1.classes.significant_below_the_SESOI"
    assert mod.metric_name("r2_e_on_f_c (R²)") == "r2_e_on_f_c_R_"
    assert len(set(names)) == len(names)
    assert all(validate_param_and_metric_name(n) and not path_not_unique(n) for n in names)
