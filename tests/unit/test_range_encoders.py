"""Range encoders and injection sets on synthetic scans and tables (docs/05 section 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flybrain.interfaces import injection_sets as inj
from flybrain.interfaces import range_encoders as R

DT, N = 0.02, 250
AZ = np.radians(np.linspace(-137.5, 137.5, 1651))


def plate_scan(d, half):
    """Ranges of the rays AZ to a face-on plate (the disc seen edge-on in the scan plane) of half-width
    ``half`` at distance ``d`` ahead; inf for a miss."""
    with np.errstate(divide="ignore"):
        t = d / np.cos(AZ)
    return np.where((t > 0) & (np.abs(t * np.sin(AZ)) <= half), t, np.inf)


def approach(half=0.3, speed=0.6, d0=4.2):
    """A plate of half-width ``half`` approaching the eye head-on at ``speed``, from ``d0``."""
    t = np.arange(N) * DT
    d = d0 - speed * t
    scan = np.full((N, 2, len(AZ)), np.inf, np.float32)
    scan[:, 0] = [plate_scan(dk, half) for dk in d]
    origins = np.stack([R.EYE_XY, R.EYE_XY])
    outline = np.array([[-0.36, -0.32], [0.36, -0.32], [0.36, 0.32]])
    z = {"t": t, "scan": scan, "lidar_azimuth": np.stack([AZ, AZ]), "lidar_origin": origins,
         "sonar": np.full((N, 8), np.inf), "outline": outline}  # fmt: skip
    return z, d


def ring_dirs():
    """Two 'eyes' of horizontal columns every 2 deg (right eye azimuth <= 0, left >= 0)."""
    a = np.radians(np.arange(-179.3, 180.0, 2.0))  # off the integer degrees, where theta / 2 lands
    d = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], -1)
    return np.stack([d[a <= 0][:90], d[a >= 0][:90]])


def test_disc_approach_gives_the_looming_signal():
    """l / |v| = 0.5 s: theta = 2 atan((l / v) / ttc) and theta_dot = 2 (l/v) / (ttc^2 + (l/v)^2) per s."""
    half, speed = 0.3, 0.6
    z, d = approach(half, speed)
    obj = R.objects(z)
    late = slice(100, N)  # after 2 s the filter has converged
    near = np.array([o[np.argmin(o[:, 0])] for o in obj])
    assert all(len(o) == 1 for o in obj)
    np.testing.assert_allclose(near[late, 0], d[late], atol=0.01)
    np.testing.assert_allclose(near[late, 3], -speed, atol=0.03)
    ttc, lv = d / speed, half / speed
    theta, theta_dot, _ = zip(*(R.looming(o, s=1.0) for o in obj), strict=True)
    theta, theta_dot = np.concatenate(theta), np.concatenate(theta_dot)
    np.testing.assert_allclose(theta[late], 2 * np.arctan(lv / ttc[late]), rtol=0.03)
    np.testing.assert_allclose(theta_dot[late], 2 * lv / (ttc[late] ** 2 + lv**2), rtol=0.06)
    # RE1 currents: coverage of each eye times G(theta) and [theta_dot]_+ / ref, times the gains
    dirs = ring_dirs()
    valid = np.ones(dirs.shape[:2], bool)
    sig = R.re1(obj, dirs, valid, {"size": 2.0, "speed": 3.0})
    k = N - 1
    a = R.coverage(dirs, valid, theta[k : k + 1], np.zeros(1))[:, 0]
    assert a[0] > 0 and a[1] > 0
    g = np.exp(-0.5 * ((theta[k] - R.G_PEAK) / R.G_SD) ** 2)
    np.testing.assert_allclose(sig.loc[k, ["size/R", "size/L"]], 2.0 * a * g, rtol=1e-9)
    np.testing.assert_allclose(sig.loc[k, ["speed/R", "speed/L"]], 3.0 * a * theta_dot[k] / R.THETA_DOT_REF)
    assert (np.diff(sig["size/R"].to_numpy()[late]) >= -1e-6).all()  # the size signal grows on approach


def test_receding_and_far_objects_do_not_loom():
    z, _ = approach(speed=-0.6, d0=1.0)
    sig = R.re1(R.objects(z), ring_dirs(), np.ones((2, 90), bool), {"size": 1.0, "speed": 1.0})
    assert (sig.loc[100:, ["speed/R", "speed/L"]].to_numpy() == 0).all()
    far = [np.array([[6.0, 0.0, 1.0, -1.0], [2.0, 0.0, 0.03, -1.0]])]  # beyond 5 m; below 2 deg
    sig = R.re1(far, ring_dirs(), np.ones((2, 90), bool), {"size": 1.0, "speed": 1.0})
    assert (sig.to_numpy() == 0).all()


def test_coverage_counts_valid_columns_only():
    dirs = np.concatenate([ring_dirs(), np.zeros((2, 10, 3))], axis=1)  # 10 invalid zero columns per eye
    valid = np.linalg.norm(dirs, axis=-1) > 0
    np.testing.assert_allclose(R.coverage(dirs, valid, np.array([2 * np.pi]), np.zeros(1)), 1.0)
    half = R.coverage(dirs, valid, np.array([np.pi]), np.zeros(1))
    np.testing.assert_allclose(half, R.coverage(ring_dirs(), valid[:, :90], np.array([np.pi]), np.zeros(1)))


def test_re2_rates_from_clearance():
    z, _ = approach()
    z["scan"][:] = np.inf
    z["sonar"][:, 0] = 1.0 - 0.0001  # front sonar: echo 1 m ahead of the bumper face, 0.33 + 1 m out
    rates = R.re2(z)
    c = R.SONAR_XY[0, 0] + 1.0 - 0.0001 - 0.36
    assert rates["S0/sonar"].iloc[0] == pytest.approx(200 * (3.0 - c) / 2.8)
    assert (rates.drop(columns="S0/sonar").to_numpy() == 0).all()
    assert R.sector(np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -0.1], [1.0, -1.0]])).tolist() == [0, 2, 4, 7]


def test_re0_is_the_identity_and_onto_adds_at_the_targets():
    z, _ = approach()
    cur = np.random.default_rng(0).normal(size=(N, 5)).astype(np.float32)
    vpn = np.array([3, 7, 9, 12, 20])
    empty = pd.DataFrame({"neuron_id": np.zeros(0, np.int64), "signal": []})
    out = R.onto(cur, vpn, R.drive(R.re0(z), empty), empty["neuron_id"].to_numpy())
    np.testing.assert_array_equal(out, cur)
    sig = pd.DataFrame({"a": np.ones(N), "b": 2 * np.ones(N)})
    s = pd.DataFrame({"neuron_id": [9, 20], "signal": ["b", "a"]})
    out = R.onto(cur, vpn, R.drive(sig, s), s["neuron_id"].to_numpy())
    np.testing.assert_allclose(out - cur, np.tile([0, 0, 2, 0, 1], (N, 1)), atol=1e-6)
    with pytest.raises(ValueError):
        R.onto(cur, vpn, R.drive(sig, s), np.array([9, 21]))


def test_target_tables():
    vpn = pd.DataFrame({"neuron_id": [5, 1, 2, 3], "type": ["LPLC2", "LC4", "LC16", "LPLC2"],
                        "side": ["L", "R", "L", "R"]})  # fmt: skip
    assert inj.re1_targets(vpn).values.tolist() == [[1, "speed/R"], [3, "size/R"], [5, "size/L"]]
    ann = pd.DataFrame({
        "bodyId": [40, 10, 30, 20, 50, 60],
        "type": ["JO-CM", "JO-EV1", "JO-A1", "x", "y", "JO-ED2_a"],
        "subclass": [None, None, None, "mechanosensory bristle", "mechanosensory bristle", None],
        "entryNerve": [None, None, None, "ProLN", "ProLN", None],
        "rootSide": [None, None, None, "L", "R", None],
    })  # fmt: skip
    t = inj.re2_targets(ann).set_index("neuron_id")["signal"].to_dict()
    assert t == {10: "S0/lidar", 40: "S0/sonar", 60: "S0/lidar", 20: "S1/lidar", 50: "S7/lidar"}


def strata_table(n=400, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {"dn": rng.integers(0, 5, n), "dnp01": rng.integers(0, 5, n), "out_degree": rng.integers(0, 500, n)},
        index=np.arange(1000, 1000 + n),
    )


def test_random_family_matches_the_registered_quantities():
    f = strata_table()
    ids = f.index.to_numpy()
    targets = pd.DataFrame({"neuron_id": ids[:30], "signal": [f"S{i % 3}/lidar" for i in range(30)]})
    pool = ids[30:]
    draws = inj.family("REr-2", targets, f, pool, ["dn"], lambda sig, d: sig, seed=0, n=5)
    both = f.loc[np.concatenate([ids[:30], pool])]
    dec = pd.qcut(both["out_degree"].rank(method="first"), 10, labels=False)
    for _, d in draws.groupby("draw"):
        assert len(d) == 30 and d["neuron_id"].is_unique and d["neuron_id"].isin(pool).all()
        np.testing.assert_array_equal(f.loc[d["neuron_id"], "dn"], f.loc[d["target_id"], "dn"])
        np.testing.assert_array_equal(dec.loc[d["neuron_id"]], dec.loc[d["target_id"]])
        assert (d["signal"].to_numpy() == targets["signal"].to_numpy()).all()
    h = inj.draw_hashes(draws)
    assert len(set(h)) == 5
    assert h == inj.draw_hashes(
        inj.family("REr-2", targets, f, pool, ["dn"], lambda sig, d: sig, seed=0, n=5)
    )
    with pytest.raises(ValueError, match="stratum"):
        inj.matched_draw(f, ids[:300], ids[300:], ["dn", "dnp01"], np.random.default_rng(0))


def test_distance_class():
    assert inj.distance_class(np.array([-1, 0, 1, 2, 3, 4, 9])).tolist() == [0, 1, 1, 2, 3, 4, 4]
