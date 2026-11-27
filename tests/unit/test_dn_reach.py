"""The DN reach test (scripts/run_dn_reach.py) on a small synthetic graph and synthetic states: the scene
share, nestedness, the distances from the VPN set and the AUC."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("run_dn_reach", ROOT / "scripts" / "run_dn_reach.py")
dr = sys.modules.setdefault(_spec.name, importlib.util.module_from_spec(_spec))
_spec.loader.exec_module(dr)


def test_scene_share_is_zero_for_identical_traces_and_near_one_for_independent_ones():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(20_000, 3))
    b = a.copy()
    b[:, 1] = rng.normal(size=20_000)
    b[:, 2] = 0.0
    a[:, 2] = 0.0  # a silent DN in both streams
    s = dr.scene_share(a, b)
    assert s[0] == 0.0 and s[1] == pytest.approx(1.0, abs=0.03) and s[2] == 0.0


def test_time_weighting_follows_frame_counts():
    shares = [np.array([1.0, 0.0]), np.array([0.0, 0.0])]
    assert dr.time_weighted(shares, [300, 100]) == pytest.approx([0.75, 0.0])


def test_overlap_reports_jaccard_and_nestedness():
    a = np.zeros(10, bool)
    b = np.zeros(10, bool)
    a[[0, 1]] = True
    b[[0, 1, 2, 3]] = True  # a inside b
    o = dr.overlap(a, b)
    assert (o["n_a"], o["n_b"], o["both"]) == (2, 4, 2)
    assert o["jaccard"] == pytest.approx(0.5) and o["nested"] == 1.0
    b[1] = False
    assert dr.overlap(a, b)["nested"] == 0.5
    assert np.isnan(dr.overlap(np.zeros(3, bool), np.zeros(3, bool))["jaccard"])


def chain_graph():
    """VPNs 0 and 1; DNs 4 (one synapse from VPN 0, weight 2), 5 (two synapses, 0 -> 2 -> 5, or a weak
    direct edge from 1), 6 (three synapses, 0 -> 2 -> 3 -> 6, with an inhibitory branch) and 7 (no path)."""
    w = np.zeros((8, 8))
    w[0, 4] = 2.0
    w[0, 2], w[2, 5], w[1, 5] = 4.0, 4.0, 0.5
    w[2, 3], w[3, 6] = 2.0, 1.0
    w[1, 3] = -3.0
    w[7, 6] = 5.0  # into a DN from outside the VPN set's reach; 7 itself has no input
    return w


def test_distances_match_dense_paths_and_powers():
    w = chain_graph()
    vpn, dn = np.array([0, 1]), np.array([4, 5, 6, 7])
    d = dr.distances(sp.csr_matrix(w), vpn, dn)
    np.testing.assert_allclose(d["hops"], [1, 1, 2, np.inf])
    # 1/|w| path: DN 5 via 0 -> 2 -> 5 costs 0.5 against 2 on the direct weak edge; DN 6 via 1 -> 3 -> 6
    np.testing.assert_allclose(d["path_inv_w"], [0.5, 0.5, 1 / 3 + 1.0, np.inf])
    for k in (1, 2, 3):
        np.testing.assert_allclose(d[f"w{k}"], np.abs(np.linalg.matrix_power(w, k)[vpn][:, dn]).sum(0))
    # DN 6: w3 is the path 0 -> 2 -> 3 -> 6 (8), w2 the inhibitory path 1 -> 3 -> 6 (|-3|)
    assert d["w3"][2] == pytest.approx(8.0) and d["w2"][2] == pytest.approx(3.0)


def test_auc_orients_distance_to_reach():
    d = {"path_inv_w": np.array([1.0, 2.0, 3.0, 4.0]), "hops": np.array([1.0, 1.0, 1.0, 1.0]),
         "w1": np.array([4.0, 3.0, 2.0, 1.0]), "w2": np.array([1.0, 2.0, 3.0, 4.0]),
         "w3": np.zeros(4)}  # fmt: skip
    reached = np.array([True, True, False, False])
    c = dr.compare(d, reached)
    assert c["path_inv_w"]["auc"] == 1.0 and c["w1"]["auc"] == 1.0  # the reached are the nearer, the heavier
    assert c["w2"]["auc"] == 0.0 and c["hops"]["auc"] == 0.5 and c["w3"]["auc"] == 0.5
    assert c["path_inv_w"]["median_reached"] == 1.5 and c["path_inv_w"]["median_rest"] == 3.5
    assert np.isnan(dr.auc(np.arange(3.0), np.ones(3, bool))["auc"])


def test_unreachable_dns_rank_as_farthest():
    reached = np.array([True, False, False])
    assert dr.auc(-np.array([1.0, np.inf, 2.0]), reached)["auc"] == 1.0


def test_point_names():
    assert dr.point_name({"drive_hz": 0.0}, 0.05) == "g_fe 0.05, off"
    assert dr.point_name({"drive_hz": 1.0}, 0.1) == "g_fe 0.1, 1 Hz"
    assert dr.point_name({"drive_hz": 20.0, "kick_frac": 0.5}, 0.05) == "g_fe 0.05, 0.5 x 20 Hz"
