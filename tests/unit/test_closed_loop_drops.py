"""scripts/analyse_closed_loop_drops.py on synthetic streams and a small synthetic episodes table."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "analyse_closed_loop_drops", ROOT / "scripts" / "analyse_closed_loop_drops.py"
)
drops = sys.modules.setdefault(_spec.name, importlib.util.module_from_spec(_spec))
_spec.loader.exec_module(drops)

ROOMS = ("R-e00", "R-e01", "R-e02", "R-e03")
ARMS = ("connectome", "N1-aaaaaa", "N1-bbbbbb", "N3c-cccccc", "N3c-dddddd")


def _streams(n: int = 1500, wrap_at: int | None = None, speed: float = 0.2) -> dict:
    """A straight drive along x (6 m at 0.2 m/s) on a 7 m route; omega 1.0 for t >= 20 s; one steer wrap."""
    t = np.arange(n) * 0.02
    x = speed * t
    steer = np.zeros((n, 4))
    if wrap_at is not None:
        steer[:wrap_at, 0] = 2 * math.pi - 0.1  # held near +2 pi, then the reading wraps to near -2 pi
        steer[wrap_at:, 0] = -2 * math.pi + 0.2
    om = np.where(t >= 20.0, 1.0, 0.0)
    return {
        "t": t,
        "odom_pose": np.c_[x, np.zeros(n), np.zeros(n)],
        "route": np.c_[np.linspace(0, 7, 71), np.zeros(71)],
        "progress": x,
        "steer": steer,
        "cmd_sat": np.c_[np.full(n, 0.2), om],
        "u_goal": np.c_[np.full(n, 0.2), om],
        "readout": np.c_[np.zeros(n), np.zeros(n)],
    }


def test_stream_measures_cut_wraps_and_large_steps():
    m = drops.stream_measures(_streams(wrap_at=700), cut_s=10.0)
    assert m["progress_cut"] == pytest.approx(0.2 * 9.98)
    assert m["path_cut"] == pytest.approx(0.2 * 9.98)
    assert m["pspl_cut"] == pytest.approx(0.2 * 9.98 / 7.0)
    assert m["steer_wraps"] == 1 and m["first_wrap_t"] == pytest.approx(14.0)
    assert m["module_large_steps"] == 1
    assert m["omega_large_steps"] == 500 and m["omega_large_cut"] == 0
    assert m["omega_var_cut"] == 0.0 and m["omega_var"] > 0
    assert m["share_omega_cut"] == 0.0
    # never within 0.5 m of the route end (x reaches 6 m): nothing after the goal
    assert m["path_after_goal"] == 0.0 and m["omega_large_after_goal"] == 0
    assert math.isnan(drops.stream_measures(_streams())["first_wrap_t"])
    # at 0.3 m/s the goal region (6.5 m) is reached at t = 21.68 s: 8.3 s after it, all of it at omega 1
    m = drops.stream_measures(_streams(speed=0.3))
    assert m["path_after_goal"] == pytest.approx(0.3 * (29.98 - 21.68))
    assert m["omega_large_after_goal"] == 416


def test_decompose_sums_exactly_and_splits_pure_changes():
    p, q = drops.decompose(4.0, 5.0, 3.8, 4.5, 7.0)
    nav = drops.nav
    assert p + q == pytest.approx(nav.pspl(3.8, 7.0, 4.5) - nav.pspl(4.0, 7.0, 5.0), abs=1e-15)
    assert p < 0 < q
    p, q = drops.decompose(4.0, 5.0, 4.0, 4.0, 7.0)  # path only, clipped at progress = path
    assert p == 0.0 and q == pytest.approx(4 / 7 - 16 / 35)


def _table() -> pd.DataFrame:
    """Every arm: T4.1 shortens the path by 0.3 m and loses 0.05 m of progress, except room e01 (contact,
    the path unchanged); omega variance falls by 0.02 under T4.1; arm N1-bbbbbb wraps once under T4.1."""
    rows = []
    for i, room in enumerate(ROOMS):
        for arm in ARMS:
            for cond in ("nominal", "T4.1"):
                h1 = cond == "T4.1"
                contact = room.endswith("e01")
                prog = (2.0 if contact else 4.3) - (0.05 if h1 else 0.0)
                path = 2.2 if contact else 5.3 - (0.3 if h1 else 0.0)
                prog_c = 3.1 - (0.05 if h1 else 0.0)
                rows.append(
                    {
                        "run": f"{arm}-{cond}",
                        "room": room,
                        "arm": arm,
                        "condition": cond,
                        "route_m": 7.0,
                        "progress_m": prog,
                        "path_m": path,
                        "pspl": drops.nav.pspl(prog, 7.0, path),
                        "path_cut": 3.2,
                        "progress_cut": prog_c,
                        "pspl_cut": drops.nav.pspl(prog_c, 7.0, 3.2),
                        "omega_var": 0.10 - (0.02 if h1 else 0.0),
                        "omega_var_cut": 0.05,
                        "omega_mean_abs": 0.25,
                        "omega_large_steps": 60 - (30 if h1 else 0),
                        "omega_large_cut": 0,
                        "readout_omega_var": 0.05,
                        "goal_omega_var": 0.07,
                        "readout_share_omega": 0.44,
                        "share_omega_cut": 0.6,
                        "module_large_steps": int(h1 and arm == "N1-bbbbbb"),
                        "steer_wraps": int(h1 and arm == "N1-bbbbbb"),
                        "first_wrap_t": 12.0 if h1 and arm == "N1-bbbbbb" else float("nan"),
                        "path_after_goal": 1.8 - (0.3 if h1 else 0.0),
                        "progress_after_goal": 0.0,
                        "omega_large_after_goal": 60 - (30 if h1 else 0),
                        "collisions": int(contact),
                        "layout": "corridor-10x4" if i % 2 else "box-11x7",
                        "people": 3 if contact else 2,
                        "clutter": 9,
                        "clearance_static_min_m": 0.5,
                        "clearance_people_min_m": 0.0 if contact else 0.3,
                        "failure_t": 4.6 if contact else 12.0,
                        "duration_s": 4.6 if contact else 30.0,
                    }
                )
    return pd.DataFrame(rows)


def test_pairs_arms_rooms_and_answers_on_a_synthetic_table():
    ep = _table()
    pr = drops.pairs(ep)
    assert len(pr) == len(ROOMS) * len(ARMS)
    assert (pr.progress_term + pr.path_term - pr.d_pspl).abs().max() < 1e-12
    arms = drops.arms_table(pr)
    assert set(arms.group) == {"connectome", "N1", "N3c"}
    assert (arms["drop"] < 0).all() and (arms.drop_cut > 0).all()
    rooms = drops.rooms_table(ep, pr)
    lower = rooms[rooms.h1_lower].room.tolist()
    assert lower == ["R-e01"]
    assert rooms.set_index("room").loc["R-e01", "people_contact_share"] == 1.0
    res = drops.answers(ep, pr, arms, rooms)["T4.1"]
    q1, q2, q3, q4, q5 = res.values()
    assert q1["h1_higher_pairs"] == 15 and q1["h1_lower_pairs"] == 5
    assert q1["mean_path_term"] > 0 > q1["mean_progress_term"]
    assert q2["h1_lower"]["rooms"] == ["e01"] and q2["h1_lower"]["with_people_contact"] == 1
    assert q3["connectome"]["omega_var"] == [0.1, 0.08] and q3["N1"]["steer_wraps"] == [0.0, 0.5]
    assert q4["arms_drop_negative"] == 5 and q4["arms_drop_cut_negative"] == 0
    assert q4["no_wrap_no_contact"]["pairs"] == 12 and q4["wrap_no_contact"]["pairs"] == 3
    assert q4["omega_large_after_goal"] == [60.0, 30.0]
    assert q5["drop"]["connectome"] == pytest.approx(arms[arms.arm == "connectome"]["drop"].iloc[0], abs=1e-5)
    assert set(q5["drop"]) == {"connectome", "N1_median", "N1_range", "N3c_median", "N3c_range"}


def test_figure_builds_in_both_themes():
    ep = _table()
    pr = drops.pairs(ep)
    for theme in ("light", "dark"):
        fig = drops.figure(
            pr, drops.arms_table(pr), drops.rooms_table(ep, pr), scores="synthetic", theme=theme
        )
        assert len(fig.axes) == 3


def test_main_refuses_an_existing_output_directory(tmp_path, capsys):
    """Same inputs give the same key: a rerun stops before reading the streams or writing anything."""
    scores = tmp_path / "scores" / "0123456789abcdef"
    scores.mkdir(parents=True)
    for f in ("episodes.csv", "criterion.csv", "results.yaml", "manifest.yaml"):
        (scores / f).write_text(f"synthetic {f}\n")
    key, _ = drops.output_key(scores)
    for name, sub in (
        ("derived", ("derived", "closed_loop_drops", key)),
        ("figures", ("figures", "E3_closedloop", f"drops-{key}")),
    ):
        root = tmp_path / name
        existing = root.joinpath(*sub)
        existing.mkdir(parents=True)
        (existing / "sentinel").write_text("old")
        assert drops.main([str(scores), "--root", str(root)]) == 2
        assert "refusing to write" in capsys.readouterr().err
        assert sorted(p.relative_to(root) for p in root.rglob("*")) == sorted(
            [*(Path(*sub[:k]) for k in range(1, 4)), Path(*sub, "sentinel")]
        )
        assert (existing / "sentinel").read_text() == "old"
