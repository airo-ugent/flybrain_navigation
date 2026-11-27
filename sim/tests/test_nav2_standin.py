"""The declared Nav2 stand-in arm and the teacher's own line (PI decision 43, options B and C; simulator-free,
CPU): the stand-in (controller.Standin, kind nav2_standin, never Nav2) in the batched controller is the
frozen teacher's chain on the same scan with no people states; a person in its scan is occupancy; a
teacher-driven T1 twin episode scores through the closed-loop scorer as the arm "teacher".
"""

from __future__ import annotations

import importlib.util
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

torch = pytest.importorskip("torch")

from flybrain.connectome.sources import sha256_file  # noqa: E402
from flybrain.metrics import navigation as nav  # noqa: E402
from flybrain.readout import hmc  # noqa: E402
from flybrain.teacher import drive as td  # noqa: E402
from flybrain.teacher import mppi  # noqa: E402
from sim.scenes import people as pp  # noqa: E402
from sim.scenes import route, t1  # noqa: E402
from sim.tasks import closed_loop_batch as clb  # noqa: E402
from sim.tasks import controller as ctl  # noqa: E402
from sim.tests.test_il_gru_arm import GruFront, H, W  # noqa: E402

ARM, DT = "nav2_standin", 0.02


def room(e: int):
    return t1.draw(e, t1.seed("train", e), "nominal")


def scene(v) -> dict:
    """What the runner hands a stand-in arm per room (closed_loop_batch.body: the floor plan and scanner
    origins of scene_streams, the episode seed), with the lidar azimuths for the test's scans."""
    s = clb.scene_streams(v) | {"seed": v.seed}
    return {k: s[k] for k in ("floor_rects", "floor_bounds", "lidar_origin", "lidar_azimuth", "seed")}


def disc_scan(pose, discs, origins, azimuth) -> np.ndarray:
    """Ranges (S, R) from the scanners at ``pose`` to discs (x, y) of radius PED_R in the map frame (inf where
    a ray hits none): people as a lidar sees them."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    o = origins @ np.array([[c, s], [-s, c]]) + pose[:2]
    d = np.stack([np.cos(azimuth + pose[2]), np.sin(azimuth + pose[2])], -1)
    r = np.full(azimuth.shape, np.inf)
    for p in np.asarray(discs, float).reshape(-1, 2):
        w = p - o[:, None]  # (S, 1, 2)
        b = (w * d).sum(-1)
        q = b**2 - (w**2).sum(-1) + pp.PED_R**2
        t = b - np.sqrt(np.maximum(q, 0.0))
        r = np.where((q >= 0) & (t > 0), np.minimum(r, t), r)
    return r.astype(np.float32)


def bundle(tmp_path):
    """A bundle directory with the stand-in arm (indices, law, bundle.yaml), read by controller.Bundle."""
    rng = np.random.default_rng(31)
    d = tmp_path / "bundle"
    d.mkdir()
    np.savez(d / "indices.npz", vpn_idx=np.arange(3), dn_idx=np.arange(4), vpn_ids=np.arange(3))
    np.savez(d / "law.npz", A=rng.normal(size=(3, 2)) * 0.1, c=np.array([0.2, 0.0]))
    files = {f.name: sha256_file(f) for f in sorted(d.glob("*.npz"))}
    (d / "bundle.yaml").write_text(yaml.safe_dump({"files": files, "g_fe": 0.05, "labels": "synthetic"}))
    cfg = SimpleNamespace(arms={ARM: (ctl.NAV2_STANDIN, None)}, input_map="synthetic")
    return ctl.Bundle(d, cfg, GruFront(1))


def test_standin_arm_is_the_teacher_chain_without_people(tmp_path):
    """Two T1 rooms in lockstep through the controller's stand-in arm: each command before saturation equals
    Driver.step with an empty people array on the same scan, pose, twist and carrot, bit for bit (seed the
    episode seed, no DART); the identity readout passes it on with u_goal zero (not added at all), then the
    shared saturation; dn_hz holds it. Two runs are identical. The arm has no core instance, and it needs
    its rooms' scene facts."""
    b = bundle(tmp_path)
    assert ctl.instances(b.arms) == set() and b.readouts[ARM]["W"].tolist() == [[1, 0], [0, 1]]
    rooms = [room(1), room(2)]
    scenes, paths = [scene(v) for v in rooms], [route.of_room(v) for v in rooms]
    az = scenes[0]["lidar_azimuth"]
    n_env, n_t = len(rooms), 8
    rgb = torch.zeros((n_env, 4, H, W, 3), dtype=torch.uint8)

    def run():
        ctr = ctl.Controller(b, GruFront(n_env), ARM, n_t, scenes=scenes)
        assert isinstance(ctr.core, ctl.Standin) and ctr.law is None
        carrots = [route.Carrot(p) for p in paths]
        pose = np.array([v.start for v in rooms], float)
        twist, cmd, outs, views = np.zeros((n_env, 3)), np.zeros((n_env, 3)), [], []
        crowd = clb.crowds(rooms)  # the runner's people, yielding (PI decision 44)
        for _ in range(n_t):
            goal = [c.step(p) for c, p in zip(carrots, pose, strict=True)]
            scan = np.stack([disc_scan(p, cw.pose[:, :2], s["lidar_origin"], az)
                             for p, cw, s in zip(pose, crowd, scenes, strict=True)])  # fmt: skip
            f_c = np.array([route.goal_features(g[1], g[2]) for g in goal])
            view = {
                "pose": pose.copy(),
                "carrot": np.array([g[0] for g in goal]),
                "scan": scan,
                "azimuth": az,
            }
            out = ctr.step(rgb, f_c, twist.copy(), view)
            outs.append(out), views.append(view | {"twist": twist.copy()})
            for cw, p in zip(crowd, pose, strict=True):
                cw.step(p)
            cmd = hmc.smooth(cmd, hmc.hm_c(out["cmd"]), DT)  # as the runner (no command delay here)
            co, si = np.cos(pose[:, 2]), np.sin(pose[:, 2])
            pose = (
                pose + DT * np.c_[cmd[:, 0] * co - cmd[:, 1] * si, cmd[:, 0] * si + cmd[:, 1] * co, cmd[:, 2]]
            )
            twist = cmd.copy()
        return {k: np.stack([o[k] for o in outs]) for k in outs[0] if k != "times"}, views

    (a, views), (again, _) = run(), run()
    assert all(np.array_equal(a[k], again[k]) for k in a)
    for e, (v, s) in enumerate(zip(rooms, scenes, strict=True)):
        drv = td.Driver(v.floor_rects(), s["floor_bounds"], s["lidar_origin"], v.seed, False)
        y = np.array([drv.step(k, w["pose"][e], w["twist"][e, [0, 2]], w["carrot"][e], w["scan"][e], az,
                               np.empty((0, 4)))[0] for k, w in enumerate(views)])  # fmt: skip
        np.testing.assert_array_equal(a["raw"][:, e], y)
        np.testing.assert_array_equal(a["readout"][:, e], y)
        np.testing.assert_array_equal(a["cmd"][:, e], hmc.saturate(y))
    np.testing.assert_array_equal(a["u_goal"], np.zeros_like(a["raw"]))  # u_goal is not added at all
    np.testing.assert_array_equal(a["dn_hz"], a["raw"].astype(np.float32))
    assert np.abs(a["raw"][:, :, 0]).max() > 0.05  # the chain drives
    assert any(np.isfinite(w["scan"]).any() for w in views)  # people are in the scans
    with pytest.raises(ValueError, match="scene facts of each of 2 rooms"):
        ctl.Controller(b, GruFront(2), ARM, n_t)


def test_a_person_in_the_scan_is_occupancy_not_a_person_disc():
    """A person 1.2 m ahead on the route reaches the stand-in as scan hits only: its memory marks their cells
    occupied; the privileged teacher, given that person's state, leaves those hits to its social cost (no
    cell marked), and the two commands differ."""
    v = room(1)
    s = scene(v)
    path = route.of_room(v)
    ahead = path[np.searchsorted(np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))], 1.2)]
    pose, az = np.array(v.start, float), s["lidar_azimuth"]
    scan = disc_scan(pose, [ahead], s["lidar_origin"], az)
    assert np.isfinite(scan).sum() > 10  # the person is in the scan
    carrot = route.Carrot(path).step(pose)[0]
    stand_in = ctl.Standin([s])
    y = stand_in.step({"pose": pose[None], "twist": np.zeros((1, 3)), "carrot": carrot[None],
                       "scan": scan[None], "azimuth": az})  # fmt: skip
    teacher = td.Driver(v.floor_rects(), s["floor_bounds"], s["lidar_origin"], v.seed, False)
    person = np.r_[ahead, 0.0, 0.0][None]
    u = teacher.step(0, pose, np.zeros(2), carrot, scan, az, person)[0]
    hit = stand_in.drivers[0].memory.seen == 0
    assert hit.sum() > 0 and (teacher.memory.seen < 0).all()
    assert not np.array_equal(y[0], u)
    assert mppi.R_PERSON > pp.PED_R  # the teacher's off_people radius covers the disc's hits


def teacher_episode(tmp_path, e: int, noise: bool, contact_at: int | None) -> None:
    """A teacher-driven T1 twin episode as sim/tasks/t1_batch.save writes it (streams with y and the scene
    facts, manifest with run, environment, teacher and files): a straight 4 m route, the goal reached at
    step 35 unless a contact ends it earlier."""
    n = 36 if contact_at is None else contact_at + 1
    path = np.c_[np.linspace(0.0, 4.0, 201), np.zeros(201)]
    k = np.arange(n)
    xy = np.c_[0.1 * k + 0.05, np.zeros(n)]
    clear = np.ones(n)
    if contact_at is not None:
        clear[contact_at] = 0.0
    z = {"t": k * DT, "odom_pose": np.c_[xy, np.zeros(n)], "progress": xy[:, 0], "y": np.c_[np.full(n, 0.5),
         np.zeros(n)], "clearance_static": clear, "clearance_people": np.ones(n), "contact": clear <= 0,
         "l0_protective": np.zeros(n, bool), "l0_warning": np.zeros(n, bool), "route": path,
         "goal": path[-1], "floor_rects": np.zeros((0, 4)), "outline": np.array([[0.25, 0.0]]),
         "ended_by": np.array("contact" if contact_at is not None else nav.ARRIVAL)}  # fmt: skip
    name = f"{tmp_path.name}-e{e:02d}"
    ep = tmp_path / name
    ep.mkdir()
    np.savez_compressed(ep / "streams.npz", **z)
    m = {"run": name, "batch": tmp_path.name, "environment": {"env_id": e, "condition": "nominal"},
         "teacher": {"seed": 7, "noise": noise, "ended_by": str(z["ended_by"]), "end_t": float(z["t"][-1])},
         "files": {"streams.npz": sha256_file(ep / "streams.npz")}}  # fmt: skip
    (ep / "manifest.yaml").write_text(yaml.safe_dump(m))


def test_teacher_batch_episodes_score_as_the_teacher_arm(tmp_path):
    """Option C: a T1 twin batch's teacher-driven episodes score through the closed-loop scorer under both
    end rules: the arm "teacher" (clean) or "teacher-dart" (DART-noised), a reference arm; room the episode's
    name; success, pSPL and contacts from the streams; the readout share of the chain's own command is 1."""
    spec = importlib.util.spec_from_file_location(
        "score_closed_loop", ctl.REPO / "scripts/score_closed_loop.py"
    )
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    batch = tmp_path / "20261016T000000Z"
    batch.mkdir()
    teacher_episode(batch, 0, False, None)
    teacher_episode(batch, 1, True, 12)
    for rule in ("stored", "goal"):
        df, hashes, bad = sc.score_runs([batch], rule)
        again = sc.score_runs([batch], rule)[0]
        assert not bad and len(hashes) == 2 and df.equals(again)
        assert df.arm.tolist() == ["teacher", "teacher-dart"] and df.condition.tolist() == ["nominal"] * 2
        assert df.room.tolist() == [f"{batch.name}-e00", f"{batch.name}-e01"]
        assert {sc.arm_class(a) for a in df.arm} == {"reference"}
        assert df.success.tolist() == [True, False] and df.collisions.tolist() == [0, 1]
        assert df.ended_by.tolist() == [nav.ARRIVAL, "contact"] and df.end_step.tolist() == [35, 12]
        assert df.readout_share_vx.tolist() == [1.0, 1.0]
        path = 0.1 * 35
        if rule == "stored":  # pSPL on the route and the carrot's progress
            assert df.pspl.tolist() == pytest.approx([3.55 / 4.0 * 1.0, 1.25 / 4.0 * min(1.0, 1.25 / 1.2)])
        else:  # decision 21: the free-space reference to the 0.5 m region edge
            assert df.reference_m.tolist() == pytest.approx([3.45, 3.45], abs=0.06)
            assert df.pspl[0] == pytest.approx(
                min(1.0, df.progress_frac[0]) * min(1.0, df.progress_m[0] / path)
            )
        out = sc.outcomes(df)
        assert out.contacts_per_episode.tolist() == [0.0, 1.0] and out.success_rate.tolist() == [1.0, 0.0]
    arms = [(a, c, f"r{r}", 0.9 - 0.1 * i - 0.2 * (c != "nominal") + 0.01 * r)
            for i, a in enumerate(("connectome", "N1-a", "N1-b", "goal"))
            for c in ("nominal", "T4.1") for r in range(2)]  # fmt: skip
    mixed = pd.concat(
        [df, pd.DataFrame(arms, columns=["arm", "condition", "room", "pspl"])], ignore_index=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = sc.criterion(mixed)
    assert res["no_h1_episodes"] == ["teacher", "teacher-dart"]
    assert sorted(res["arms"]) == ["N1-a", "N1-b", "connectome", "goal"]
    assert not sc.table(res).isna()[["h1_pspl", "drop_from_nominal"]].any().any()
    partial = pd.concat(  # N1-b run under T4.1 but not T4.2: refused, not quietly dropped from its rung
        [mixed, pd.DataFrame([(a, "T4.2", f"r{r}", 0.5) for a in ("connectome", "N1-a", "goal")
                              for r in range(2)], columns=["arm", "condition", "room", "pspl"])],
        ignore_index=True,
    )  # fmt: skip
    with pytest.raises(ValueError, match=r"N1-b.*T4\.2"):
        sc.criterion(partial)
