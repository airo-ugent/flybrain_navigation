"""Runner episodes the teacher labels offline, and the core DAgger round on them (simulator-free, CPU): a
teacher-driven episode on a synthetic T1 room, recorded and saved as sim/tasks/closed_loop_batch.py records
and saves it, labels back to the driven command; sim/tasks/dagger.next_round labels runner episodes,
aggregates them with the bundle's teacher round and writes the next round's readouts beside the bundle's.
"""

from __future__ import annotations

import dataclasses
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from baselines import il_core
from flybrain.connectome.sources import sha256_file
from flybrain.readout import hmc
from flybrain.teacher import drive as td
from flybrain.teacher import labels, run_labels
from sim.scenes import people as pp
from sim.scenes import route, t1
from sim.tasks import closed_loop_batch as clb
from sim.tasks import controller as ctl
from sim.tasks import dagger

DT, N_DN = 0.02, 5
ARMS = {"connectome": ["ladder/identity/syn", "connectome"], "N6": [ctl.N6, "N6-s0", 0]}


def room(e: int):
    return t1.draw(e, t1.seed("train", e), "nominal")


def drive(v, n_t: int, dn_seed: int = 0) -> tuple[dict, np.ndarray]:
    """A teacher-driven kinematic episode in room v, recorded as closed_loop_batch.episodes records an
    environment (the people yielding under the teacher's rule in the runner's order: closed_loop_batch.crowds
    read through teacher_view at the observation, stepped after the controller against the step's pose;
    empty scans: no clutter seen), cut and with its route and goal; synthetic DN states. Returns the streams
    and the driven labels y."""
    scene = clb.scene_streams(v)
    drv = td.Driver(v.floor_rects(), scene["floor_bounds"], scene["lidar_origin"], 3, False)
    path = route.of_room(v)
    carrot, rng = route.Carrot(path), np.random.default_rng(dn_seed)
    pose, twist, cmd = np.array(v.start, float), np.zeros(3), np.zeros(3)
    scan = np.full(scene["lidar_azimuth"].shape, 30.0, np.float32)
    rec, ys, crowd = {}, [], clb.crowds([v])[0]
    for k in range(n_t):
        view = clb.teacher_view(crowd.pose, crowd.prev, twist)
        xy, phi, d, progress, arrived = carrot.step(pose)
        people = np.c_[view["people_pose"][:, :2], view["people_vel"]]
        u, y = drv.step(k, pose, twist[[0, 2]], xy, scan, scene["lidar_azimuth"], people)
        ys.append(y)
        crowd.step(pose)  # the people's next poses, against this step's base pose
        cmd = hmc.smooth(cmd, hmc.hm_c(hmc.saturate(u)), DT)
        co, si = np.cos(pose[2]), np.sin(pose[2])
        row = {
            "t": k * DT, "odom_pose": pose.copy(), "scan": scan, "carrot": xy,
            "goal_f": route.goal_features(phi, d), "u_goal": y, "readout": np.zeros(2), "cmd_raw": y,
            "cmd_sat": y, "cmd": cmd.copy(),
            "dn_hz": rng.normal(size=N_DN).astype(np.float32), "progress": progress, "arrived": arrived,
            "l0_protective": False, "l0_warning": False, "clearance_static": 1.0, "clearance_people": 1.0,
            "contact": False, **view,
        }  # fmt: skip
        twist = cmd.copy()  # the twist after the step: twist_fk, and the next step's twist_obs
        pose = pose + DT * np.array([cmd[0] * co - cmd[1] * si, cmd[0] * si + cmd[1] * co, cmd[2]])
        row["twist_fk"] = twist
        for key, val in row.items():
            rec.setdefault(key, []).append(val)
    arr = {k: np.asarray(x) for k, x in rec.items()} | {"route": path, "goal": np.asarray(v.goal[:2])}
    return clb.cut(arr), np.array(ys)


def save(out, e: int, v, arr: dict, arm: str, bundle_name: str, dagger_round: int, cond="nominal", seen=()):
    """One runner episode written by closed_loop_batch.save (a stand-in bundle with the arm; ``seen`` the run
    config's seen set, absent when empty); its name."""
    conds = {"nominal": None, "T4.1": "C01", "T4.S1": None, "T4.S2": None}
    cfg = SimpleNamespace(input_map="synthetic", cmd_delay_s=0.0, conditions=conds)
    b = SimpleNamespace(arms={arm: tuple(ARMS[arm])}, cfg=cfg, path=SimpleNamespace(name=bundle_name),
                        doc={"files": {}}, g_fe=0.05)  # fmt: skip
    sp = SimpleNamespace(out_dir=out, run_id=out.name, args={"envs": [e]})
    run = {"arm": arm, "condition": cond, "twin_batch": "synthetic", "seconds": 1.0,
           "flyvis_device": "cpu", "core": {}, "dagger_round": dagger_round}  # fmt: skip
    run |= {"seen": list(seen)} if seen else {}
    share = dict.fromkeys((*ctl.STAGES, "wall", "pose_err"), 0.0)
    return clb.save(sp, SimpleNamespace(usd_path="fake", textures="fake"), b, run, e, v, arr, {}, share)[0]


def test_runner_episode_labels_back_to_the_driven_command(tmp_path):
    """A runner episode carries what labels.label reads: labelled offline it gives the command the teacher
    drove, bit for bit, with people walking (people_vel as the driver read it) and twist_obs the twist at
    the observation; two runs are identical."""
    v = room(1)
    assert len(v.people) == 4

    def once(out):
        arr, y = drive(v, 15)
        name = save(out, 0, v, arr, "connectome", "b", 0)
        with np.load(out / name / "streams.npz") as z:
            z = dict(z)
        return z, y, labels.label(z, seed=3)

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (z, y, lab), (_, y2, lab2) = once(tmp_path / "a"), once(tmp_path / "b")
    assert all(np.array_equal(lab[k], lab2[k]) for k in lab) and np.array_equal(y, y2)
    assert z["people_pose"].shape == (15, 4, 3) and z["people_pose"].dtype == np.float64
    assert np.abs(z["people_vel"]).max() > 0.1  # the people walk
    np.testing.assert_array_equal(z["twist_fk"][:-1], z["twist_obs"][1:])  # the one-step shift
    np.testing.assert_array_equal(lab["y"], y)
    np.testing.assert_array_equal(lab["carrot"], z["carrot"])


def walker_room():
    """Room 1 with its people replaced by one walker coming head-on down the robot's start heading, from 3 m
    ahead to 0.5 m behind the start: in the robot's way."""
    v = room(1)
    x0, y0, h = v.start
    u = np.array([np.cos(h), np.sin(h)])
    a, b = np.array([x0, y0]) + 3.0 * u, np.array([x0, y0]) - 0.5 * u
    walker = pp.Person("walker", (tuple(a), tuple(b)), 1.0, 0.0, 2.0, (1, 0, 1))
    return dataclasses.replace(v, people=(walker,))


def test_runner_people_yield_as_in_t1_batch(tmp_path):
    """PI decision 44: a walker in the robot's way yields in the runner's loop (drive:
    closed_loop_batch.crowds and teacher_view in the runner's order) exactly as sim/tasks/t1_batch.drive steps
    its people, replayed here on the same robot poses (a fresh t1.crowd; per step people_states from its pose
    and prev, the recorded pose and velocity, then step against the observed pose): the same poses, velocities
    and teacher input step for step, bit for bit. The walker slows to a stand and leaves its scripted path;
    the episode labels back to the driven command; two runs are identical."""
    v = walker_room()
    arr, y = drive(v, 100)
    arr2, y2 = drive(v, 100)
    assert all(np.array_equal(arr[k], arr2[k]) for k in arr) and np.array_equal(y, y2)
    c = t1.crowd(v, DT)  # t1_batch.drive's lines, on the recorded robot poses
    for k, odom in enumerate(arr["odom_pose"]):
        now = c.pose[:, :2]
        teacher_in = td.people_states(now, c.prev)
        np.testing.assert_array_equal(arr["people_pose"][k], c.pose)
        np.testing.assert_array_equal(arr["people_vel"][k], c.velocity())
        np.testing.assert_array_equal(np.c_[arr["people_pose"][k][:, :2], arr["people_vel"][k]], teacher_in)
        c.step(odom)
    speed = np.hypot(*arr["people_vel"][:, 0].T)
    script = np.array([pp.pose(v.people[0], k * DT) for k in range(len(arr["t"]))])
    assert speed[1:30].min() > 0.99 and speed.min() < 0.1  # walking (from its dwell), then standing
    assert np.hypot(*(arr["people_pose"][-1, 0, :2] - script[-1, :2])) > 0.3  # off the scripted path
    name = save(tmp_path, 0, v, arr, "connectome", "b", 0)
    with np.load(tmp_path / name / "streams.npz") as z:
        np.testing.assert_array_equal(labels.label(dict(z), seed=3)["y"], y)


def pilot(tmp_path, n_ep: int = 4, n_t: int = 5):
    """A synthetic open-loop pilot as run_labels.pilot reads it: teacher-driven episodes (streams and the
    manifest labels.write checks), run_card.yaml and results.yaml, and each arm's stored states (a core
    arm's under states/, N6's under states_n6/ with its seed)."""
    d = tmp_path / "pilot"
    eps = []
    for e in range(n_ep):
        v = room(e)
        arr, _ = drive(v, n_t, dn_seed=100 + e)
        ep = tmp_path / "episodes" / f"t1-e{e:02d}"
        ep.mkdir(parents=True)
        np.savez(ep / "streams.npz", **arr, **clb.scene_streams(v))
        (ep / "manifest.yaml").write_text(
            yaml.safe_dump({"files": {"streams.npz": sha256_file(ep / "streams.npz")}})
        )
        eps.append(ep)
        rng = np.random.default_rng(e)
        for n, sub in (("connectome", "states"), ("N6-s0", "states_n6")):
            f = d / sub / n / f"{ep.name}.npz"
            f.parent.mkdir(parents=True, exist_ok=True)
            extra = {"seed": 0} if sub == "states_n6" else {}
            np.savez(f, features=rng.normal(size=(2, len(arr["t"]), N_DN)).astype(np.float32), **extra)
    (d / "run_card.yaml").write_text(yaml.safe_dump({"config": {"episodes": [str(p) for p in eps],
                                                                "teacher_seeds": [3, 4]}}))  # fmt: skip
    (d / "results.yaml").write_text(yaml.safe_dump({"teacher": {"g_hat_used": [False]}}))
    return d


def bundle(tmp_path, pilot_dir):
    """A bundle as controller.prepare writes it for a core arm and an N6 arm (the law, the readouts fitted
    on the pilot's states and labels, indices and the core arm's weights)."""
    from flybrain.openloop.blocks import episode_blocks
    from flybrain.readout.goal import linear_law

    d = tmp_path / "bundle" / "b0123"
    d.mkdir(parents=True)
    eps, labs, _ = run_labels.pilot(pilot_dir)
    rng = np.random.default_rng(31)
    law = (rng.normal(size=(3, 2)) * 0.1, np.array([0.2, 0.0]))
    np.savez(d / "law.npz", A=law[0], c=law[1])
    files = ctl.state_files(pilot_dir, ARMS, eps)
    f_c, y = (np.concatenate([lb[k] for lb in labs]) for k in ("f_c", "y"))
    blocks = episode_blocks([len(lb["t"]) for lb in labs])
    for n, f in ctl.fit_readouts(files, y - linear_law(law, f_c), blocks, ctl.n6_seeds(ARMS)).items():
        np.savez(d / ctl.readout_file(n), **f)
    np.savez(d / "indices.npz", vpn_idx=np.arange(3), dn_idx=np.arange(N_DN), vpn_ids=np.arange(3))
    indptr = np.r_[0, np.ones(8, int)]  # one edge in an 8-neuron core
    np.savez(
        d / "weights_syn.npz",
        data=np.ones(1),
        indices=np.zeros(1, int),
        indptr=indptr,
        shape=np.array([8, 8]),
    )
    doc = {"config": {"pilot": str(pilot_dir), "arms": ARMS}, "pilot_episodes": [p.name for p in eps],
           "sources": {"states": {n: [sha256_file(f) for f in fs] for n, fs in files.items()}}, "g_fe": 0.05,
           "files": {f.name: sha256_file(f) for f in sorted(d.glob("*.npz"))}}  # fmt: skip
    (d / "bundle.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    return d


def rounds(tmp_path, k: int, per_arm: int, n_t: int = 4, cond: str = "nominal") -> list:
    """Round k's runs: one batched run per arm of ``per_arm`` runner episodes driven at DAgger round k - 1
    under condition ``cond``."""
    runs = []
    for arm in ARMS:
        out = tmp_path / f"r{k}-{arm}-{cond}"
        out.mkdir()
        for e in range(per_arm):
            arr, _ = drive(room(e), n_t, dn_seed=1000 * k + 10 * e + len(arm))
            save(out, e, room(e), arr, arm, "b0123", k - 1, cond)
        runs.append(out)
    return runs


def test_core_dagger_rounds_on_synthetic_episodes(tmp_path, monkeypatch):
    """next_round on a synthetic bundle and runner episodes (the schedule's 20 episodes per round lowered to
    2 here): round 1 rebuilds the teacher round (equal to the bundle's own fit), labels the episodes, refits
    both arms and writes readout_<name>.dagger1.npz and dagger1.yaml beside the bundle's; Bundle reads them
    at dagger_round 1 and the bundle's own at 0; round 2 checks round 1's fit against the stored one; a
    round already written, a wrong count and an episode of the wrong round are refused. Two runs (labels
    redone) give identical readouts."""
    monkeypatch.setattr(il_core, "EPISODES_PER_ROUND", 2)
    monkeypatch.setattr(run_labels, "OUT", tmp_path / "labels")
    b = bundle(tmp_path, pilot(tmp_path))
    r1, r2 = rounds(tmp_path, 1, 2), rounds(tmp_path, 2, 2)
    twin = tmp_path / "twin" / b.name
    shutil.copytree(b, twin)

    out = dagger.next_round(b, [r1])
    doc = yaml.safe_load(out.read_text())
    assert out.name == "dagger1.yaml" and doc["teacher_seed"] == 3
    assert sorted(doc["files"]) == ["readout_N6-s0.dagger1.npz", "readout_connectome.dagger1.npz"]
    assert [len(r) for r in doc["readouts"]["connectome"]["episodes"]] == [2]
    assert {ep["condition"] for ep in doc["readouts"]["connectome"]["episodes"][0]} == {"nominal"}
    assert doc["readouts"]["N6-s0"]["samples"] == 4 * 5 + 2 * 4  # the teacher round's steps and round 1's
    for n in ("connectome", "N6-s0"):
        new, old = np.load(b / ctl.readout_file(n, 1)), np.load(b / ctl.readout_file(n))
        assert new["W"].shape == old["W"].shape == (N_DN, 2) and not np.array_equal(new["W"], old["W"])

    monkeypatch.setattr(run_labels, "OUT", tmp_path / "labels-again")
    dagger.next_round(twin, [r1])
    for f in doc["files"]:
        z, z2 = np.load(b / f), np.load(twin / f)
        assert all(np.array_equal(z[k], z2[k]) for k in z.files)

    front = SimpleNamespace(grey_current=lambda: np.zeros(3), chain=SimpleNamespace(op=SimpleNamespace(
        vpn_ids=np.arange(3))))  # fmt: skip
    cfg = SimpleNamespace(arms={a: tuple(x) for a, x in ARMS.items()})
    for k in (0, 1):
        ro = ctl.Bundle(b, cfg, front, k).readouts
        for a, (_, n, *_) in ARMS.items():
            want = np.load(b / ctl.readout_file(n, k))
            assert all(np.array_equal(ro[a][key], want[key]) for key in want.files)

    with pytest.raises(FileExistsError, match="round 1 is already written"):
        dagger.next_round(b, [r1])
    with pytest.raises(ValueError, match="round 0; round 2 takes"):
        dagger.next_round(b, [r1, r1])
    monkeypatch.setattr(il_core, "EPISODES_PER_ROUND", 3)
    with pytest.raises(ValueError, match=r"\[2\] episodes in rounds 1 to 1"):
        dagger.next_round(_fresh(b, tmp_path), [r1])
    monkeypatch.setattr(il_core, "EPISODES_PER_ROUND", 2)
    out2 = dagger.next_round(b, [r1, r2])
    assert (
        yaml.safe_load(out2.read_text())["round"] == 2 and (b / ctl.readout_file("connectome", 2)).is_file()
    )
    with pytest.raises(ValueError, match="schedule has rounds 1 to 3"):
        dagger.next_round(b, [r1, r2, r2, r2])


def test_dagger_refuses_a_run_listed_twice_in_a_round(tmp_path, monkeypatch):
    """A run named twice in one round would aggregate its episodes twice (a one-episode run listed twice
    meets a two-episode count): next_round and driven refuse it; nothing is written beside the bundle."""
    monkeypatch.setattr(il_core, "EPISODES_PER_ROUND", 2)
    monkeypatch.setattr(run_labels, "OUT", tmp_path / "labels")
    b = bundle(tmp_path, pilot(tmp_path))
    before = sorted(f.name for f in b.iterdir())
    r = rounds(tmp_path, 1, 1)[0]
    with pytest.raises(ValueError, match="listed twice in this round"):
        dagger.next_round(b, [[r, r]])
    assert sorted(f.name for f in b.iterdir()) == before
    with pytest.raises(ValueError, match="listed twice in this round"):
        dagger.driven([r, r], "ab" * 32)


def _fresh(b, tmp_path):
    """A copy of the bundle with no DAgger round written (the same directory name)."""
    d = tmp_path / "fresh" / b.name
    d.mkdir(parents=True)
    for f in ("bundle.yaml", *yaml.safe_load((b / "bundle.yaml").read_text())["files"]):
        shutil.copyfile(b / f, d / f)
    return d


def test_dagger_refuses_a_held_out_condition(tmp_path, monkeypatch):
    """docs/04 1.7: held-out perturbations never enter DAgger data. A round whose runs were driven under
    T4.1 is refused by next_round before any fit, and by driven (the IL-GRU refit's collector);
    nothing is written beside the bundle."""
    monkeypatch.setattr(il_core, "EPISODES_PER_ROUND", 2)
    monkeypatch.setattr(run_labels, "OUT", tmp_path / "labels")
    b = bundle(tmp_path, pilot(tmp_path))
    before = sorted(f.name for f in b.iterdir())
    held = rounds(tmp_path, 1, 2, cond="T4.1")
    for _ in range(2):  # deterministic: the same refusal twice
        with pytest.raises(ValueError, match=r"condition T4\.1 is held out"):
            dagger.next_round(b, [held])
    assert sorted(f.name for f in b.iterdir()) == before
    m = held[0] / "e00-connectome-T4.1" / "manifest.yaml"
    doc = yaml.safe_load(m.read_text())
    doc["parameters"]["policy_sha256"] = "ab" * 32  # as an IL-GRU arm's manifest names its policy
    m.write_text(yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(ValueError, match=r"condition T4\.1 is held out"):
        dagger.driven([held[0]], "ab" * 32)


def test_dagger_seen_set_is_declared_by_name(tmp_path):
    """PI decision 45: the run config's ``seen`` list reaches every manifest (absent: none) and
    dagger.seen admits nominal and the declared names only; an undeclared T4.S name is held out (the prefix
    alone admits nothing) and a declared name outside the T4.S family is refused. The same twice."""
    v = room(1)
    arr, _ = drive(v, 3)
    for k, (cond, seen) in enumerate((("T4.S1", ("T4.S1",)), ("T4.S2", ("T4.S1",)), ("T4.S1", ()),
                                      ("nominal", ()), ("T4.1", ("T4.1",)))):  # fmt: skip
        out = tmp_path / f"r{k}"
        out.mkdir()
        save(out, 0, v, arr, "connectome", "b", 0, cond, seen)
    eps = [dagger.episodes_of(tmp_path / f"r{k}")[0] for k in range(5)]
    assert [doc["parameters"]["seen"] for _, doc in eps] == [["T4.S1"], ["T4.S1"], [], [], ["T4.1"]]
    for _ in range(2):
        dagger.seen(*eps[0])
        dagger.seen(*eps[3])
        for i in (1, 2):
            with pytest.raises(ValueError, match=r"condition T4\.S[12] is held out"):
                dagger.seen(*eps[i])
        with pytest.raises(ValueError, match=r"seen set \['T4\.1'\] outside the T4\.S family"):
            dagger.seen(*eps[4])
