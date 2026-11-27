"""The IL-GRU arm of the batched closed loop and its DAgger round on T1 rooms (simulator-free, CPU): a tiny
GRU fitted on synthetic observations drives the batched controller as the one-environment policy of
sim/tasks/dagger.py did; a round's episodes on a synthetic T1 batch carry what the teacher and the refit read.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from baselines import common as c  # noqa: E402
from baselines import il_gru as g  # noqa: E402
from flybrain.connectome.sources import sha256_file  # noqa: E402
from sim.tasks import closed_loop_batch as clb  # noqa: E402
from sim.tasks import controller as ctl  # noqa: E402

ARM, H, W = "il_gru", 3, 5  # the arm's name (the scorer's reference name), the synthetic images' size


class GruFront:
    """A front end on synthetic frames for ``n`` environments: columns (n, 2, 721) a fixed linear map of the
    luminance (no adaptation, no flyvis: the IL-GRU arm reads luminance only) and sectors of synthetic
    column directions."""

    def __init__(self, n: int):
        rng = np.random.default_rng(21)
        self.n, self.fe = n, SimpleNamespace(device="cpu")
        self.m = torch.as_tensor(rng.random((4 * H * W, 2 * 721)) * 2 / (4 * H * W), dtype=torch.float32)
        self.sec = c.sectors(rng.uniform(-180, 180, (2, 721)), rng.random((2, 721)) > 0.1)
        self.chain = SimpleNamespace(op=SimpleNamespace(vpn_ids=np.arange(3)))

    def reset(self) -> None:
        pass

    def sampler(self, lum):
        return (lum.reshape(len(lum), -1) @ self.m).reshape(-1, 2, 721)

    def adapt(self, cols: np.ndarray) -> np.ndarray:
        return cols

    def grey_current(self) -> np.ndarray:
        return np.zeros(3)


def policy(tmp_path):
    """A lum-matched GRU (70 inputs, 11 units) fitted on CPU on synthetic observation rows and labels at a
    fixed configuration; its npz."""
    rng = np.random.default_rng(22)
    x = rng.normal(size=(3 * 40, c.N_SECTORS + c.N_GOAL)).astype(np.float32)
    blocks = np.repeat(np.arange(3), 40)
    y = np.c_[0.1 * x[:, 0] - 0.05 * x[:, -6], 0.3 * x[:, -4]]
    m = g.fit(x, y, blocks, matched=True, tag="lum", config=(1e-2, 0.0, 20))
    assert (m["n_in"], m["hidden"], m["P"].size, g.trainable(m)) == (70, 11, 0, 2763)
    return g.save(m, tmp_path / "policy.npz")


def bundle(tmp_path, policy_npz):
    """A bundle directory as controller.prepare writes it for an IL-GRU arm (indices, law, the policy's
    copy, bundle.yaml with every file's SHA-256), read through controller.Bundle."""
    import shutil

    rng = np.random.default_rng(23)
    d = tmp_path / "bundle"
    d.mkdir()
    np.savez(d / "indices.npz", vpn_idx=np.arange(3), dn_idx=np.arange(4), vpn_ids=np.arange(3))
    np.savez(d / "law.npz", A=rng.normal(size=(3, 2)) * 0.1, c=np.array([0.2, 0.0]))
    shutil.copyfile(policy_npz, d / f"policy_{ARM}.npz")
    files = {f.name: sha256_file(f) for f in sorted(d.glob("*.npz"))}
    (d / "bundle.yaml").write_text(yaml.safe_dump({"files": files, "g_fe": 0.05, "labels": "synthetic"}))
    cfg = SimpleNamespace(arms={ARM: (ctl.IL_GRU, str(policy_npz))}, input_map="synthetic", cmd_delay_s=0.02,
                          conditions={"nominal": None})  # fmt: skip
    return ctl.Bundle(d, cfg, GruFront(1))


def policy_steps(model, sec, law, cols, f_c, twist) -> dict:
    """sim/tasks/dagger.py's Policy (before sprint 30a) in one environment on the same columns (T, 2, 721),
    f_c and twist (T, 3): il_gru.Stepper on the previous frame's observation, added to the law's u_goal."""
    from baselines.common import observation, sensor
    from flybrain.readout import hmc
    from flybrain.readout.goal import linear_law

    st, prev, out = g.Stepper(model), None, {"readout": [], "raw": [], "cmd": [], "obs": []}
    for k in range(len(cols)):
        ro = st.step(prev)
        raw = linear_law(law, f_c[k][None])[0] + ro
        prev = observation(sensor(model["kind"], model["size"], {"columns": cols[k]}, sec), f_c[k], twist[k])
        for key, v in zip(out, (ro, raw, hmc.saturate(raw), prev), strict=True):
            out[key].append(v)
    return {k: np.array(v) for k, v in out.items()}


def test_il_gru_arm_steps_as_the_one_environment_policy(tmp_path):
    """The bundle's IL-GRU arm (controller.Gru through Controller, three environments in lockstep) gives each
    environment the one-environment policy's residual, command and observation rows on the same frames:
    the float32 sector means and GRU products at batch 3 against batch 1 differ in their last bits, so to
    rtol 1e-6, atol 1e-7 (measured: rows 3.5e-7 relative, residual and command 5.7e-8 absolute; f_c and
    twist in the rows bit for bit);
    two runs are identical; a policy of another sensor kind is refused."""
    b = bundle(tmp_path, policy(tmp_path))
    assert ctl.instances(b.arms) == set() and set(b.policies) == {ARM}
    np.testing.assert_array_equal(b.readouts[ARM]["W"], np.eye(2))
    rng = np.random.default_rng(24)
    n_env, n_t = 3, 30
    rgb = torch.as_tensor(rng.integers(0, 256, (n_t, n_env, 4, H, W, 3), dtype=np.uint8))
    f_c, twist = rng.normal(size=(n_t, n_env, 3)), rng.normal(size=(n_t, n_env, 3)) * 0.2

    def run():
        ctr = ctl.Controller(b, GruFront(n_env), ARM, n_t)
        assert isinstance(ctr.core, ctl.Gru) and ctr.cur is None
        out = [ctr.step(rgb[k], f_c[k], twist[k]) for k in range(n_t)]
        return {k: np.stack([o[k] for o in out]) for k in out[0] if k != "times"}

    a, again = run(), run()
    assert all(np.array_equal(a[k], again[k]) for k in a)
    front = GruFront(n_env)
    cols = np.stack([front.sampler(ctl.luminance(rgb[k])).numpy().astype(np.float64) for k in range(n_t)])
    for e in range(n_env):
        want = policy_steps(b.policies[ARM], front.sec, b.law, cols[:, e], f_c[:, e], twist[:, e])
        np.testing.assert_allclose(a["obs"][:, e], want["obs"], rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(a["obs"][:, e, -6:], want["obs"][:, -6:])  # f_c and twist exactly
        np.testing.assert_allclose(a["readout"][:, e], want["readout"], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(a["raw"][:, e], want["raw"], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(a["cmd"][:, e], want["cmd"], rtol=1e-6, atol=1e-7)
    assert np.abs(a["readout"]).min() > 0  # the residual moves the command
    np.testing.assert_array_equal(a["dn_hz"], a["readout"].astype(np.float32))  # the core slot's output
    with pytest.raises(ValueError, match="sensor 'vpn', the arm reads 'lum'"):
        ctl.Gru(b.policies[ARM] | {"kind": "vpn"}, front.sec)


def test_policy_of_the_old_form_is_refused_by_name(tmp_path):
    """il_gru.load reads the current form and refuses the form before the sprint 12 quality pass (no sensor
    kind or size, as data/derived/il_gru/{1d65478f9aead648, 95578aedac51035f} hold), naming the field."""
    path = policy(tmp_path)
    m = g.load(path)
    assert (m["kind"], m["size"]) == ("lum", "matched")
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    np.savez(tmp_path / "old.npz", **{k: v for k, v in d.items() if k not in ("kind", "size")})
    with pytest.raises(ValueError, match=r"no 'kind' or 'size' field: a policy of the form before"):
        g.load(tmp_path / "old.npz")
    np.savez(tmp_path / "half.npz", **{k: v for k, v in d.items() if k != "size"})
    with pytest.raises(ValueError, match=r"no 'size' field"):
        g.load(tmp_path / "half.npz")


def t1_batch(tmp_path, n: int = 2):
    """A synthetic T1 twin batch as sim/tasks/t1_batch.py writes its manifests (no Isaac)."""
    from sim.scenes import t1

    d = tmp_path / "batch"
    d.mkdir()
    names = [f"b-e{e:02d}" for e in range(n)]
    (d / "batch.yaml").write_text(yaml.safe_dump({"episodes": names, "parameters": {"seconds": 90.0}}))
    for e, name in enumerate(names):
        v = t1.draw(e, t1.seed("train", e), "nominal")
        env = {"env_id": v.env_id, "condition": v.condition, "episode_seed": v.seed, "variant": v.record()}
        (d / name).mkdir()
        (d / name / "manifest.yaml").write_text(yaml.safe_dump(clb.plain({"environment": env})))
    return d


def test_dagger_round_on_t1_rooms_with_a_fake_environment(tmp_path):
    """A DAgger round's path on T1 rooms: rl_env.rooms and routes give the T1 batch's rooms and planner
    routes; a fake environment (unicycle steps, synthetic frames) runs the IL-GRU arm in lockstep; the
    batched runner's save writes each episode with its observation rows and the teacher's scene facts;
    dagger.driven finds the round's episodes by the policy's hash. Deterministic over two runs."""
    from flybrain.readout import hmc
    from flybrain.teacher.labels import scene
    from sim.scenes import route
    from sim.tasks import dagger, rl_env

    batch = t1_batch(tmp_path)
    rooms, seconds = rl_env.rooms(batch, 2)
    assert seconds == 90.0 and [v.env_id for v in rooms] == [0, 1]
    routes = rl_env.routes(rooms, seconds)
    for v, r in zip(rooms, routes, strict=True):
        np.testing.assert_array_equal(r, route.of_room(v))
    with pytest.raises(ValueError, match="holds 2 rooms"):
        rl_env.rooms(batch, 3)
    b = bundle(tmp_path, policy(tmp_path))
    n, n_t, dt = len(rooms), 25, 0.02
    frames = np.random.default_rng(25).integers(0, 256, (n_t, n, 4, H, W, 3), dtype=np.uint8)

    def rollout(out_dir):
        ctr = ctl.Controller(b, GruFront(n), ARM, n_t)
        pose, twist = np.array([v.start for v in rooms], float), np.zeros((n, 3))
        carrots, rec = [route.Carrot(r) for r in routes], [{} for _ in range(n)]
        for k in range(n_t):
            goal = [carrots[e].step(pose[e]) for e in range(n)]
            f_c = np.array([route.goal_features(x[1], x[2]) for x in goal])
            out = ctr.step(torch.as_tensor(frames[k]), f_c, twist)
            twist = hmc.hm_c(out["cmd"])
            for e in range(n):
                row = {"t": k * dt, "odom_pose": pose[e].copy(), "twist_fk": twist[e],
                       "u_goal": out["u_goal"][e], "readout": out["readout"][e], "cmd_raw": out["raw"][e],
                       "cmd_sat": out["cmd"][e], "dn_hz": out["dn_hz"][e], "columns": out["columns"][e],
                       "carrot": goal[e][0], "goal_f": f_c[e], "progress": goal[e][3], "arrived": goal[e][4],
                       "l0_protective": False, "l0_warning": False, "clearance_static": 1.0,
                       "clearance_people": 1.0, "contact": False, "people_pose": np.zeros((0, 3), np.float32),
                       "obs": out["obs"][e]}  # fmt: skip
                for key, val in row.items():
                    rec[e].setdefault(key, []).append(val)
            co, si, (vx, vy, om) = np.cos(pose[:, 2]), np.sin(pose[:, 2]), twist.T
            pose += dt * np.c_[vx * co - vy * si, vx * si + vy * co, om]
        sp = SimpleNamespace(out_dir=out_dir, run_id=out_dir.name, args={"envs": list(range(n))})
        run = {"arm": ARM, "condition": "nominal", "twin_batch": str(batch), "seconds": n_t * dt,
               "flyvis_device": "cpu", "core": {}}  # fmt: skip
        share = dict.fromkeys((*ctl.STAGES, "wall", "pose_err"), 0.0)
        for e, v in enumerate(rooms):
            arr = {k: np.asarray(x) for k, x in rec[e].items()}
            arr = clb.cut(arr | {"route": routes[e], "goal": np.asarray(v.goal[:2])})
            clb.save(sp, SimpleNamespace(usd_path="fake", textures="fake"), b, run, e, v, arr, {}, share)
        return rec

    (tmp_path / "r1").mkdir()
    (tmp_path / "r2").mkdir()
    rec, again = rollout(tmp_path / "r1"), rollout(tmp_path / "r2")
    assert all(np.array_equal(rec[e][k], again[e][k]) for e in range(n) for k in rec[e])
    sha = b.doc["files"][f"policy_{ARM}.npz"]
    eps = dagger.driven([tmp_path / "r1"], sha)
    assert [d.name for d in eps] == [f"e{e:02d}-{ARM}-nominal" for e in range(n)]
    for e, (d, v) in enumerate(zip(eps, rooms, strict=True)):
        doc = yaml.safe_load((d / "manifest.yaml").read_text())
        assert doc["parameters"]["policy_sha256"] == sha and doc["environment"]["episode_seed"] == v.seed
        with np.load(d / "streams.npz") as z:
            z = dict(z)
        assert z["obs"].shape == (n_t, c.N_SECTORS + c.N_GOAL)
        np.testing.assert_array_equal(z["obs"], np.asarray(rec[e]["obs"]))
        np.testing.assert_array_equal(z["obs"][:, -6:-3], z["goal_f"].astype(np.float32))  # f_c in the row
        floor, origins, goal = scene(z)  # what the teacher reads offline
        np.testing.assert_array_equal(z["floor_rects"], v.floor_rects())
        np.testing.assert_array_equal(goal, routes[e][-1])
        assert origins.shape == (2, 2) and floor is not None
    with pytest.raises(ValueError, match="no episode of"):
        dagger.driven([tmp_path / "r1"], "0" * 64)
    np.savez(eps[0] / "streams.npz", t=np.zeros(1))
    with pytest.raises(ValueError, match="differs from its manifest"):
        dagger.driven([tmp_path / "r1"], sha)
