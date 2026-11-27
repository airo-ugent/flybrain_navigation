"""The batched closed loop: each environment of a batch gets what a one-environment controller gives it
(simulator-free, CPU)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

torch = pytest.importorskip("torch")

from flybrain.core.operating_point import poisson_events  # noqa: E402
from flybrain.openloop import states  # noqa: E402
from sim.tasks import closed_loop_batch as clb  # noqa: E402
from sim.tasks import controller as ctl  # noqa: E402
from sim.tests.test_closed_loop import sampler  # noqa: E402

MAP = ctl.REPO / "data/derived/input_map/68d9cf1e77830221"


def test_batched_sampler_and_adaptation_match_one_environment():
    s = sampler()
    lum = torch.as_tensor(np.random.default_rng(1).random((3, 4, 6, 8)), dtype=torch.float32)
    one = ctl.Sampler(s, "cpu")
    got = one(lum).numpy()
    for e in range(3):
        np.testing.assert_allclose(got[e], one(lum[e]).numpy(), rtol=1e-6, atol=1e-7)
    cols = np.random.default_rng(2).random((20, 3, 2, 721)) + np.linspace(0.2, 1.0, 20)[:, None, None, None]
    batched, each = ctl.Adaptation(s.covered, 0.5), [ctl.Adaptation(s.covered, 0.5) for _ in range(3)]
    for k in range(20):
        want = [a(c) for a, c in zip(each, cols[k], strict=True)]
        np.testing.assert_allclose(batched(cols[k]), want, rtol=1e-12)


def test_kicks_in_pieces_are_the_full_schedule():
    targets = np.ones(40, bool)
    full = poisson_events(targets, 50.0, 100, dt_ms=1.0, batch=3, seed=4)
    one = poisson_events(targets, 50.0, 100, dt_ms=1.0, batch=1, seed=4)
    got = []
    for k in range(0, 100, 7):
        e = ctl.kicks(one, k, 7, 3)
        assert (e.step >= 0).all() and (e.step < 7).all()
        got += zip(e.trial, e.neuron, e.step + k, strict=True)
    assert sorted(got) == sorted(zip(full.trial, full.neuron, full.step, strict=True))


def cpu_step(batch: int, dt_ms: float, cap: int = 1, step: str = "compiled") -> dict:
    """``states.gpu_step`` on the CPU (no graph, no compile)."""
    from flybrain.core.torch_csr import SyncFreeCSREngine

    return {"device": "cpu", "cls": SyncFreeCSREngine, "chunk_steps": round(states.FRAME_MS / dt_ms),
            "max_spikes": 256 * batch * cap, "max_edges": 8192 * batch * cap}  # fmt: skip


def run_core(cur: np.ndarray) -> np.ndarray:
    """A small core at batch len(cur) under currents (batch, frames, n_vpn); rates (frames, batch, n_dn)."""
    rng = np.random.default_rng(0)
    w = sp.random(60, 60, density=0.1, random_state=0, format="csr")
    w.data = rng.choice([-1.0, 1.0], w.nnz) * rng.integers(1, 6, w.nnz)
    cfg = SimpleNamespace(
        warmup_ms=40.0, dt=1.0, capacity=1, gain_mv=0.5, drive_hz=40.0, seed=0, s=1.0, step="compiled"
    )
    core = ctl.Core(w, np.arange(10), np.arange(60), 0.05, cfg, cur.shape[1], np.full(10, 50.0), len(cur))
    return np.stack([core.step(cur[:, k]) for k in range(cur.shape[1])])


def test_core_rows_are_one_environment_runs(monkeypatch):
    monkeypatch.setattr(states, "gpu_step", cpu_step)
    cur = np.random.default_rng(5).uniform(0.0, 400.0, (3, 12, 10))
    batched = run_core(cur)
    assert batched.any() and not np.array_equal(batched[:, 0], batched[:, 1])  # inputs differ, rates do
    for e in range(3):
        np.testing.assert_allclose(batched[:, e], run_core(cur[e : e + 1])[:, 0], rtol=1e-6, atol=1e-9)
    monkeypatch.setattr(ctl, "KICK_STEPS", 30)  # the kicks in pieces of 30 steps: the same run
    np.testing.assert_array_equal(run_core(cur), batched)


@pytest.mark.skipif(not MAP.is_dir(), reason="no map")
def test_batched_front_end_matches_one_environment():
    pytest.importorskip("flyvis")
    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd
    from flybrain.interfaces import input_map as im

    m, fe = im.load(MAP), FlyvisFrontEnd.load()
    two, one = ctl.FrontEnd(m, fe, None, "cpu", 2), ctl.FrontEnd(m, fe, None, "cpu")
    np.testing.assert_allclose(two.grey_current(), one.grey_current(), rtol=1e-6, atol=1e-6)
    h, w = one.chain.sampler.image_shape
    rgb = torch.as_tensor(np.random.default_rng(3).integers(0, 256, (3, 2, 4, h, w, 3), dtype=np.uint8))
    got = []
    for x in rgb:
        cols = two.adapt(two.sampler(ctl.luminance(x)).numpy().astype(np.float64))
        got.append(two.currents(two.nodes(cols)).numpy())
    for e in range(2):
        one.reset()
        for k in range(3):
            cols = one.adapt(one.sampler(ctl.luminance(rgb[k, e])).numpy().astype(np.float64))
            np.testing.assert_allclose(got[k][e], one.currents(one.nodes(cols)), rtol=1e-4, atol=1e-4)


def test_rate_match_throughput_and_cut():
    rng = np.random.default_rng(6)
    n = 50
    z = {"t": np.arange(n) * ctl.FRAME_S, "dn_hz": rng.uniform(0, 20, (n, 30)),
         "odom_pose": np.c_[np.linspace(0, 1, n), np.zeros((n, 2))], "progress": np.linspace(0, 1, n),
         "cmd_sat": np.zeros((n, 2)), "contact": np.zeros(n, bool), "arrived": np.zeros(n, bool)}  # fmt: skip
    m = clb.rate_match(z, z)
    assert m["match"] and m["rate_corr"] == pytest.approx(1.0) and m["path_max_gap_m"] == 0.0
    off = dict(z, dn_hz=z["dn_hz"] + 1.0, odom_pose=z["odom_pose"] + [0.0, 0.1, 0.0])
    m = clb.rate_match(off, z)
    assert not m["match"] and m["rate_mean_diff_hz"] == pytest.approx(1.0)
    assert m["path_max_gap_m"] == pytest.approx(0.1)
    sec = dict.fromkeys(ctl.STAGES, 1.0) | {"wall": 8.0}
    tp = clb.throughput(sec, 4, 100)  # 8 robot seconds in 8 s
    assert tp["robot_s_per_wall_s"] == pytest.approx(1.0) and tp["over_A1_plus_A2"] == pytest.approx(8.0)
    assert tp["env_steps_per_s"] == pytest.approx(50.0) and tp["stage_s_per_step"]["core"] == 0.01
    far = dict(z, goal=np.array([10.0, 0.0]))
    hit = dict(far, contact=np.arange(n) >= 10)
    assert len(clb.cut(hit)["t"]) == 11 and clb.cut(far) is far


def arrival_episode(n: int = 60) -> tuple[dict, np.ndarray]:
    """(streams, route) of a synthetic episode: a zigzag along a 4 m straight route, in the 0.5 m goal region
    from step 35, within the carrot's 0.3 m from step 37, then wandering sideways; progress stalls at 2.8 m
    (as the carrot's forward search does where a route doubles back). The streams carry the route and the
    room's goal (the route's end)."""
    route = np.c_[np.linspace(0.0, 4.0, 201), np.zeros(201)]
    k = np.arange(n)
    xy = np.c_[np.minimum(0.1 * k + 0.05, 3.95), 0.05 * (-1.0) ** k]
    xy[40:, 1] += np.linspace(0.1, 2.0, n - 40)  # turning on past the goal
    near = np.hypot(*(xy - route[-1]).T)
    z = {"t": k * ctl.FRAME_S, "odom_pose": np.c_[xy, np.zeros(n)], "progress": np.minimum(xy[:, 0], 2.8),
         "contact": np.zeros(n, bool), "arrived": near <= 0.3, "route": route, "goal": route[-1]}  # fmt: skip
    return z, route


def test_episode_ends_at_the_goal_radius_without_a_snap():
    """PI decision 18: the streams stop at the first step within navigation.GOAL_M (0.5 m, docs/04 1.8) of the
    room's goal, not at the carrot's 0.3 m; no snap (PI decision 21 withdrew it). Streams without a goal
    (the scripted-drive runs) end at the route's end past half the route, as before."""
    from flybrain.metrics import navigation as nav

    z, route = arrival_episode()
    t, xy, n = z["t"], z["odom_pose"][:, :2], len(z["t"])
    assert nav.GOAL_M == 0.5 and int(np.argmax(z["arrived"])) == 37  # the carrot's flag comes two steps later
    assert clb.goal_step(z) == 35 and clb.end_of(z) == (36, "arrival")
    assert clb.in_goal(xy[35], route[-1]) and not clb.in_goal(xy[34], route[-1])
    assert clb.goal_step(dict(z, goal=xy[3])) == 0  # the room's goal: no half-route guard
    old = {k: v for k, v in z.items() if k != "goal"}  # a scripted-drive run: the route's end, past half
    assert clb.goal_step(old) == 35 and clb.goal_step(dict(old, progress=np.full(n, 1.9))) is None
    c = clb.cut(z)
    assert len(c["t"]) == 36 and set(c) == set(z)
    assert np.array_equal(c["progress"], z["progress"][:36])  # the carrot's progress, not snapped
    assert clb.ending(z) == {"ended_by": "arrival", "end_step": 35, "end_t": t[35], "arrival_step": 35}
    again = clb.cut(c)  # idempotent: the runner's stored streams cut to themselves
    assert all(np.array_equal(again[k], c[k]) for k in c) and clb.ending(c) == clb.ending(z)
    assert c["route"] is route and c["goal"] is z["goal"]  # the route and the goal are left whole
    early = dict(z, contact=np.arange(n) >= 12)
    e = clb.cut(early)
    assert len(e["t"]) == 13 and clb.ending(early)["ended_by"] == "contact"
    assert e["progress"][-1] == z["progress"][12]
    assert clb.end_of(dict(z, contact=np.arange(n) == 35)) == (36, "contact")
    never = dict(z, odom_pose=z["odom_pose"] - [2.0, 0.0, 0.0])
    assert clb.cut(never) is never and clb.ending(never)["arrival_step"] is None
    assert clb.end_of(never) == (n, "time")
    sec = dict.fromkeys(ctl.STAGES, 2.0) | {"wall": 40.0, "steps": 100, "pose_err": 1e-5}
    sh = clb.share(sec, 4, 25)  # 25 of the batch's 100 steps, a quarter of each
    assert sh["wall"] == pytest.approx(40.0 / 16) and sh["core"] == pytest.approx(2.0 / 16)
    assert sh["pose_err"] == 1e-5


def test_rescore_of_stored_runs_under_the_goal_radius(tmp_path):
    """The scorer's --end-rule: ``stored`` scores the streams as stored (a scripted-drive episode the
    decision-6 runner cut at the carrot's 0.3 m, without a stored goal, and a whole one with the room's goal,
    each checked against its manifest); ``goal`` cuts both at the 0.5 m goal region without a rerun, into a
    different output key, with decision 21's reference: the straight line to the region edge for the
    floor-plan-free episode, the free-space path round a wall for the other."""
    import importlib.util

    import yaml

    from flybrain.connectome.sources import sha256_file
    from flybrain.metrics import navigation as nav

    script = ctl.REPO / "scripts/score_closed_loop.py"
    spec = importlib.util.spec_from_file_location("score_closed_loop", script)
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    z, route = arrival_episode()
    n = len(z["t"])
    z |= {"l0_protective": np.zeros(n, bool), "l0_warning": np.zeros(n, bool), "clearance_static": np.ones(n),
          "clearance_people": np.ones(n), "u_goal": np.ones((n, 2)), "readout": np.zeros((n, 2))}  # fmt: skip
    steps = {k: v for k, v in z.items() if k not in ("route", "goal")}
    old = {k: v[:38] for k, v in steps.items()}  # the decision-6 cut: the carrot's arrived step included
    # a wall at x = 2 from y = -2.8 up to y = 0 across the straight line; footprint radius 0.25 m
    wall = {"floor_rects": np.array([[2.0, -1.4, 0.1, 2.8]]), "clutter": np.zeros((0, 5)),
            "outline": np.array([[0.25, 0.0]])}  # fmt: skip
    run = tmp_path / "derived" / "closed_loop_batch" / "20260101T000000Z"
    for room, streams, extra in (("e00", old, {}), ("e01", steps, wall | {"goal": z["goal"]})):
        ep = run / f"{room}-goal-nominal"
        ep.mkdir(parents=True)
        np.savez_compressed(ep / "streams.npz", **streams, route=route, **extra)
        m = {"room": room, "arm": "goal", "condition": "nominal", "files": {"streams.npz": sha256_file(
             ep / "streams.npz")}, "metrics": {"route_progress_m": float(streams["progress"][-1]),
             "path_length_m": nav.path_length(streams["odom_pose"])}}  # fmt: skip
        (ep / "manifest.yaml").write_text(yaml.safe_dump(m))
    stored, _, bad = sc.score_runs([run])
    assert not bad and "ended_by" not in stored
    assert stored.progress_m.tolist() == pytest.approx([2.8, 2.8]) and stored.steps.tolist() == [38, n]
    goal, _, bad = sc.score_runs([run], "goal")
    assert not bad and goal.ended_by.tolist() == ["arrival"] * 2 and goal.end_step.tolist() == [35, 35]
    path = nav.path_length(z["odom_pose"][:36])
    straight = np.hypot(*(z["odom_pose"][0, :2] - route[-1])) - nav.GOAL_M
    assert goal.reference_kind.tolist() == ["straight line (no floor plan)", "free space"]
    assert goal.reference_m[0] == pytest.approx(straight) and goal.reference_m[1] > straight  # round the wall
    assert goal.progress_m.tolist() == pytest.approx(goal.reference_m.tolist())  # in the region: all of it
    assert goal.pspl.tolist() == pytest.approx([min(1, r / path) for r in goal.reference_m])
    out = tmp_path / "out"
    keys = {}
    for rule in ("stored", "goal"):
        assert sc.main([str(run), "--root", str(out), "--end-rule", rule]) == 0
        keys[rule] = {p.name for p in (out / "derived" / "closed_loop_scores").iterdir()}
    new = keys["goal"] - keys["stored"]
    assert len(keys["stored"]) == 1 and len(new) == 1  # the rescore never lands in the stored rule's key
    res = yaml.safe_load((out / "derived" / "closed_loop_scores" / new.pop() / "results.yaml").read_text())
    assert res["end_rule"] == sc.END_RULE_NOTE and res["reference"] == sc.REFERENCE_NOTE
    assert res["reference"] == "shortest free-space path to the 0.5 m region edge (decision 21)"
    first = yaml.safe_load((out / "derived" / "closed_loop_scores" / keys["stored"].pop() / "results.yaml")
                           .read_text())  # fmt: skip
    assert "end_rule" not in first


def test_goal_arm_is_u_goal_alone():
    from flybrain.readout import hmc
    from flybrain.readout.goal import linear_law

    rng = np.random.default_rng(7)
    arms = {"connectome": ("ladder/identity/x", "connectome"), "N1-a": ("ladder/N1/a", "N1-a")}
    assert ctl.arms_of(arms) == arms | {"goal": ("ladder/identity/x", None)}
    own = arms | {"goal": ("ladder/N1/a", None)}
    assert ctl.arms_of(own) == own and ctl.arms_of({"N1-a": arms["N1-a"]}) == {"N1-a": arms["N1-a"]}
    law = (rng.normal(size=(3, 2)), rng.normal(size=2))
    r, f_c = rng.uniform(0, 30, (4, 9)), rng.normal(size=(4, 3))
    goal = ctl.command(law, ctl.zero_readout(9), r, f_c)
    assert not goal["readout"].any()
    np.testing.assert_array_equal(goal["u_goal"], linear_law(law, f_c))
    np.testing.assert_array_equal(goal["cmd"], hmc.saturate(linear_law(law, f_c)))
    ro = {"mu": np.zeros(9), "sd": np.ones(9), "W": rng.normal(size=(9, 2)), "b": np.zeros(2)}
    assert ctl.command(law, ro, r, f_c)["readout"].any()  # a rung arm's readout moves the command


def test_poisson_seed_reaches_the_core(monkeypatch):
    monkeypatch.setattr(states, "gpu_step", cpu_step)
    cfg = ctl.load_config(ctl.REPO / "experiments/E3_closedloop/closed_loop_k5.yaml")
    same, core = clb.core_settings(cfg, {"arm": "goal"})
    assert same is cfg and core == {"step": "compiled", "engine_seed": cfg.seed, "poisson_seed": cfg.seed}
    run = {"step": "deterministic", "poisson_seed": 3}
    det, core = clb.core_settings(cfg, run)
    assert det.step == "deterministic" and cfg.step == "compiled"  # the bundle config itself is untouched
    assert core == {"step": "deterministic", "engine_seed": 0, "poisson_seed": 3}

    w = sp.random(60, 60, density=0.1, random_state=0, format="csr")
    small = SimpleNamespace(warmup_ms=40.0, dt=1.0, capacity=1, gain_mv=0.5, drive_hz=40.0, seed=0, s=1.0,
                            step="compiled")  # fmt: skip
    b = SimpleNamespace(law=None, readouts={"goal": ctl.zero_readout(60)}, grey=np.full(10, 50.0), cfg=small,
                        weights={"x": w}, arms={"goal": ("x", None)}, vpn_idx=np.arange(10),
                        dn_idx=np.arange(60), g_fe=0.05)  # fmt: skip
    front = SimpleNamespace(reset=lambda: None, n=2)
    default = ctl.Controller(b, front, "goal", 5)
    assert default.core.poisson_seed == 0
    seeded = ctl.Controller(b, front, "goal", 5, poisson_seed=7)
    assert seeded.core.poisson_seed == 7
    n_steps = 40 + 5 * 20  # warm-up and five 20 ms frames
    for c, seed in ((default, 0), (seeded, 7)):
        want = poisson_events(np.ones(60, bool), 40.0, n_steps, dt_ms=1.0, batch=1, seed=seed)
        np.testing.assert_array_equal(c.core.ev.step, want.step)
        np.testing.assert_array_equal(c.core.ev.neuron, want.neuron)
    assert not np.array_equal(default.core.ev.step, seeded.core.ev.step)


def test_t1_rooms_and_routes_from_a_t1_batch_manifest(tmp_path):
    """The runner's rooms: redrawn from a T1 batch's manifests (as sim/tasks/t1_batch.py writes them) and
    checked against them; routes from each room's start to its goal. No Isaac."""
    import yaml

    from flybrain.metrics.navigation import GOAL_M
    from sim.scenes import route, t1

    drawn = [t1.draw(e, t1.seed("train", e), "nominal") for e in range(2)]
    names = [f"b-e{e:02d}" for e in range(2)]
    (tmp_path / "batch.yaml").write_text(yaml.safe_dump({"episodes": names}))
    for name, v in zip(names, drawn, strict=True):
        (tmp_path / name).mkdir()
        env = {"env_id": v.env_id, "condition": v.condition, "episode_seed": v.seed, "variant": v.record()}
        (tmp_path / name / "manifest.yaml").write_text(yaml.safe_dump(clb.plain({"environment": env})))
    rooms = clb.t1_rooms(tmp_path, [1, 0])
    assert [v.env_id for v in rooms] == [1, 0]
    assert clb.plain(rooms[0].record()) == clb.plain(drawn[1].record())
    for v in rooms:
        r = route.of_room(v)
        np.testing.assert_allclose(r[0], v.start[:2], atol=1e-9)
        assert np.hypot(*(r[-1] - v.goal[:2])) <= GOAL_M
        assert clb.in_goal(r[-1], np.asarray(v.goal[:2])) and not clb.in_goal(r[0], np.asarray(v.goal[:2]))
    with pytest.raises(ValueError, match="holds 2 rooms"):
        clb.t1_rooms(tmp_path, [2])
    m = tmp_path / names[0] / "manifest.yaml"
    doc = yaml.safe_load(m.read_text())
    doc["environment"]["variant"]["path_m"] += 1.0
    m.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="differs from its manifest"):
        clb.t1_rooms(tmp_path, [0])
    doc["environment"] = {"env_id": 0, "condition": "nominal", "room_seed": 100, "people_seed": 10100}
    m.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="not a T1 room"):
        clb.t1_rooms(tmp_path, [0])


class FakeFront:
    """A front end on synthetic frames for ``n`` environments: columns the per-camera mean luminance,
    currents (float64 tensors, as FrontEnd.currents gives them) a fixed linear map of them."""

    def __init__(self, n: int, n_vpn: int):
        self.n, self.fe = n, SimpleNamespace(device="cpu")
        self.m = np.random.default_rng(9).normal(size=(4, n_vpn)) * 100.0

    def reset(self) -> None:
        pass

    def sampler(self, lum):
        return lum.mean((-2, -1))

    def adapt(self, cols: np.ndarray) -> np.ndarray:
        return cols

    def nodes(self, cols: np.ndarray) -> np.ndarray:
        return cols

    def currents(self, nodes: np.ndarray):
        return torch.as_tensor(nodes @ self.m)


def test_n6_arm_is_the_offline_n6_on_the_same_currents():
    """An arm of kind N6 runs NoCore in the core's place: on a synthetic frame sequence its filtered currents
    equal n6_vector of the held currents (states.held, float32 as the pilot's) bit for bit, its state the
    stored form (n6.features) to 1e-12 (the projection's product differs in its last bits by shape), and
    the command u_goal plus the readout of that state; two runs are identical."""
    from flybrain.ladder import n6
    from flybrain.readout.features import n6_vector
    from flybrain.readout.goal import linear_law
    from flybrain.readout.ridge import predict

    rng = np.random.default_rng(11)
    n_env, n_vpn, n_dn, n_t = 2, 10, 6, 40
    ro = {"mu": rng.normal(size=n_dn), "sd": rng.uniform(0.5, 2.0, n_dn), "W": rng.normal(size=(n_dn, 2)),
          "b": rng.normal(size=2)}  # fmt: skip
    b = SimpleNamespace(law=(rng.normal(size=(3, 2)), rng.normal(size=2)), readouts={"N6": ro},
                        grey=np.full(n_vpn, 50.0), arms={"N6": (ctl.N6, "N6-s3", 3)},
                        vpn_idx=np.arange(n_vpn), dn_idx=np.arange(n_dn))  # fmt: skip
    rgb = torch.as_tensor(rng.integers(0, 256, (n_t, n_env, 4, 3, 5, 3), dtype=np.uint8))
    f_c = rng.normal(size=(n_t, n_env, 3))

    def run():
        c = ctl.Controller(b, FakeFront(n_env, n_vpn), "N6", n_t)
        assert isinstance(c.core, ctl.NoCore)
        out = [c.step(rgb[k], f_c[k], np.zeros((n_env, 3))) for k in range(n_t)]
        return c, {k: np.stack([o[k] for o in out]) for k in out[0] if k != "times"}

    (c, a), (_, again) = run(), run()
    assert all(np.array_equal(a[k], again[k]) for k in a)
    front = FakeFront(n_env, n_vpn)
    cur = np.stack([front.currents(front.sampler(ctl.luminance(rgb[k])).numpy().astype(np.float64)).numpy()
                    for k in range(n_t)])  # fmt: skip
    for e in range(n_env):
        held = states.held(cur[:, e], b.grey)
        np.testing.assert_array_equal(c.core.x[e], n6_vector(held)[-1])
        x = n6.features(held[None], n_dn, 3)[0]
        np.testing.assert_allclose(c.core.x[e] @ c.core.proj, x[-1], rtol=1e-12)
        np.testing.assert_allclose(a["dn_hz"][:, e], x.astype(np.float32), rtol=1e-6)
        np.testing.assert_allclose(a["readout"][:, e], predict(ro, x), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(a["u_goal"][:, e], linear_law(b.law, f_c[:, e]), rtol=1e-12)
    np.testing.assert_array_equal(c.core.proj, n6.projection(n_vpn, n_dn, 3))


def test_n6_readout_fits_from_its_stored_states(tmp_path):
    """The bundle's N6 readout: RO-lin on the nominal row of states_n6/<name>/<episode>.npz (n6.features,
    float32, with the seed), as a core arm's on its pilot states; recovered on synthetic labels, the same
    twice, refused on a seed that is not the arm's. instances() leaves the N6 arm out."""
    from flybrain.ladder import n6
    from flybrain.openloop.blocks import episode_blocks
    from flybrain.readout.ridge import predict, r2

    rng = np.random.default_rng(12)
    n_vpn, n_dn, n_t = 10, 6, 80
    files, feats = [], []
    for i in range(8):
        held = rng.uniform(0.0, 400.0, (2, n_t, n_vpn)).astype(np.float32)  # nominal and one more row
        f = tmp_path / "states_n6" / "N6-s3" / f"ep{i:02d}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, features=n6.features(held, n_dn, 3).astype(np.float32), seed=3)
        files.append(f)
        feats.append(np.load(f)["features"][0].astype(np.float64))
    x = np.concatenate(feats)
    e = x @ rng.normal(size=(n_dn, 2)) + [0.1, -0.2] + rng.normal(scale=1e-3, size=(len(x), 2))
    blocks = episode_blocks([n_t] * 8)
    fits = ctl.fit_readouts({"N6-s3": files}, e, blocks, {"N6-s3": 3})
    assert set(fits) == {"N6-s3"} and (r2(e, predict(fits["N6-s3"], x)) > 0.99).all()
    again = ctl.fit_readouts({"N6-s3": files}, e, blocks, {"N6-s3": 3})
    assert all(np.array_equal(fits["N6-s3"][k], again["N6-s3"][k]) for k in fits["N6-s3"])
    with pytest.raises(ValueError, match="projection seed 3, the arm's is 4"):
        ctl.fit_readouts({"N6-s3": files}, e, blocks, {"N6-s3": 4})
    arms = {"connectome": ("ladder/identity/x", "connectome"), "N6": (ctl.N6, "N6-s3", 3)}
    assert ctl.instances(ctl.arms_of(arms)) == {"ladder/identity/x"}


def test_scorer_arm_classes_on_synthetic_scores():
    """The scorer's three classes: the criterion pools the rung instances only (N5 and N1 here, never N6,
    IL-GRU or the Nav2 stand-in), the reference arms are reported beside them (outcomes: success, mean pSPL
    and contacts per arm and condition), the table carries the class and both figures build."""
    import importlib.util

    import pandas as pd

    script = ctl.REPO / "scripts/score_closed_loop.py"
    spec = importlib.util.spec_from_file_location("score_closed_loop", script)
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    rng = np.random.default_rng(13)
    arms = ["connectome", "N5-a", "N5-b", "N1-a", "N1-b", "goal", "N6", "il_gru", "nav2_standin"]
    rows = [{"room": f"r{i}", "arm": a, "condition": c, "pspl": rng.uniform(),
             "success": bool(rng.integers(2)), "collisions": int(rng.integers(2)), "protective_per_km": 0.0,
             "clearance_people_min_m": 1.0, "readout_share_omega": 0.5}
            for a in arms for c in ("nominal", "T4.1") for i in range(4)]  # fmt: skip
    df = pd.DataFrame(rows)
    assert [sc.arm_class(a) for a in arms] == ["connectome", *["rung"] * 4, *["reference"] * 4]
    assert sc.arm_order(arms[::-1])[:5] == ["connectome", "N1-a", "N1-b", "N5-a", "N5-b"]
    res = sc.criterion(df)
    assert set(res["criterion"]) == {"N5", "N1", "type-level (N3c stand-in)"}
    assert all(res["criterion"][r]["K"] == 2 for r in ("N5", "N1"))
    assert set(res["floor_beats_goal"]) == {"N5-a", "N5-b", "N1-a", "N1-b"}
    assert {a for a, v in res["arms"].items() if v["class"] == "reference"} == set(arms[5:])
    out = sc.outcomes(df)
    assert len(out) == 2 * len(arms) and (out.episodes == 4).all()
    one = out[(out.arm == "il_gru") & (out.condition == "T4.1")].iloc[0]
    d = df[(df.arm == "il_gru") & (df.condition == "T4.1")]
    assert one["class"] == "reference" and one.success_rate == d.success.mean()
    assert one.pspl_mean == pytest.approx(d.pspl.mean()) and one.contacts_per_episode == d.collisions.mean()
    tab = sc.table(res)
    assert tab["class"].tolist() == ["connectome", *["rung"] * 4, *["reference"] * 4]
    assert tab[tab["class"] == "reference"].K.isna().all()  # no rung verdict on a reference arm
    assert out.equals(sc.outcomes(df)) and sc.table(res).equals(tab)
    sc.figure(df)
    sc.criterion_figure(res)
