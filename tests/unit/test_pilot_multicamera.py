"""The open-loop pilot on multi-camera losses (docs/decisions/wp3-pilot-multicamera-loss.md): the
conditions schema, the front end through conditions.build, one ego stream per condition and block, the T1
K = 5 config."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from flybrain.connectome.sources import sha256_file
from flybrain.frontend.flyvis_wrapper import model as fv
from flybrain.openloop import cache
from flybrain.openloop import conditions as oc
from flybrain.readout.ridge import nested_cv
from scripts import run_openloop_pilot as pilot

ROOT = Path(__file__).resolve().parents[2]
T1 = ROOT / "experiments" / "E3_openloop" / "pilot_t1_k5_ego.yaml"
T = 20
GIT = {"git_sha": "x", "git_dirty": False}


def _cfg(conditions: dict, **kw) -> pilot.PilotConfig:
    return pilot.PilotConfig.model_validate(yaml.safe_load(T1.read_text()) | {"conditions": conditions} | kw)


def _episode(d: Path, seed: int, images: dict | None = None, render: str = "nominal") -> Path:
    """A synthetic recorded episode: four 2 x 2 cameras, T steps, a T1 episode_seed."""
    d.mkdir(parents=True)
    g = np.random.default_rng(seed)
    for k in cache.CAMERAS:
        rgb = (images or {}).get(k, g.integers(0, 255, (T, 2, 2, 3), dtype=np.uint8))
        np.savez(d / f"cam_{k}.npz", images=rgb)
    pose = np.cumsum(np.full((T, 3), 0.01), 0)
    np.savez(d / "streams.npz", t=np.arange(T) * 0.02, scan=np.zeros((T, 2, 4)), condition=np.array(render),
             odom_pose=pose, episode_seed=np.int64(1_000_000 + seed))  # fmt: skip
    files = {f.name: sha256_file(f) for f in d.iterdir()}
    (d / "manifest.yaml").write_text(yaml.safe_dump({"files": files}))
    return d


def _w(cam: str) -> np.ndarray:
    """(4 pixels, 6 columns) weights of one camera."""
    return np.random.default_rng(int(cam[1:])).uniform(0.0, 1.0, (4, 6))


def _lost_sampler(calls: list):
    """Stand-in for degradations.lost_sampler: the W of the kept cameras only."""

    def make(m, lost):
        calls.append(tuple(lost))
        kept = [k for k in cache.CAMERAS if k not in lost]
        w = np.stack([_w(k) if k in kept else np.zeros((4, 6)) for k in cache.CAMERAS])

        def sample(f):  # (chunk, cams, 2, 2) luminance -> (chunk, 2 eyes, 3 columns)
            return np.einsum("tcp,cpk->tk", f.reshape(len(f), 4, 4), w).reshape(len(f), 2, 3)

        return SimpleNamespace(cam_ids=cache.CAMERAS, covered=np.ones((2, 3), bool), sample=sample,
                               sha256=lambda: hashlib.sha256(w.tobytes()).hexdigest())  # fmt: skip

    return make


class _Op:
    vpn_ids = np.arange(2)

    def __call__(self, act):
        return act.reshape(*act.shape[:-3], -1)[..., :2]


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Two nominal episodes and their ego renders under tmp_path; the cache root, the sampler, the flyvis
    member and the current operator replaced by synthetic stand-ins."""
    calls: list = []
    monkeypatch.setattr(pilot, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(oc, "CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(oc, "lost_sampler", _lost_sampler(calls))
    fe = SimpleNamespace(provenance=lambda: {"member": "x"}, cell_types=("T4a",),
                         run=lambda c: SimpleNamespace(data=np.asarray(c)[:, :, None, :]))  # fmt: skip
    op = _Op()
    monkeypatch.setattr(fv, "FlyvisFrontEnd", SimpleNamespace(load=lambda: fe))
    monkeypatch.setattr(pilot.im, "VpnCurrentOperator", SimpleNamespace(from_map=lambda m, ct: op))
    eps = [_episode(tmp_path / "B" / f"B-e0{i}", i) for i in range(2)]
    ego = [_episode(tmp_path / "E" / f"E-e0{i}-ego-of-B-e0{i}", i) for i in range(2)]
    single = _lost_sampler([])  # the map's own W (input_map.sampler), as the pilot's first front end read it
    m = SimpleNamespace(map_id="map", hashes=lambda: {"h": 1},
                        sampler=lambda lost=None: single(None, (lost,) if lost else ()))  # fmt: skip
    return SimpleNamespace(tmp=tmp_path, eps=eps, ego=ego, m=m, fe=fe, op=op, calls=calls)


# -- the conditions schema -----------------------------------------------------------------------------------


def test_a_camera_id_equals_its_one_item_list():
    a = _cfg({"nominal": None, "T4.1": "C01", "T4.2": ["C01", "C03"]})
    b = _cfg({"nominal": None, "T4.1": ["C01"], "T4.2": ["C03", "C01"]})
    assert a == b and a.config_hash() == b.config_hash()
    assert a.model_dump(mode="json")["conditions"] == {"nominal": None, "T4.1": "C01", "T4.2": ["C01", "C03"]}


def test_the_stored_pilot_configs_keep_their_hashes():
    """The stored configs (nominal and T4.1: C01) validate unchanged: their config hashes are those before the
    conditions schema admitted camera lists."""
    want = {
        "blocks.yaml": "c711709a423558d97e22f3b270ec2a55c03f51f2bebe441fc4070eab178f1ab7",
        "pilot_k5_ego.yaml": "54e56990a37b29c0fac7d9c69250473f26f5d04f019b3f59b37e47927c07239d",
        "pilot_k19_ego.yaml": "4e85967c3c4402ce69d61028425db278f752a9f997e0b63ee24d226c05b56340",
        "sensitivity.yaml": "b8122fa911994d58e8bc38cce9b36dfe3ae2dc831f3422b1658760af10442cef",
    }
    for f, h in want.items():
        cfg = pilot.PilotConfig.from_yaml(T1.parent / f)
        assert cfg.config_hash() == h and cfg.conditions == {"nominal": None, "T4.1": "C01"}, f


@pytest.mark.parametrize(
    "conditions",
    [
        {"T4.S-frames": None},  # column conditions: would cache nominal columns under their names
        {"T4.S-flicker": None},
        {"T4.S-latency": None},  # read-time currents
        {"T4.5": None},  # scans
        {"T4.6": ["C01", "C02", "C03", "C04"]},
        {"T4.7-dim-warm": None},  # a render: goes under shifted
        {"T4.2": "C01"},  # not T4.2's camera set
        {"T4.3": ["C01", "C03", "C03"]},
        {"T4.1": None},
        {"nominal": "C01"},
        {"T4.10": None},
    ],
)
def test_refused_conditions(conditions):
    with pytest.raises(ValueError):
        _cfg({"nominal": None} | conditions)


# -- the front end through conditions.build ------------------------------------------------------------------


def test_a_two_camera_loss_is_cached_without_both_cameras(world, tmp_path, monkeypatch):
    cfg = _cfg({"nominal": None, "T4.2": ["C01", "C03"]}, ego=[], shifted=[])
    rows = pilot.plan(cfg, world.eps[:1], [pilot.streams(world.eps[0])])
    cur, _, _ = pilot.front_end(world.m, rows, GIT, 0, {})
    assert world.calls == [(), ("C01", "C03")] and cur[0].shape == (2, T, 2)
    path = world.tmp / "cache" / "map" / "B-e00" / "T4.2"
    arrays, doc = cache.read(path)
    assert doc["sources"]["lost_camera"] == ["C01", "C03"] and doc["sources"]["condition"] == "T4.2"
    # bit for bit what conditions.build writes (t4_run's path) in another root
    monkeypatch.setattr(oc, "CACHE_ROOT", tmp_path / "cache2")
    other, doc2 = cache.read(oc.build(world.eps[0], world.m, world.fe, world.op, "T4.2", GIT, 0))
    assert doc2["sources"] == doc["sources"] and arrays.keys() == other.keys()
    for k in arrays:
        assert np.array_equal(arrays[k], other[k]), k
    # the lost cameras' frames do not reach the stream; a kept camera's do
    imgs = {k: np.load(world.eps[0] / f"cam_{k}.npz")["images"] for k in cache.CAMERAS}
    swap = {**imgs, "C01": 255 - imgs["C01"], "C03": 255 - imgs["C03"]}
    monkeypatch.setattr(oc, "CACHE_ROOT", tmp_path / "cache3")
    d = _episode(tmp_path / "B2" / "B2-e00", 0, swap)
    lost = cache.read(oc.build(d, world.m, world.fe, world.op, "T4.2", GIT, 0))[0]["columns"]
    nom = cache.read(oc.build(d, world.m, world.fe, world.op, "nominal", GIT, 0))[0]["columns"]
    assert np.array_equal(lost, arrays["columns"])
    assert not np.array_equal(
        nom, cache.read(world.tmp / "cache" / "map" / "B-e00" / "nominal")[0]["columns"]
    )


def test_nominal_and_t41_keep_their_cache_directories(world):
    """Nominal and a one-camera loss land where the pilot's single-camera cache.build put them
    (m.sampler(lost), its root rule), with the same sources: the old call reuses the directory instead of
    refusing it."""
    cfg = _cfg({"nominal": None, "T4.1": "C01"}, ego=["E/E-e00-ego-of-B-e00"], shifted=[])
    zs = [pilot.streams(d) for d in world.eps]
    pilot.front_end(world.m, pilot.plan(cfg, world.eps, zs), GIT, 0, {})
    for d in (world.eps[0], world.ego[0]):
        for c, lost in (("nominal", None), ("T4.1", "C01")):
            path = world.tmp / "cache" / "map" / d.name / c
            root = oc.CACHE_ROOT if d.name.startswith(d.parent.name) else oc.CACHE_ROOT / d.parent.name
            old = cache.build(d, world.m, world.fe, world.op, c, lost, root, GIT)
            assert old == path and cache.read(path)[1]["sources"]["lost_camera"] == lost


# -- one ego stream per condition and block ------------------------------------------------------------------

CONDS = {"nominal": None, "T4.1": "C01", "T4.2": ["C01", "C03"], "T4.3": ["C01", "C03", "C04"]}


def test_ego_keys_per_condition(world):
    cfg = _cfg(CONDS, ego=["E/E-e00-ego-of-B-e00", "E/E-e01-ego-of-B-e01"], shifted=[])
    zs = [pilot.streams(d) for d in world.eps]
    rows = pilot.plan(cfg, world.eps, zs)
    assert rows == pilot.plan(cfg, world.eps, zs)
    for d, e, r in zip(world.eps, world.ego, rows, strict=True):
        assert r == [(c, d, c) for c in CONDS] + [(f"ego/{c}", e, c) for c in CONDS]
    sets = pilot.designs(rows, [T, T], cfg)
    assert {k: v[0] for k, v in sets.items()} == {
        **{c: c for c in CONDS},
        **{f"ego-src/{c}": c for c in CONDS},
        **{f"ego/{c}": f"ego/{c}" for c in CONDS},
    }


def test_a_second_render_of_a_block_is_refused(world):
    _episode(world.tmp / "E" / "E-e00-ego-of-B-e00-again", 0)
    for name in ("L1", "L2"):
        _episode(world.tmp / "L" / f"L-{name}", 0, render="T4.7-dim-warm")
    cfg = _cfg(CONDS, ego=["E/E-e00-ego-of-B-e00", "E/E-e00-ego-of-B-e00-again"], shifted=[])
    zs = [pilot.streams(d) for d in world.eps]
    with pytest.raises(SystemExit, match="already come from E-e00-ego-of-B-e00; one render per block"):
        pilot.plan(cfg, world.eps, zs)
    lit = cfg.model_copy(update={"ego": [], "shifted": ["L/L-L1", "L/L-L2"]})
    with pytest.raises(SystemExit, match=r"\['T4.7-dim-warm'\] of block B-e00 already come from L-L1"):
        pilot.plan(lit, world.eps, zs)


def test_readouts_score_each_conditions_ego_stream():
    """Every block's streams differ; I of ego/<c> is the readout of that condition's ego stream."""
    g = np.random.default_rng(3)
    n_b, keys = 10, [*CONDS, *(f"ego/{c}" for c in CONDS)]
    rows = [[(k, Path(f"e{i}"), k.split("/")[-1]) for k in keys] for i in range(n_b)]
    cfg = SimpleNamespace(conditions=CONDS, label_lag_steps=0, baselines=[])
    feats = [g.standard_normal((len(keys), T, 3)) for _ in range(n_b)]
    ep_by = [g.standard_normal((T, 2)) for _ in range(n_b)]
    cur = [g.standard_normal((len(keys), T, 2)) for _ in range(n_b)]
    by_k = {n_b: pilot.designs(rows, [T] * n_b, cfg)}
    recs = {"connectome": [{"features": f} for f in feats]}
    info, _, _ = pilot.readouts(recs, cur, rows, ep_by, by_k, 3, cfg, {})
    blocks = np.repeat(np.arange(n_b), T)
    for j, k in enumerate(keys):
        x = np.concatenate([f[j] for f in feats])
        assert info["connectome"][k] == nested_cv(x, np.concatenate(ep_by), blocks)["I"], k
    assert info["connectome"]["ego-src/T4.3"] == info["connectome"]["T4.3"]


# -- the T1 K = 5 pilot config -------------------------------------------------------------------------------


def test_t1_k5_config_validates():
    """The committed T1 config validates: with its placeholders filled, or as filled for a run."""
    text = T1.read_text()
    filled = text.replace("<BATCH>", "20990101T000000Z").replace("<EGO>", "20990101T010000Z")
    cfg = pilot.PilotConfig.model_validate(yaml.safe_load(filled))
    assert (len(cfg.episodes), len(cfg.ego), len(cfg.instances)) == (16, 16, 16)
    assert cfg.conditions == CONDS and cfg.shifted == [] and cfg.replay_s is None
    assert (cfg.g_fe_grid, cfg.drive_hz, cfg.s, cfg.step, cfg.seed) == ([0.05], 1.0, 1.0, "deterministic", 0)
    assert cfg.teacher_seeds == [0, 1] and cfg.instances[0].endswith("identity/abdbef8fd7035e0b")
    rungs = [Path(p).parent.name for p in cfg.instances[1:]]
    assert rungs == ["N5"] * 5 + ["N1"] * 5 + ["N3c"] * 5
    for i, (e, g) in enumerate(zip(cfg.episodes, cfg.ego, strict=True)):
        assert g.endswith(f"-e{i:02d}-ego-of-{Path(e).name}")
    assert "<" not in yaml.safe_dump(cfg.model_dump(mode="json"))
