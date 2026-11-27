"""Benchmark tier: the scorer on a synthetic split with known answers, schema validation, disjoint splits."""

from __future__ import annotations

import re

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from benchmark import loaders, scorer
from benchmark.schema import CONDITION, Split, Stream, array_shapes, check_arrays
from benchmark.splits import check, make_split

N_BLOCKS, N_T = 24, 200
SIGMA = {"nominal": 0.5, "T4.1": 1.0}  # planted I = 1 / (1 + sigma²): 0.8 and 0.5


def arrays(n: int, rng) -> dict[str, np.ndarray]:
    a = {k: rng.standard_normal(s) for k, s in array_shapes(n).items()}
    return a | {"t": np.arange(n) * 0.02, "frame_idx": np.arange(n)}


def fields(block: str, cond: str, free: bool = False, zone: str = "A") -> dict:
    rec = f"{block}-free" if free else block
    lost = ["C01"] if cond == "T4.1" else []
    return {"id": f"{rec}.{cond}", "recording": rec, "block": block, "zone": zone, "condition": cond,
            "lost_cameras": lost, "clutter_free": free, "step_s": 0.02}  # fmt: skip


@pytest.fixture
def bench(tmp_path):
    """A benchmark directory (nominal, T4.1, clutter-free nominal per block) and planted features: the
    target plus noise of SD sigma per condition, pure noise on the clutter-free streams."""
    rng = np.random.default_rng(0)
    blocks = [f"b{i:02d}" for i in range(N_BLOCKS)]
    index, feats = [], {}
    for b in blocks:
        a = arrays(N_T, rng)
        for cond, free in (("nominal", False), ("T4.1", False), ("nominal", True)):
            s = loaders.write_stream(tmp_path, a, **fields(b, cond, free))
            index.append(s)
            noise = rng.standard_normal((N_T, 2))
            feats[s.id] = noise if free else a["e_perp"] + SIGMA[cond] * noise
    loaders.write_yaml(tmp_path / "index.yaml", {"streams": [s.model_dump(mode="json") for s in index]})
    split = make_split("main", dict.fromkeys(blocks, "A"), 0, 4, None, ["T4.S"], ["T4.1", "T4.7"])
    loaders.write_yaml(tmp_path / "splits" / "main.yaml", split.model_dump(mode="json"))
    nulls = {
        f"N1-{i}": {"rung": "N1", "scores": {"I_nom": v, "I_deg": v / 2}}
        for i, v in enumerate((0.1, 0.2, 0.3))
    }
    loaders.write_yaml(tmp_path / "nulls.yaml", {"instances": nulls})
    feats = {k: v for k, v in feats.items() if k.split(".")[0].split("-")[0] in split.main}  # main part only
    return tmp_path, split, feats


def test_planted_substrate_recovers_its_score(bench):
    root, _, feats = bench
    res = scorer.score(root, "main", feats)
    st = res["statistics"]
    assert st["I/nominal"] == pytest.approx(0.8, abs=0.03)
    assert st["I/T4.1"] == pytest.approx(0.5, abs=0.04)
    assert st["I_deg"] == st["I/T4.1"]  # the only held-out condition present
    assert st["I/ego/nominal"] < 0.01
    assert st["I-I_ego_nom"] == pytest.approx(st["I/nominal"] - st["I/ego/nominal"])
    r = res["rank"]["N1/I_nom"]
    assert (r["K"], r["p"], r["percentile"]) == (3, 0.25, 1.0)  # above every instance: p = 1 / (K + 1)
    assert "N1/I/ego/nominal" not in res["rank"]


def test_scorer_needs_every_scored_block(bench):
    root, split, feats = bench
    streams = loaders.load_index(root)
    targets = {s.id: loaders.arrays(root, s)["e_perp"] for s in streams if s.block in split.main}
    drop = next(s for s in streams if s.block == split.main[0] and s.condition == "T4.1")
    with pytest.raises(ValueError, match="no stream for scored blocks"):
        scorer.information([s for s in streams if s is not drop], split, feats, targets)


def test_splits_are_disjoint_and_follow_the_zone_rule():
    zones = {f"b{i:02d}": ("B" if i % 5 == 0 else "A") for i in range(40)}
    s = make_split("main", zones, 7, 6, "B", ["T4.S"], ["T4.1", "T4.8"])
    parts = [set(s.pilot), set(s.main), set(s.zone)]
    assert set().union(*parts) == set(zones) and sum(map(len, parts)) == len(zones)
    assert set(s.zone) == {b for b, z in zones.items() if z == "B"} and len(s.pilot) == 6
    assert s == make_split("main", zones, 7, 6, "B", ["T4.S"], ["T4.1", "T4.8"])
    assert s.pilot != make_split("main", zones, 8, 6, "B", ["T4.S"], ["T4.1", "T4.8"]).pilot
    with pytest.raises(ValidationError, match="more than one part"):
        Split(**{**s.model_dump(), "main": (*s.main, s.pilot[0])})
    with pytest.raises(ValidationError, match="seen and held out"):
        Split(**{**s.model_dump(), "seen": ("T4.S", "T4.1")})


def test_split_check_against_the_streams():
    def st(block, cond, zone):
        return Stream(**fields(block, cond, zone=zone), n_steps=1, sha256="0" * 64)

    zones = {"a": "A", "b": "A", "c": "B"}
    s = make_split("main", zones, 0, 0, "B", [], ["T4.8"])
    check(s, [st("a", "nominal", "A"), st("b", "nominal", "A"), st("c", "T4.8", "B")])
    with pytest.raises(ValueError, match="outside the held-out zone"):
        check(s, [st("a", "T4.8", "A"), st("b", "nominal", "A"), st("c", "T4.8", "B")])
    with pytest.raises(ValueError, match="without a part"):
        check(
            s,
            [st("a", "nominal", "A"), st("b", "nominal", "A"), st("c", "T4.8", "B"), st("d", "nominal", "A")],
        )


@pytest.mark.parametrize(
    "bad",
    [{"condition": "T5.1"}, {"condition": "nominal "}, {"lost_cameras": ["C09"]},
     {"lost_cameras": ["C01", "C01"]}, {"n_steps": 0}, {"id": "a/b"}, {"sha256": "abc"}, {"extra": 1}],
)  # fmt: skip
def test_schema_rejects_a_malformed_record(bad):
    good = fields("b00", "T4.1") | {"n_steps": 3, "sha256": "0" * 64}
    Stream(**good)
    with pytest.raises(ValidationError):
        Stream(**(good | bad))


def test_schema_accepts_every_registered_condition_id():
    from flybrain.interfaces.degradations import REGISTRY

    assert all(re.match(CONDITION, c) for c in REGISTRY)  # e.g. T4.S-lost-C02


def test_arrays_are_checked(tmp_path):
    rng = np.random.default_rng(1)
    s = Stream(**fields("b00", "nominal"), n_steps=5, sha256="0" * 64)
    a = arrays(5, rng)
    check_arrays(s, a)
    with pytest.raises(ValueError, match="shape"):
        check_arrays(s, a | {"columns": np.zeros((5, 1442))})
    with pytest.raises(ValueError, match="arrays"):
        check_arrays(s, {k: v for k, v in a.items() if k != "e_perp"})
    with pytest.raises(ValueError, match="not finite"):
        check_arrays(s, a | {"e_perp": np.full((5, 2), np.nan)})
    w = loaders.write_stream(tmp_path, a, **fields("b00", "nominal"))
    (tmp_path / "streams" / f"{w.id}.npz").write_bytes(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        loaders.arrays(tmp_path, w)


def test_index_rejects_duplicate_ids(tmp_path):
    s = fields("b00", "nominal") | {"n_steps": 1, "sha256": "0" * 64}
    (tmp_path / "index.yaml").write_text(yaml.safe_dump({"streams": [s, s]}))
    with pytest.raises(ValueError, match="duplicate"):
        loaders.load_index(tmp_path)
