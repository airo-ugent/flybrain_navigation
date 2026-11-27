"""The ladder pilot's rung and seed subsets and the floor-table merge (flybrain/ladder/run.py)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from flybrain.ladder import run


def floor_rows(rung: str, seeds, share: float = 1.0) -> list[dict]:
    return [
        {
            "tie_rule": "ties_fixed",
            "rung": rung,
            "seed": s,
            "instance": f"{rung}-{s}",
            "edges_changed": 0.5,
            "synapses_changed": 0.5,
            "vpn_output_edges_changed": 0.5,
            "changed_share": share,
            "generate_s": 1.0,
        }
        for s in seeds
    ]


def written(tmp_path, monkeypatch, rows: list[dict], sources: dict | None = None):
    monkeypatch.setattr(run, "FLOOR_ROOT", tmp_path)
    floor = pd.DataFrame(rows)
    return run.write_floor(floor, sources or {"ties_fixed": {"source_sha256": "s"}}, [], {})


def test_e2_99_is_the_registered_count_on_the_e1_rungs():
    ties, rungs, seeds, regen = run.PILOTS["e2-99"]
    assert ties == ("ties_fixed",) and rungs == ("identity", "N5", "N1", "N3c")
    assert seeds == list(range(99)) and regen == ("N5",)


def test_no_subset_keeps_every_pilot_as_registered():
    for name, (_, rungs, seeds, _) in run.PILOTS.items():
        assert run.subset(name, None, None) == (rungs, seeds)


def test_subset_keeps_the_identity_and_the_pilot_order():
    assert run.subset("e2-99", "N3c", None)[0] == ("identity", "N3c")
    assert run.subset("e2-99", "N1,N5", "19-98") == (("identity", "N5", "N1"), list(range(19, 99)))
    with pytest.raises(ValueError, match="not in the pilot"):
        run.subset("e2-99", "N9", None)
    with pytest.raises(ValueError, match="not all in the pilot"):
        run.subset("e2-99", None, "90-120")


def test_merge_joins_dedupes_the_identity_and_orders_by_rung(tmp_path, monkeypatch):
    a = written(tmp_path, monkeypatch, floor_rows("identity", [0]) + floor_rows("N3c", [1, 0]))
    b = written(tmp_path, monkeypatch, floor_rows("identity", [0]) + floor_rows("N5", [0, 1]))
    floor, sources = run.merge([a, b], run.PILOTS["e2-99"][1])
    assert list(zip(floor["rung"], floor["seed"], strict=True)) == [
        ("identity", 0),
        ("N5", 0),
        ("N5", 1),
        ("N3c", 0),
        ("N3c", 1),
    ]
    assert "generate_s" not in floor and sources == {"ties_fixed": {"source_sha256": "s"}}
    out = run.write_floor(floor, sources, run.summary(floor), {})
    assert out.parent == tmp_path and len(pd.read_parquet(out / "floor.parquet")) == 5


def test_merge_refuses_disagreeing_rows_and_other_sources(tmp_path, monkeypatch):
    a = written(tmp_path, monkeypatch, floor_rows("identity", [0]) + floor_rows("N5", [0]))
    b = written(tmp_path, monkeypatch, floor_rows("identity", [0]) + floor_rows("N5", [0, 1], share=2.0))
    with pytest.raises(ValueError, match="differing rows"):
        run.merge([a, b], run.PILOTS["e2-99"][1])
    c = written(tmp_path, monkeypatch, floor_rows("N1", [0]), {"ties_fixed": {"source_sha256": "t"}})
    with pytest.raises(ValueError, match="another source"):
        run.merge([a, c], run.PILOTS["e2-99"][1])


def test_check_arrays_keep_the_seedless_identity_in_a_seed_range(monkeypatch):
    """A ``--seeds 19-98`` session keeps the identity (run at seed 0) and each rung's first seed."""

    src = SimpleNamespace(hashes={}, rewirable=np.array([True, False]), pre=[0, 1], sha256=lambda: "s" * 64)
    monkeypatch.setattr(
        run, "generate", lambda src, rung, seed: SimpleNamespace(groups=None, info={}, rung=rung, seed=seed)
    )
    monkeypatch.setattr(run, "validate", lambda src, inst: {})
    monkeypatch.setattr(run.instance, "write", lambda src, inst, rep: SimpleNamespace(name="inst"))
    monkeypatch.setattr(run, "effective_weight", lambda src, inst: np.ones(1))
    monkeypatch.setattr(run, "changed_share", lambda ref, eff: 0.0)
    monkeypatch.setattr(run, "log", lambda msg: None)
    monkeypatch.setattr(run, "degree_and_weight_arrays", lambda src, inst: (inst.rung, inst.seed))
    _, _, checks, _ = run.pilot(["ties_fixed"], ["identity", "N5"], [19, 20], [], lambda tie: src)
    assert checks == {"identity": ("identity", 0), "N5": ("N5", 19)}
