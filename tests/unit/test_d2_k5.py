"""The sprint 11 D2 machinery on a two-condition pilot (no ego streams, no N5) and under a role swap."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = sys.modules.setdefault(spec.name, importlib.util.module_from_spec(spec))
    spec.loader.exec_module(mod)
    return mod


stats = _load("run_d2_pilot_stats")
leak = _load("run_leak_checks")


def _sums(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return stats.block_sums(y, pred, np.repeat(np.arange(4), len(y) // 4))


def test_stat_is_uncorrected_without_ego_streams():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(40, 2))
    s = {"T4.1": _sums(y, 0.5 * y), "nominal": _sums(y, 0.2 * y)}
    every = np.arange(4)
    assert stats.stat(s, every, "deg") == pytest.approx(stats.r2_of(s["T4.1"], every))
    s["ego/T4.1"] = _sums(y, 0.1 * y)
    assert stats.stat(s, every, "deg") == pytest.approx(
        stats.r2_of(s["T4.1"], every) - stats.r2_of(s["ego/T4.1"], every)
    )


def _pilot(tmp_path: Path) -> Path:
    paths = []
    for rung, id_ in (("identity", "abdbef00"), ("N1", "c1147100"), ("N1", "8b236d00"), ("N3c", "8a1dad00")):
        d = tmp_path / id_
        d.mkdir()
        (d / "manifest.yaml").write_text(yaml.safe_dump({"rung": rung, "id": id_}))
        paths.append(str(d))
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    (pilot / "run_card.yaml").write_text(yaml.safe_dump({"config": {"instances": paths}}))
    return pilot


def test_roles_swap_subject_and_identity(tmp_path):
    pilot, names = _pilot(tmp_path), ["connectome", "N1-c11471", "N1-8b236d", "N3c-8a1dad"]
    assert stats.roles(pilot, names, None) == {n: n for n in names}
    swapped = {"N1-abdbef": "connectome", "connectome": "N1-c11471"}
    assert stats.roles(pilot, names, "N1-c11471") == swapped | {n: n for n in ("N1-8b236d", "N3c-8a1dad")}
    with pytest.raises(SystemExit):
        stats.roles(pilot, names, "N5-000000")


def test_goal_verdicts_follow_the_swap():
    per = {"connectome": 0.3, "N1-c11471": -0.1, "N1-8b236d": -0.1, "N3c-8a1dad": -0.1, "N3c-6b2b2c": -0.1}
    leak_res = {
        "checks": {"b_goal_leak": {"delta": 0.01, "verdicts": {"N1": "stored", "N3c": "stored"}}},
        "per_instance": {n: {"b_goal_r2": v, "b_goal_r2_extended": v} for n, v in per.items()},
    }
    same = {n: n for n in per}
    assert stats.goal_verdicts(leak_res, same) == {"N1": "stored", "N3c": "stored"}
    swap = {"connectome": "N1-c11471", "N1-abdbef": "connectome"} | {
        n: n for n in ("N1-8b236d", "N3c-8a1dad", "N3c-6b2b2c")
    }
    v = stats.goal_verdicts(leak_res, swap)
    assert v["N3c"] == "passes"  # the subject sits at the N3c median
    assert v["N1"] == "passes"  # the identity joins N1 and lifts its median above the subject
    assert stats.goal_verdicts(leak_res | {"checks": {"b_goal_leak": {"delta": 0.5}}}, swap)["N1"] == "passes"


def test_n5_median_from_another_pilot(tmp_path, monkeypatch):
    src = tmp_path / "openloop_pilot" / "abc"
    src.mkdir(parents=True)
    table = {"N5-a": {"T4.1": -0.06}, "N5-b": {"T4.1": -0.08}, "N1-c": {"T4.1": 0.5}}
    (src / "results.yaml").write_text(yaml.safe_dump({"information_retained": table, "I_minus_I_ego": {
        n: {"T4.1": v["T4.1"] + 1.0} for n, v in table.items()}}))  # fmt: skip
    monkeypatch.setattr(stats, "DERIVED", tmp_path)
    assert stats.n5_median("abc", ego=False)[0] == pytest.approx(-0.07)
    assert stats.n5_median("abc", ego=True)[0] == pytest.approx(0.93)
    with pytest.raises(SystemExit):
        stats.n5_median(None, ego=False)


def test_leak_decide_without_grey_or_ego():
    per = {
        n: {"b_goal_r2": v, "b_goal_r2_extended": v - 0.01, "I": {"nominal": -0.06, "T4.1": -0.05}}
        for n, v in {"connectome": 0.02, "N1-a": -0.07, "N1-b": -0.06, "N3c-a": -0.01, "N3c-b": 0.0}.items()
    }
    out = leak.decide(per, 0.01)
    assert not out["a_pipeline"]["run"] and not out["c_ego"]["run"]
    assert out["b_goal_leak"]["first_round_fails"] == {"N1": True, "N3c": True}
    assert out["b_goal_leak"]["second_round_fails"] == {"N1": True, "N3c": True}
    for n in per:
        per[n]["a_r2_grey"] = -0.1
    a = leak.decide(per, 0.01)["a_pipeline"]
    assert a["passed"] and list(a["rung_medians"]) == ["N1", "N3c"]  # no N5 in this pilot


def test_k2_leak_config_hashes_as_before():
    """The K = 2 config dumps the nine original fields and its canonical JSON keeps the sha256 it had at
    HEAD 6bf15eb, so a new field default cannot move the K = 2 output hash (d6c34e5e924d6a4e)."""
    cfg = leak.LeakConfig.from_yaml(ROOT / "experiments" / "E3_openloop" / "leak_checks.yaml")
    dump = cfg.model_dump(mode="json", exclude_none=True)
    assert set(dump) == {
        "run_id", "paper", "experiment", "seed", "engine", "dt", "pilot", "grey_condition", "delta"
    }  # fmt: skip
    digest = hashlib.sha256(leak.canonical_json(dump).encode()).hexdigest()
    assert digest == "cddea2b0df84d5d19375c498b0a4bcc7246e090e54f621b739eaac42793aa27f"


def test_save_manifest_status_follows_results(tmp_path, monkeypatch):
    derived = tmp_path / "data" / "derived"
    pilot, leak_dir, closed = derived / "pilot", derived / "leak", derived / "closed"
    for d, names in (
        (pilot, ("results.yaml", "manifest.yaml")),
        (leak_dir, ("results.yaml",)),
        (closed, ("results.yaml",)),
    ):
        d.mkdir(parents=True)
        for n in names:
            (d / n).write_text("x: 1\n")
    monkeypatch.setattr(stats, "DERIVED", derived)
    monkeypatch.setattr(stats, "CLOSED", closed)
    monkeypatch.setattr(stats, "git_state", lambda: ("0" * 40, False))
    status = stats.SMOKE.replace("K = 2", "K = 5")
    out = stats.save({"status": status}, pilot, leak_dir, tmp_path / "data", {})
    assert yaml.safe_load((out / "manifest.yaml").read_text())["status"] == status
