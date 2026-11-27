"""scripts/teacher_quality_bar.py on a synthetic batch: success, collisions and people clearance, clean and
DART-noised episodes apart (docs/04 1.5; reported, not enforced). Smoke settings."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

from flybrain.connectome.sources import sha256_file
from flybrain.metrics.navigation import ARRIVAL

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "teacher_quality_bar.py"
spec = importlib.util.spec_from_file_location("teacher_quality_bar", SCRIPT)
qb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qb)


def batch(tmp_path: Path, rows) -> Path:
    """A batch directory: per row (noise, ended_by, people clearance per step)."""
    names = []
    for i, (noise, why, clear) in enumerate(rows):
        d = tmp_path / f"b-e{i:02d}"
        d.mkdir()
        n = len(clear)
        contact = np.zeros(n, bool)
        contact[-1] = why == "contact"
        np.savez(d / "streams.npz", contact=contact, clearance_people=np.array(clear, float),
                 l0_protective=np.arange(n) % 4 == 1)  # fmt: skip
        m = {"teacher": {"seed": i, "noise": noise, "ended_by": why, "end_t": 0.02 * (n - 1)},
             "files": {"streams.npz": sha256_file(d / "streams.npz")}}  # fmt: skip
        (d / "manifest.yaml").write_text(yaml.safe_dump(m))
        names.append(d.name)
    (tmp_path / "batch.yaml").write_text(yaml.safe_dump({"episodes": names}))
    return tmp_path


def test_bar_on_clean_episodes_noised_apart(tmp_path):
    far = [1e3] * 8  # nobody within 5 m: not in the clearance steps
    rows = [(False, ARRIVAL, far), (False, ARRIVAL, [2.0, 1.0, 0.6, 0.8]), (False, "contact", [0.4, 0.0])]
    eps = qb.episodes(batch(tmp_path, [*rows, (True, "time", [0.1, 0.2])]))
    clean = qb.summary([e for e in eps if not e[0]["teacher"]["noise"]])
    assert clean["episodes"] == 3 and clean["success"] == pytest.approx(2 / 3)
    assert clean["collisions"] == 1 and clean["steps_with_a_person_within_5m"] == 6
    assert clean["people_clearance_min_m"] == 0.0
    np.testing.assert_allclose(
        clean["people_clearance_p5_m"], np.percentile([2.0, 1.0, 0.6, 0.8, 0.4, 0.0], 5)
    )
    assert clean["protective_events"] == 2 + 1 + 1
    assert qb.verdict(clean) == {
        "success_min": False,
        "collisions_max": False,
        "people_clearance_p5_min_m": False,
    }
    noised = qb.summary([e for e in eps if e[0]["teacher"]["noise"]])
    assert noised["episodes"] == 1 and noised["timeouts"] == 1 and noised["success"] == 0.0


def test_a_changed_stream_is_refused(tmp_path):
    b = batch(tmp_path, [(False, ARRIVAL, [1.0, 1.0])])
    np.savez(b / "b-e00" / "streams.npz", contact=np.zeros(2, bool), clearance_people=np.zeros(2),
             l0_protective=np.zeros(2, bool))  # fmt: skip
    with pytest.raises(SystemExit):
        qb.episodes(b)
