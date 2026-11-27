"""The labeller's process pool (flybrain/teacher/run_labels.stored_all): bit-identical to the serial path."""

from __future__ import annotations

import numpy as np
import yaml

from flybrain.connectome.sources import sha256_file
from flybrain.teacher import run_labels
from tests.unit.test_teacher import _episode

BOXES = [(), ((-1.0, -0.5, 0.4, 0.4),), ((-1.2, 0.2, 0.6, 0.3), (0.5, -1.0, 0.3, 0.3))]


def _episodes(root):
    """Three synthetic episodes (streams.npz and a manifest pinning it), short."""
    out = []
    for i, boxes in enumerate(BOXES):
        d = root / f"ep{i}"
        d.mkdir(parents=True)
        np.savez(d / "streams.npz", **_episode(boxes, n=6))
        (d / "manifest.yaml").write_text(
            yaml.safe_dump({"files": {"streams.npz": sha256_file(d / "streams.npz")}})
        )
        out.append(d)
    return out


def test_parallel_labels_equal_the_serial_ones(tmp_path, monkeypatch):
    eps = _episodes(tmp_path / "eps")
    again = eps[1] / ".." / eps[0].name  # one pair twice, spelled two ways: labelled once
    jobs = [(eps[0], 0), (eps[1], 0), (eps[2], 1), (again, 0)]

    def run(name, workers):
        monkeypatch.setattr(run_labels, "OUT", tmp_path / name)
        return run_labels.stored_all(jobs, workers)

    serial, parallel = run("serial", 1), run("parallel", 3)
    assert [d.name for d in serial] == [d.name for d in parallel] and serial[0] == serial[3]
    assert sorted(p.name for p in (tmp_path / "parallel").iterdir()) == sorted({d.name for d in serial})
    for a, b in zip(serial, parallel, strict=True):
        la, lb = run_labels.read(a), run_labels.read(b)
        assert la.keys() == lb.keys() and all(np.array_equal(la[k], lb[k]) for k in la)
        ma, mb = (yaml.safe_load((d / "manifest.yaml").read_text()) for d in (a, b))
        ma.pop("built_utc"), mb.pop("built_utc")
        assert ma == mb  # labels.npz's SHA-256 included
    assert run_labels.stored_all(jobs, 3) == parallel  # stored: found, nothing labelled again
    calls, write = [], run_labels.write
    monkeypatch.setattr(run_labels, "write", lambda d, out, s: calls.append(d) or write(d, out, s))
    run("serial-count", 1)
    assert calls == [e.resolve() for e in eps]  # each episode labelled once, the two spellings as one
