"""The flywire_annotations entry of scripts/fetch_data.py, offline (network calls are patched)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "fetch_data.py"
spec = importlib.util.spec_from_file_location("fetch_data", SCRIPT)
fd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fd)

SHA = "a" * 40


def test_annotations_resolver_pins_commit_and_loader_filename(monkeypatch):
    monkeypatch.setattr(fd, "_git_ref_commit", lambda repo, ref: SHA)
    monkeypatch.setattr(fd, "get_json", lambda url: {"size": 123})
    meta, plan = fd.resolve_flywire_annotations()
    assert "flywire_annotations" in fd.DATASETS and fd.RESOLVERS["flywire_annotations"]
    assert meta["commit"] == SHA and meta["licence"]
    (item,) = plan
    assert item["bytes"] == 123
    assert f"/{SHA}/supplemental_files/Supplemental_file1_neuron_annotations.tsv" in item["url"]
    assert item["path"] == f"raw/flywire_annotations/{SHA}/Supplemental_file1_neuron_annotations.tsv"


def test_annotations_resolver_uses_given_commit_without_resolving_main(monkeypatch):
    def boom(repo, ref):
        raise AssertionError("must not resolve main when a pin is given")

    monkeypatch.setattr(fd, "_git_ref_commit", boom)
    seen = []
    monkeypatch.setattr(fd, "get_json", lambda url: seen.append(url) or {"size": 7})
    meta, plan = fd.resolve_flywire_annotations(commit="b" * 40)
    assert meta["commit"] == "b" * 40 and "ref=" + "b" * 40 in seen[0]
    assert "b" * 40 in plan[0]["path"]
