"""The dinov2 entry of scripts/fetch_data.py, offline (network calls are patched)."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "fetch_data.py"
spec = importlib.util.spec_from_file_location("fetch_data", SCRIPT)
fd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fd)


def test_dinov2_resolver_pins_official_url_and_licence(monkeypatch):
    monkeypatch.setattr(fd, "head_size", lambda url: 88283115)
    monkeypatch.setattr(fd, "get_json", lambda url: {"size": 11359})
    meta, plan = fd.resolve_dinov2()
    assert "dinov2" in fd.DATASETS and fd.RESOLVERS["dinov2"] is fd.resolve_dinov2
    assert meta["licence"] == "Apache-2.0" and meta["commit"] == fd.DINOV2_COMMIT
    weights, lic = plan
    assert weights["url"] == "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
    assert weights["path"] == "raw/dinov2/vits14/dinov2_vits14_pretrain.pth" and weights["bytes"] == 88283115
    assert fd.DINOV2_COMMIT in lic["url"] and lic["bytes"] == 11359
