from __future__ import annotations

import hashlib
import json

import pydantic
import pytest

from flybrain.config import RunConfig, canonical_json


def test_canonical_json_sorts_keys_and_strips_whitespace():
    assert canonical_json({"b": 1, "a": [1, 2]}) == '{"a":[1,2],"b":1}'


def test_canonical_json_refuses_nan():
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})


def test_config_hash_is_sha256_of_canonical_json(run_config):
    expected = hashlib.sha256(
        json.dumps(run_config.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert run_config.config_hash() == expected
    assert len(expected) == 64


def test_config_hash_independent_of_field_order(run_config):
    reordered = RunConfig.model_validate(dict(reversed(list(run_config.model_dump().items()))))
    assert reordered.config_hash() == run_config.config_hash()


def test_config_hash_changes_with_any_field(run_config):
    base = run_config.config_hash()
    for change in ({"seed": 8}, {"dt": 1.0}, {"engine": "brian2_reference"}, {"run_id": "x"}):
        assert run_config.model_copy(update=change).config_hash() != base


def test_config_hash_known_value():
    cfg = RunConfig(run_id="r", paper="A", experiment="E1", seed=0, engine="torch_csr", dt=1.0)
    text = '{"dt":1.0,"engine":"torch_csr","experiment":"E1","paper":"A","run_id":"r","seed":0}'
    assert cfg.canonical_json() == text
    assert cfg.config_hash() == hashlib.sha256(text.encode()).hexdigest()


def test_from_yaml_roundtrip(tmp_path, run_config):
    p = tmp_path / "run.yaml"
    p.write_text(
        "run_id: test-0001\npaper: A\nexperiment: E1\nseed: 7\nengine: torch_csr\ndt: 0.1\n", encoding="utf-8"
    )
    assert RunConfig.from_yaml(p).config_hash() == run_config.config_hash()


@pytest.mark.parametrize(
    "bad",
    [{"dt": 0}, {"seed": -1}, {"engine": "nest"}, {"paper": "E"}, {"run_id": "a b"}, {"extra": 1}],
)
def test_invalid_configs_rejected(run_config, bad):
    with pytest.raises(pydantic.ValidationError):
        RunConfig.model_validate({**run_config.model_dump(), **bad})
