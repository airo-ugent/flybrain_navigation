from __future__ import annotations

import subprocess

import yaml

from flybrain.config import canonical_json, sha256_hex
from flybrain.provenance.run_card import RunCard, build_run_card, git_state, log_run_card, plain_run_card


def _init_repo(path):
    def git(*a):
        subprocess.run(["git", *a], cwd=path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.org")
    git("config", "user.name", "t")
    (path / "f.txt").write_text("a\n")
    git("add", "f.txt")
    git("commit", "-q", "-m", "init")


def test_git_state_clean_then_dirty(tmp_path):
    _init_repo(tmp_path)
    sha, dirty = git_state(tmp_path)
    assert len(sha) == 40 and not dirty
    (tmp_path / "f.txt").write_text("b\n")
    assert git_state(tmp_path) == (sha, True)


def test_git_state_outside_repo(tmp_path):
    assert git_state(tmp_path) == ("unknown", True)


def test_run_card_complete(tmp_path, run_config):
    _init_repo(tmp_path)
    (tmp_path / "untracked.txt").write_text("x\n")
    card = build_run_card(run_config, repo=tmp_path)
    p = card.write(tmp_path / "out" / "run_card.yaml")
    data = yaml.safe_load(p.read_text())
    assert data["schema_version"] == "run-card/0.1"
    assert data["identity"]["run_id"] == "test-0001"
    assert data["identity"]["paper"] == "A" and data["identity"]["experiment"] == "E1"
    prov = data["provenance"]
    assert prov["config_hash"] == run_config.config_hash()
    assert len(prov["git_sha"]) == 40
    assert prov["git_dirty"] is True  # untracked files count as dirty
    assert prov["hostname"] and prov["python"] and prov["platform"]
    assert data["config"] == run_config.model_dump(mode="json")
    assert (data["seed"], data["engine"], data["dt"]) == (7, "torch_csr", 0.1)
    assert RunCard.model_validate(data) == card


def test_tags_flat_and_strings(run_config, tmp_path):
    card = build_run_card(run_config, repo=tmp_path)
    tags = card.tags()
    assert tags["provenance.config_hash"] == run_config.config_hash()
    assert tags["identity.run_id"] == "test-0001"
    assert all(isinstance(v, str) for v in tags.values())
    assert "identity.hypothesis" not in tags  # unset fields are not logged


def test_log_run_card_to_mlflow(tmp_path, run_config):
    import mlflow

    card = build_run_card(run_config, repo=tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    run_id = log_run_card(card, tracking_uri=uri, experiment_name="unit-test")
    client = mlflow.MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.tags["provenance.config_hash"] == run_config.config_hash()
    assert run.data.params["config_hash"] == run_config.config_hash()
    assert [a.path for a in client.list_artifacts(run_id)] == ["run_card.yaml"]
    assert (tmp_path / "artifacts").is_dir()


def test_plain_run_card_carries_its_config_and_hash():
    cfg = {"run_id": "g-1", "paper": "A", "experiment": "E2", "step": "graph only"}
    card = plain_run_card(cfg, engine="none (graph only)", task="t", seed=3)
    assert card.config == cfg and card.engine == "none (graph only)" and card.dt == 0.0 and card.seed == 3
    assert card.provenance.config_hash == sha256_hex(canonical_json(cfg))
    assert card.identity.run_id == "g-1" and card.identity.task == "t"
