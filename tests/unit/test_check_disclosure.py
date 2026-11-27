from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_disclosure.py"
spec = importlib.util.spec_from_file_location("check_disclosure", SCRIPT)
cd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cd)


def _git(repo, *a):
    subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "README.md").write_text("hello\n")
    (tmp_path / "data" / "manifests").mkdir(parents=True)
    (tmp_path / "data" / "manifests" / "m.yaml").write_text("sha256: x\n")
    _git(tmp_path, "add", ".")
    return tmp_path


def test_clean_repo_passes(repo):
    assert cd.check(repo, ["secretword"]) == []


def test_denylisted_term_found_case_insensitive(repo):
    (repo / "notes.md").write_text("a\nThe SecretWord here\n")
    _git(repo, "add", "notes.md")
    problems = cd.check(repo, ["secretword"])
    assert problems == ["notes.md:2: 1 denylisted term(s)"]
    assert "secretword" not in problems[0].casefold()


def test_private_and_bib_exempt(repo):
    (repo / "private").mkdir()
    (repo / "private" / "x.md").write_text("secretword\n")
    (repo / "references.bib").write_text("secretword\n")
    _git(repo, "add", ".")
    assert cd.check(repo, ["secretword"]) == []


def test_large_file_fails(repo):
    (repo / "big.bin").write_bytes(b"0" * 1_000_001)
    _git(repo, "add", "big.bin")
    assert any("1 MB" in p for p in cd.check(repo, None))


def test_tracked_data_outside_manifests_fails(repo):
    (repo / "data" / "raw").mkdir()
    (repo / "data" / "raw" / "x.feather").write_text("x")
    _git(repo, "add", "-f", "data/raw/x.feather")
    assert cd.check(repo, None) == ["data/raw/x.feather: tracked under data/ outside data/manifests/"]


def test_eye_map_table_outside_data_fails(repo):
    (repo / "goldens").mkdir()
    (repo / "goldens" / "w.npz").write_bytes(b"PK\x03\x04 eyemap_T4_directions.npy")
    (repo / "goldens" / "eye_map_note.md").write_text("an eye_map note is not a table\n")
    _git(repo, "add", ".")
    assert cd.check(repo, None) == [
        "goldens/w.npz: a tracked table that refers to the eye map (GPL-derived, keep untracked)"
    ]


def test_main_skips_without_env(repo, monkeypatch, capsys):
    monkeypatch.delenv("DISCLOSURE_DENYLIST", raising=False)
    assert cd.main(["--repo", str(repo)]) == 0
    assert "skipped" in capsys.readouterr().out


def test_main_fails_with_env(repo, monkeypatch, tmp_path_factory):
    dl = tmp_path_factory.mktemp("dl") / "deny.txt"
    dl.write_text("# comment\nhello\n")
    monkeypatch.setenv("DISCLOSURE_DENYLIST", str(dl))
    assert cd.main(["--repo", str(repo)]) == 1
