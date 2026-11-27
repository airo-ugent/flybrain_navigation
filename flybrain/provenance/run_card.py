"""Run card: the identity and provenance subsets of docs/06 section 6.

A run card is YAML, logged to MLflow as run tags and as an artifact.
"""

from __future__ import annotations

import datetime as _dt
import math
import os
import platform
import socket
import subprocess
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from flybrain.config import RunConfig, canonical_json, sha256_hex

REPO_ROOT = Path(__file__).resolve().parents[2]
CARD_SCHEMA = "run-card/0.1"


def log(msg: str) -> None:
    """Timestamped progress line on stdout, flushed (long runs under polite_run)."""
    print(f"[{_dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def hardware(note: str) -> str:
    """Run-card hardware field: the CPU model from /proc/cpuinfo, then ``note`` (threads, GPU)."""
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    cpu = next((ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("model name")), "cpu")
    return f"{cpu}; {note}"


class Identity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    paper: str
    experiment: str
    hypothesis: str | None = None
    task: str | None = None
    degradation: str | None = None
    degradation_seen_in_training: bool | None = None


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config_hash: str
    git_sha: str
    git_dirty: bool
    hostname: str
    platform: str
    python: str
    robot_model: str | None = None
    robot_model_sha256: str | None = None
    container_digest: str | None = None
    versions_md_hash: str | None = None
    hardware: str | None = None


class RunCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = CARD_SCHEMA
    created_utc: str
    identity: Identity
    provenance: Provenance
    config: dict[str, Any]
    seed: int
    engine: str
    dt: float

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
        return path

    def tags(self) -> dict[str, str]:
        """Flat MLflow tags for the identity and provenance subsets."""
        out: dict[str, str] = {}
        for prefix, section in (("identity", self.identity), ("provenance", self.provenance)):
            for key, value in section.model_dump().items():
                if value is not None:
                    out[f"{prefix}.{key}"] = str(value)
        out["engine"] = self.engine
        out["dt"] = str(self.dt)
        out["seed"] = str(self.seed)
        return out


def _git(args: list[str], cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def git_state(repo: Path = REPO_ROOT) -> tuple[str, bool]:
    """Return (HEAD SHA, dirty flag). Untracked files count as dirty; outside git, ("unknown", True)."""
    try:
        sha = _git(["rev-parse", "HEAD"], repo)
        dirty = bool(_git(["status", "--porcelain", "--ignore-submodules=none"], repo))
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True
    return sha, dirty


def build_run_card(config: RunConfig, repo: Path = REPO_ROOT, **identity_extra: Any) -> RunCard:
    sha, dirty = git_state(repo)
    return RunCard(
        created_utc=_dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        identity=Identity(
            run_id=config.run_id, paper=config.paper, experiment=config.experiment, **identity_extra
        ),
        provenance=Provenance(
            config_hash=config.config_hash(),
            git_sha=sha,
            git_dirty=dirty,
            hostname=socket.gethostname(),
            platform=platform.platform(),
            python=platform.python_version(),
        ),
        config=config.model_dump(mode="json"),
        seed=config.seed,
        engine=config.engine,
        dt=config.dt,
    )


def plain_run_card(
    config: dict[str, Any], *, engine: str, task: str, seed: int = 0, dt: float = 0.0
) -> RunCard:
    """Run card of a run without a RunConfig (graph-only, analytic or flyvis): ``config`` (with ``run_id``,
    ``paper``, ``experiment``) and its hash; ``dt`` the step in ms (0: no time step)."""
    stand_in = RunConfig(
        run_id=config["run_id"],
        paper=config["paper"],
        experiment=config["experiment"],
        seed=seed,
        engine="torch_csr",
        dt=1.0,
    )
    data = build_run_card(stand_in, task=task).model_dump(mode="json")
    data |= {"config": config, "engine": engine, "dt": dt}
    data["provenance"]["config_hash"] = sha256_hex(canonical_json(config))
    return RunCard.model_validate(data)


def default_tracking_uri() -> str:
    """MLFLOW_TRACKING_URI, else the dashboard's sqlite store under data/mlruns (scripts/dashboard.sh)."""
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if uri:
        return uri
    return f"sqlite:///{(REPO_ROOT / 'data' / 'mlruns' / 'mlflow.db').resolve()}"


def mlflow_run(
    experiment: str, run_name: str, tags: dict[str, str], tracking_uri: str | None = None
) -> tuple[Any, str]:
    """Create an MLflow run, and its experiment if new; return (client, run id).

    For a new experiment on a sqlite store, artifacts go to <store dir>/artifacts, the dashboard's
    default artifact root.
    """
    import mlflow

    uri = tracking_uri or default_tracking_uri()
    client = mlflow.MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        location = None
        if uri.startswith("sqlite:///"):
            location = (Path(uri.removeprefix("sqlite:///")).parent / "artifacts").resolve().as_uri()
        exp_id = client.create_experiment(experiment, artifact_location=location)
    else:
        exp_id = exp.experiment_id
    return client, client.create_run(exp_id, run_name=run_name, tags=tags).info.run_id


def log_run_card(card: RunCard, tracking_uri: str | None = None, experiment_name: str | None = None) -> str:
    """Log the card to MLflow as run tags and a run_card.yaml artifact; return the MLflow run id."""
    import tempfile

    name = experiment_name or f"paper{card.identity.paper}-{card.identity.experiment}"
    client, run_id = mlflow_run(name, card.identity.run_id, card.tags(), tracking_uri)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            client.log_artifact(run_id, str(card.write(Path(tmp) / "run_card.yaml")))
        client.log_param(run_id, "config_hash", card.provenance.config_hash)
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")
    return run_id


def flat_metrics(prefix: str, value: Any, out: dict[str, float]) -> None:
    """Add every finite number (and bool) in a nested dict to ``out`` under a dotted name."""
    if isinstance(value, bool) or (isinstance(value, int | float) and math.isfinite(value)):
        out[prefix] = float(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            flat_metrics(f"{prefix}.{k}", v, out)
