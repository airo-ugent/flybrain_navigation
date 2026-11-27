"""Build the VPN interface and the first-week VPN-input audit, draw the figures and log them to MLflow.

Needs the neuropil counts (``python -I -m flybrain.connectome.neuropils``). Writes
data/derived/vpn_interface/<hash>/ (frozen), data/figures/WP1_vpn_audit/<run>/ (light and dark) and an
MLflow run in experiment "WP1-audit" with a run card. Run through scripts/polite_run.sh::

    uv run --frozen python -I -m flybrain.frontend.vpn_interface.run
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys
from pathlib import Path

import yaml

from flybrain.connectome.neuropils import find_neuropil_counts
from flybrain.provenance.run_card import REPO_ROOT, RunCard, default_tracking_uri, plain_run_card
from flybrain.viz.figures import log_figures, save_themed

from .build import InterfaceBuild, build
from .figure import audit_stacked_bar, missing_types_bar

EXPERIMENT_DIR = "WP1_vpn_audit"
MLFLOW_EXPERIMENT = "WP1-audit"


def run_card(run: str, b: InterfaceBuild) -> RunCard:
    """Run card (identity and provenance) for an anatomy-only build: no engine, no seed, no step.

    plain_run_card with the build's own config (sources and parameters), its hash, and "none (anatomy)"
    as engine; dt stays 1.0, the value earlier cards of this run carry (there is no step here).
    """
    cfg = {
        "run_id": run,
        "paper": "A",
        "experiment": "E1",
        "work_package": "WP1",
        "step": "first-week VPN-input audit (docs/04 E1 item 2) and the VPN interface (docs/05 2.5)",
        "sources": b.manifest["sources"],
        "params": b.manifest["params"],
        "interface_dir": str(b.out.relative_to(REPO_ROOT)) if b.out.is_relative_to(REPO_ROOT) else str(b.out),
        "interface_content_sha256": b.manifest["interface_content_sha256"],
    }
    return plain_run_card(
        cfg, engine="none (anatomy)", task="WP1 VPN-input audit and interface edge set (anatomy only)", dt=1.0
    )


def figures(b: InterfaceBuild, run: str) -> list[Path]:
    by = b.by_type
    bars = (
        (by[by["h3_target"] | by["extra_target"]], "H3 targets and LC10a", "audit_h3_lc10a"),
        (by[by["audited"]], "Audited VPN types (DN-projecting, H3 targets, LC10a)", "audit_by_type"),
        (by, "All VPN types", "audit_all_vpn_types"),
    )
    paths: list[Path] = []
    for df, title, name in bars:
        paths += save_themed(
            audit_stacked_bar, df, title=title, experiment=EXPERIMENT_DIR, run=run, name=name
        )
    paths += save_themed(
        missing_types_bar, b.missing, experiment=EXPERIMENT_DIR, run=run, name="missing_ol_types"
    )
    return paths


def log_mlflow(card: RunCard, b: InterfaceBuild, fig_paths: list[Path]) -> str:
    import mlflow

    from flybrain.provenance.run_card import log_run_card

    run_id = log_run_card(card, experiment_name=MLFLOW_EXPERIMENT)
    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    c = b.manifest["counts"]
    metrics = ["vpn_neurons", "vpn_types", "vpn_types_dn_projecting", "vpn_types_audited", "interface_edges"]
    for k in [*metrics, "interface_synapses", "missing_ol_types_onto_audited"]:
        client.log_metric(run_id, k, float(c[k]))
    aud = b.by_type[b.by_type["audited"]]
    tot = aud[["input_syn", "flyvis", "missing_ol", "core", "unknown"]].sum()
    for k in ("flyvis", "missing_ol", "core", "unknown"):
        client.log_metric(run_id, f"audited_share_{k}", float(tot[k] / tot["input_syn"]))
    client.set_tag(run_id, "interface_content_sha256", b.manifest["interface_content_sha256"])
    client.set_tag(run_id, "interface_dir", b.out.name)
    log_figures(fig_paths, run_id, client=client)
    for name in (
        "manifest.yaml",
        "audit_by_type.parquet",
        "audit_missing_types.parquet",
        "vpn_types.parquet",
    ):
        client.log_artifact(run_id, str(b.out / name), artifact_path="tables")
    return run_id


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)

    def log(msg: str) -> None:
        print(f"[{_dt.datetime.now():%H:%M:%S}] {msg}", flush=True)

    b = build(find_neuropil_counts(), log=log)
    run = args.run or f"wp1-vpn-audit-{_dt.datetime.now():%Y%m%d-%H%M}"
    card = run_card(run, b)
    fig_dir = REPO_ROOT / "data" / "figures" / EXPERIMENT_DIR / run
    fig_dir.mkdir(parents=True, exist_ok=True)
    card.write(fig_dir / "run_card.yaml")
    paths = figures(b, run)
    log(f"{len(paths)} figure files in {fig_dir}")
    print(yaml.safe_dump(b.manifest["counts"], sort_keys=False))
    if not args.no_mlflow:
        rid = log_mlflow(card, b, paths)
        log(f"MLflow experiment {MLFLOW_EXPERIMENT}, run {rid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
