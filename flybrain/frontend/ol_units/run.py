"""Build, freeze and exercise the added optic-lobe units: ``python -I -m flybrain.frontend.ol_units.run``.

1. Builds the units from male-cns v1.0, the frozen VPN interface and the pinned flyvis member and freezes
   them under ``data/derived/ol_units/<id>/``.
2. Runs them beside the sprint 3 chain (input map 68d9cf1e77830221) on the rotating synthetic panorama,
   per frame at the native step and as one sequence, timed on the CPU.
3. Moving ON and OFF edges in 8 directions on the right eye's lattice: unit responses and their hash, the
   docs/06 section 5 golden ("the LPi and Li units against their hashed response to moving edges").
4. The anatomy hash the input map would get with ``added_unit_parameters`` filled (computed, not frozen).
5. Figures (light and dark) and an MLflow run with run card.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import time
from typing import Any

import numpy as np
import yaml
from scipy.sparse.linalg import eigs

from flybrain.connectome.sources import DATA_ROOT
from flybrain.frontend.flyvis_wrapper import pin
from flybrain.frontend.flyvis_wrapper.lattice import LATTICE
from flybrain.frontend.flyvis_wrapper.stimuli import GREY, _render, _timeline
from flybrain.frontend.vpn_interface.types import EXTRA_TARGETS, H3_TARGETS
from flybrain.interfaces import input_map as im

from .units import FAMILIES, OlUnits, build, flyvis_params, freeze, input_shares, load

MAP_ID = "68d9cf1e77830221"
MAP_ANATOMY = "33fd758b455a82537d70ed532139bed61012f574af1a730ebf965f440641f6d0"
MAP_CALIBRATION = "c1d0ea745698e99d0c9709e8953d790bdd397d5b7f289ef375b8995536bb3bc2"
DIRECTIONS = tuple(range(0, 360, 45))
POLARITIES = {"ON": 1.0, "OFF": 0.0}
EDGE = {"speed_deg_s": 60.0, "pre_s": 0.5, "duration_s": 2.4, "post_s": 0.5}
APERTURE_DEG = 12 * pin.INTER_COLUMN_DEG
FRAMES = 50  # rotating-panorama frames for the chain run
GOLDEN_ID = "a92b6a1d6593b59a"  # registered moving-edge golden (docs/decisions/wp1-ol-units.md)


def moving_edge(direction_deg: float, level: float) -> np.ndarray:
    """(n_frames, 721): from onset an edge enters the grey-surround aperture and sweeps it towards
    ``direction_deg``, leaving ``level`` behind it."""
    times, _, _ = _timeline(EDGE["pre_s"], EDGE["duration_s"], EDGE["post_s"], pin.NATIVE_DT_S)
    d = np.array([np.cos(np.radians(direction_deg)), np.sin(np.radians(direction_deg))])

    def field(x: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
        front = -APERTURE_DEG + EDGE["speed_deg_s"] * t
        return np.where((t >= 0) & (x * d[0] + y * d[1] <= front), level, GREY)

    return _render(field, times, LATTICE, APERTURE_DEG, True)


def anatomy_with_units(m: im.InputMap, ol_id: str, ol_sha: str, multiple: float | None) -> tuple[str, str]:
    """(anatomy hash, map id) with the placeholder replaced by a record of the units (None: no units)."""
    rec = {"status": "built", "ol_units_id": ol_id, "ol_units_sha256": ol_sha, "gate_b_multiple": multiple}
    if multiple is None:
        rec = {"status": "no added units (D1 gate (b) fallback)", "ol_units_id": ol_id}
    comps = {**m.components, "added_unit_parameters": im.component("added_unit_parameters", "record", rec)}
    m2 = im.InputMap(comps)
    return m2.anatomy_sha256, m2.map_id


def figure(data: dict[str, Any], *, theme: str = "light") -> Any:
    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import theme_context

    with theme_context(theme) as p:
        fig = new_figure(theme, 11.0, 4.2)
        ax = fig.add_subplot(1, 2, 1)
        series = [(f, pol) for f in FAMILIES for pol in POLARITIES]
        for i, (f, pol) in enumerate(series):
            y = data["edge_peak"][f][pol]
            ax.plot(DIRECTIONS, y, color=p.series[i], lw=2, marker="o", ms=4, label=f"{f} {pol}")
        ax.axhline(0, color=p.baseline, lw=0.8)
        ax.set_xticks(DIRECTIONS)
        ax.set_xlabel("edge direction (deg, lattice frame), right eye")
        ax.set_ylabel("peak mean change of V (right-side units)")
        ax.set_title(f"Moving edges, {EDGE['speed_deg_s']:g} deg/s, multiple 1", fontsize=8)
        ax.legend(fontsize=7, frameon=False)
        ax.grid(color=p.grid, lw=0.6)
        ax = fig.add_subplot(1, 2, 2)
        for i, (name, tr) in enumerate(data["chain_traces"].items()):
            ax.plot(np.arange(len(tr)) * 1e3 * pin.NATIVE_DT_S, tr, color=p.series[i], lw=1.6, label=name)
        ax.axhline(0, color=p.baseline, lw=0.8)
        ax.set_xlabel("model time (ms), native step 20 ms")
        ax.set_ylabel("mean I_k / g_fe per neuron")
        ax.set_title("Rotating panorama: VPN current terms from flyvis and from the units", fontsize=8)
        ax.legend(fontsize=7, frameon=False)
        ax.grid(color=p.grid, lw=0.6)
        title = f"Added optic-lobe units {data['ol_id']} (LPi, Li) on input map {MAP_ID}"
        fig.suptitle(title, fontsize=9, color=p.ink)
    return fig


def log_report(
    run: str,
    task: str,
    m: im.InputMap,
    tags: dict[str, str],
    report: dict[str, Any],
    artifact: str,
    paths: list,
    metrics: dict[str, float] | None = None,
) -> None:
    """An MLflow run: run card, ``tags`` and the input map's hashes, ``metrics``, the report and figures."""
    import mlflow

    from flybrain.config import RunConfig
    from flybrain.provenance.run_card import build_run_card, default_tracking_uri, log_run_card
    from flybrain.viz.figures import log_figures

    card = build_run_card(
        RunConfig(run_id=run, paper="A", experiment="WP1-ol-units", seed=0, engine="torch_csr", dt=20.0),
        task=task,
    )
    run_id = log_run_card(card)
    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    for k, v in {**tags, **m.hashes()}.items():
        client.set_tag(run_id, k, v)
    for k, v in (metrics or {}).items():
        client.log_metric(run_id, k, v)
    client.log_dict(run_id, json.loads(json.dumps(report, default=str)), artifact)
    log_figures(paths, run_id, client=client)
    print("mlflow run", run_id)


def chain_run(
    m: im.InputMap, fe: Any, tables: dict, record: dict
) -> tuple[dict[str, Any], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """The units beside the sprint 3 chain on the rotating panorama, per frame and as one sequence: the
    report, the LPLC2 and LC4 current traces, the grey flyvis activity and the VPN ids."""
    chain = im.FrontEndChain(m, fe)
    units = OlUnits(tables, record, fe.cell_types, chain.op.vpn_ids)
    images = im.render_rotating(im.synthetic_panorama(), FRAMES, 1.0)
    chain.reset()
    act0 = chain._activity(chain.state.nodes.activity.numpy())
    units.reset(act0)
    grey_v = units.v.copy()
    t_units, cur_fv, cur_u = [], [], []
    for img in images:
        _, c, _ = chain.step(img)
        act = chain._activity(chain.state.nodes.activity.numpy())
        t1 = time.perf_counter()
        cur_u.append(units.step(act))
        t_units.append(time.perf_counter() - t1)
        cur_fv.append(c)
    cur_fv, cur_u = np.stack(cur_fv), np.stack(cur_u)
    cols = chain.sampler.sample(images)
    act_seq = np.transpose(fe.run(np.transpose(cols, (1, 0, 2))).data, (1, 0, 2, 3))
    v_seq, cur_u_seq = units.run(act_seq, act0)
    vpn_type = m.table("vpn_neurons").set_index("neuron_id").reindex(chain.op.vpn_ids)["type"]
    rel = float(np.max(np.abs(cur_u - cur_u_seq)) / max(np.max(np.abs(cur_u_seq)), 1e-12))
    traces, per_type = {}, {}
    for t in (*H3_TARGETS, *EXTRA_TARGETS):
        sel = (vpn_type == t).to_numpy()
        per_type[t] = {
            "flyvis_mean_abs": float(np.abs(cur_fv[:, sel]).mean()),
            "units_mean": float(cur_u[:, sel].mean()),
        }
        if t in ("LPLC2", "LC4"):
            traces[f"{t} flyvis"] = cur_fv[:, sel].mean(1)
            traces[f"{t} units"] = cur_u[:, sel].mean(1)
    report = {
        "frames": FRAMES,
        "dt_s": units.dt,
        "euler_rate_dt_over_max_tau_dt": units.rate,
        "units_step_ms_median": 1e3 * float(np.median(t_units)),
        "stream_vs_sequence_max_rel_diff": rel,
        "grey_steady_v_percentiles_0_5_50_95_100": np.percentile(grey_v, [0, 5, 50, 95, 100]).tolist(),
        "unit_unit_spectral_radius": float(np.abs(eigs(units.U, k=1, return_eigenvectors=False)[0])),
        "unit_v_range": [float(v_seq.min()), float(v_seq.max())],
        "units_active_share": float((v_seq > 0).mean()),
        "vpn_driven_by_units": int((abs(units.O).sum(1) > 0).sum()),
        "currents_by_type": per_type,
    }
    return report, traces, act0, chain.op.vpn_ids


def edge_golden(fe: Any, tables: dict, record: dict, vpn_ids: np.ndarray, act0: np.ndarray, h: str) -> dict:
    """Moving edges on the right eye (left eye grey): check and write the registered golden, and report the
    family peaks with and without unit-to-unit edges."""
    stims = [moving_edge(d, lv) for lv in POLARITIES.values() for d in DIRECTIONS]
    r = fe.run(np.stack([*stims, np.full_like(stims[0], GREY)])).data
    n_pre = round(EDGE["pre_s"] / pin.NATIVE_DT_S)
    u = tables["units"]
    right = (u["side"] == "R").to_numpy()
    ut, fam = u.loc[right, "type"].to_numpy(), u.loc[right, "family"].to_numpy()
    types = sorted(set(ut))

    def edge_dv(op: OlUnits) -> np.ndarray:
        """(condition, frame, right-side unit) change of V from the last grey frame."""
        v = [op.run(np.stack([r[c], r[-1]], axis=1), act0)[0][:, right] for c in range(len(stims))]
        return np.stack([x - x[n_pre - 1] for x in v])

    def peaks(dv: np.ndarray) -> dict[str, dict[str, list[float]]]:
        """Per family and polarity: the signed peak of the family-mean change, per direction."""
        out: dict[str, dict[str, list[float]]] = {}
        for f in FAMILIES:
            mean = dv[:, n_pre:, fam == f].mean(-1).reshape(len(POLARITIES), len(DIRECTIONS), -1)
            out[f] = {
                pol: [float(s[np.argmax(np.abs(s))]) for s in mean[k]] for k, pol in enumerate(POLARITIES)
            }
        return out

    dv = edge_dv(OlUnits(tables, record, fe.cell_types, vpn_ids))
    golden = np.round(
        np.stack([dv[:, :, ut == t].mean(-1) for t in types], -1), 4
    )  # (condition, frame, type)
    golden_sha = im.arrays_sha256({"dv_by_type": golden})
    if golden_sha[:16] != GOLDEN_ID and os.environ.get("FLYBRAIN_REGENERATE_GOLDENS") != "1":
        raise SystemExit(
            f"moving-edge golden {golden_sha[:16]} differs from the registered {GOLDEN_ID}; "
            "regenerate with FLYBRAIN_REGENERATE_GOLDENS=1 in a reviewed pull request"
        )
    gdir = DATA_ROOT / "derived" / "ol_units_edges" / golden_sha[:16]
    gdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        gdir / "edges.npz",
        dv_by_type=golden,
        types=np.array(types),
        directions_deg=np.array(DIRECTIONS, dtype=np.float64),
        polarities=np.array(list(POLARITIES)),
    )
    manifest = {
        "golden_sha256": golden_sha,
        "ol_units_sha256": h,
        "multiple": 1.0,
        "member_checkpoint_sha256": pin.MEMBER_CHECKPOINT_SHA256,
        "edge": EDGE,
        "aperture_deg": APERTURE_DEG,
        "content": "per-type mean change of V of right-side units from the last grey frame, rounded to 1e-4",
    }
    (gdir / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    no_uu = OlUnits(tables, record, fe.cell_types, vpn_ids, unit_edges=False)
    return {
        "golden_sha256": golden_sha,
        "path": str(gdir),
        "right_side_types": len(types),
        "peak_by_family": peaks(dv),
        "peak_by_family_without_unit_unit_edges": peaks(edge_dv(no_uu)),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=_dt.datetime.now().strftime("ol-units-%Y%m%dT%H%M%S"))
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)

    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd

    m = im.load(im.DERIVED_ROOT / MAP_ID, expect_anatomy=MAP_ANATOMY, expect_calibration=MAP_CALIBRATION)
    anatomy = im.anatomy_inputs_from_data()
    fe = FlyvisFrontEnd.load()
    t0 = time.perf_counter()
    tables, record = build(anatomy.neurons, anatomy.interface, flyvis_params(fe.network))
    listed = m.table("added_unit_neurons")["neuron_id"].to_numpy()
    if not np.array_equal(tables["units"]["neuron_id"].to_numpy(), listed):
        raise RuntimeError("the units differ from the input map's added_unit_neurons")
    sources = {
        "input_map": {"id": MAP_ID, "anatomy_sha256": MAP_ANATOMY},
        "vpn_interface": anatomy.interface_record["directory_hash"],
        "vpn_interface_content_sha256": anatomy.interface_record["interface_content_sha256"],
        "male-cns": anatomy.sources["male-cns"],
        "flyvis": im.flyvis_identity(),
    }
    out = freeze(tables, record, sources)
    tables, doc = load(out)
    h = doc["sha256"]
    i = tables["inputs"]
    report: dict[str, Any] = {
        "run": args.run,
        "ol_units": str(out),
        "ol_units_sha256": h,
        "build_s": round(time.perf_counter() - t0, 1),
        "units": tables["units"].groupby("family").size().to_dict(),
        "unit_types": int(tables["units"]["type"].nunique()),
        "inputs_rows": len(i),
        "inputs_by_source": i.groupby("source")["count"].sum().to_dict(),
        "scale_rule_rows": i.groupby("scale_rule").size().to_dict(),
        "scale_rule_sign_types": sorted(set(i.loc[i["scale_rule"] == "sign", "malecns_type"])),
        "outputs_rows": len(tables["outputs"]),
        "outputs_synapses": int(tables["outputs"]["count"].sum()),
        "shares": input_shares(anatomy.interface, tables["units"]),
        "record": record,
    }
    del anatomy
    report["chain"], traces, act0, vpn_ids = chain_run(m, fe, tables, record)
    print(json.dumps(report, indent=1, default=str))
    report["edges"] = edge_golden(fe, tables, record, vpn_ids, act0, h)
    # the anatomy hash once the units are frozen into the map
    report["anatomy_if_frozen_in"] = {
        str(k): dict(zip(("anatomy_sha256", "map_id"), anatomy_with_units(m, out.name, h, k), strict=True))
        for k in (1.0, 0.5, 2.0, None)
    }
    print(json.dumps({k: report[k] for k in ("edges", "anatomy_if_frozen_in")}, indent=1, default=str))

    from flybrain.viz.figures import save_themed

    data = {"edge_peak": report["edges"]["peak_by_family"], "chain_traces": traces, "ol_id": out.name}
    paths = save_themed(figure, data, experiment="WP1_ol_units", run=args.run, name="ol_units")
    print("\n".join(str(p) for p in paths))
    if not args.no_mlflow:
        tags = {"ol_units_sha256": h, "ol_units_edges_golden_sha256": report["edges"]["golden_sha256"]}
        metrics = {"units_step_ms_median": report["chain"]["units_step_ms_median"]}
        log_report(args.run, "added optic-lobe units: build, chain, moving edges", m, tags, report,
                   "ol_units_report.json", paths, metrics)  # fmt: skip


if __name__ == "__main__":
    main()
