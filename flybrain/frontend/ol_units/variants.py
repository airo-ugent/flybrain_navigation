"""LPi and Li unit variants against flyvis' currents: ``python -I -m flybrain.frontend.ol_units.variants``.

The frozen units (bc1d85f8e6f52494) under each variant of docs/decisions/wp1-ol-units.md ("Variants"):
(a) 10 Euler substeps of 2 ms per frame, (b) tau floored at the step, (c) no unit-to-unit edges, each with
inputs normalised per presynaptic type or not, at gate (b) multiples 1, 0.5 and 2. Stimuli: the moving
edges and the registered loom (bc_loom_lv40ms) on the right eye's lattice (left eye grey), and the
rotating synthetic panorama through the sprint 3 chain (renderer, sampler, flyvis). Reported per variant:
stability at grey, voltage range, and the units' currents onto LPLC2 and LC4 against flyvis'.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import time
from typing import Any

import numpy as np

from flybrain.connectome.sources import REPO_ROOT
from flybrain.frontend.flyvis_wrapper.pin import NATIVE_DT_S
from flybrain.frontend.stimuli import D1StimulusConfig, build_set, stimulus_sha256
from flybrain.interfaces import input_map as im

from .run import DIRECTIONS, EDGE, MAP_ANATOMY, MAP_CALIBRATION, MAP_ID, POLARITIES, log_report, moving_edge
from .units import DERIVED_ROOT, FAMILIES, OlUnits, load

UNITS_ID = "bc1d85f8e6f52494"
UNITS_SHA = "bc1d85f8e6f52494afc5f2b789c307d619576b0c9195d47d904edf767fa4a99f"
LOOM = "bc_loom_lv40ms"
DYNAMICS = {
    "a_substep": {"substeps": 10},
    "b_tau_floor": {"tau_min_s": NATIVE_DT_S},
    "c_no_unit_edges": {"unit_edges": False},
}
# name -> OlUnits keywords: the three dynamics, each without and with input normalisation
VARIANTS = {
    f"{d}{'_norm' if n else ''}": {**kw, "normalise": n} for d, kw in DYNAMICS.items() for n in (0, 1)
}
MULTIPLES = (1.0, 0.5, 2.0)
TARGETS = ("LPLC2", "LC4")
SHOWN = ("rate", "max_dv_per_frame", "period2_index", "frame_jacobian_radius", "v_range", "within_10x")
FRAMES = 50  # rotating-panorama frames, as run.py


def frame_radius(op: OlUnits) -> float:
    """Spectral radius of one frame's Jacobian at the current state (below 1: locally stable)."""
    if op.U.nnz == 0:
        return abs(1 - op.rate) ** op.substeps
    lam = np.linalg.eigvals(op.U @ np.diag((op.v > 0).astype(np.float64)))
    return float(np.max(np.abs(1 - op.rate + op.rate * lam)) ** op.substeps)


def grey_stability(op: OlUnits, act0: np.ndarray) -> dict[str, float]:
    """After :meth:`OlUnits.reset`, 20 more grey frames: largest step-to-step |dV| over the last 10, the
    period-2 index (|V_t - V_t-1| over |V_t - V_t-2| + |V_t - V_t-1|, 0.5 or more alternates) and radius."""
    op.reset(act0)
    vs = [op.v.copy()]
    for _ in range(20):
        op.step(act0)
        vs.append(op.v.copy())
    v = np.stack(vs[-12:])
    d1 = np.abs(np.diff(v, axis=0)).max(1)[1:]
    d2 = np.abs(v[2:] - v[:-2]).max(1)
    return {
        "max_dv_per_frame": float(d1.max()),
        "period2_index": float(np.max(d1 / np.maximum(d1 + d2, 1e-12))),
        "frame_jacobian_radius": frame_radius(op),
        "grey_v_min_median_max": [float(op.v.min()), float(np.median(op.v)), float(op.v.max())],
    }


def type_mean(cur: np.ndarray, sel: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {t: cur[..., s].mean(-1) for t, s in sel.items()}


def summarise(cur: np.ndarray, sel: dict[str, np.ndarray]) -> dict[str, Any]:
    """cur (..., T, n_vpn) -> per target: mean |I| over everything, and the type-mean trace(s)."""
    return {
        "abs": {t: float(np.abs(cur[..., s]).mean()) for t, s in sel.items()},
        "mean": type_mean(cur, sel),
    }


def compare(units: dict[str, Any], fv: dict[str, Any], grey_u: dict, grey_f: dict) -> dict[str, Any]:
    """Per target: level ratio (mean |I| units / flyvis) and evoked ratio (largest |change of the type
    mean from grey|, units / flyvis)."""
    out = {}
    for t in TARGETS:
        level = float(np.abs(units["abs"][t]) / max(fv["abs"][t], 1e-12))
        eu = float(np.abs(units["mean"][t] - grey_u[t]).max())
        ef = float(np.abs(fv["mean"][t] - grey_f[t]).max())
        out[t] = {
            "level_ratio": level,
            "evoked_ratio": eu / max(ef, 1e-12),
            "units_mean": float(units["mean"][t].mean()),
            "flyvis_mean": float(fv["mean"][t].mean()),
        }
    return out


def flyvis_sequences(fe: Any, chain: im.FrontEndChain, loom: Any) -> tuple[dict[str, np.ndarray], float]:
    """flyvis activity per stimulus, (condition, T, 2, types, 721), the left eye grey on the lattice; and
    the seconds the panorama took through renderer, sampler and flyvis."""
    edges = [moving_edge(d, lv) for lv in POLARITIES.values() for d in DIRECTIONS]
    r = fe.run(np.stack([*edges, np.full_like(edges[0], 0.5)])).data
    seq = {"edges": np.stack([np.stack([r[c], r[-1]], axis=1) for c in range(len(edges))])}
    r = fe.run(np.stack([loom.frames, np.full_like(loom.frames, 0.5)])).data
    seq["loom"] = np.stack([r[0], r[1]], axis=1)[None]
    t0 = time.perf_counter()
    cols = chain.sampler.sample(im.render_rotating(im.synthetic_panorama(), FRAMES, 1.0))
    seq["panorama"] = np.transpose(fe.run(np.transpose(cols, (1, 0, 2))).data, (1, 0, 2, 3))[None]
    return seq, time.perf_counter() - t0


def variant_row(
    op: OlUnits, act0: np.ndarray, seq: dict, onset: dict, fv: dict, grey_f: dict, sel: dict, fam: np.ndarray
) -> tuple[dict[str, Any], dict[str, Any]]:
    """One variant at one multiple: its report entry (grey stability, voltage range, currents against
    flyvis' per stimulus) and its figure row (first loom and first edge condition)."""
    res: dict[str, Any] = {"rate": op.rate, **grey_stability(op, act0)}
    v_grey = op.v.copy()
    grey_u = {t: float(v) for t, v in type_mean(op.O @ np.maximum(v_grey, 0), sel).items()}
    lo, hi, row = np.inf, -np.inf, {}
    for s, x in seq.items():
        runs = [op.run(c, act0) for c in x]
        v = np.stack([a for a, _ in runs])
        cur = np.stack([b for _, b in runs])
        lo, hi = min(lo, float(v.min())), max(hi, float(v.max()))
        res[s] = compare(summarise(cur, sel), fv[s], grey_u, grey_f)
        dv = v - v[:, onset[s] - 1 : onset[s]] if onset[s] else v - v_grey
        fm = {f: dv[..., fam == f].mean(-1) for f in FAMILIES}
        res[s]["peak_family_dv"] = {f: float(x.flat[np.abs(x).argmax()]) for f, x in fm.items()}
        if s == "loom":
            row["loom_dv"] = {f: dv[0][:, fam == f].mean(-1) for f in FAMILIES}
            row["loom_cur"] = type_mean(cur[0], sel)
        if s == "edges":
            row["edge_dv"] = {f: dv[0][:, fam == f].mean(-1) for f in FAMILIES}
    res["v_range"] = [lo, hi]
    pairs = [res[s][t] for s in seq for t in TARGETS]
    ratios = [p[q] for p in pairs for q in ("level_ratio", "evoked_ratio")]
    res["within_10x"] = {
        "level": all(0.1 <= p["level_ratio"] <= 10 for p in pairs),
        "evoked": all(0.1 <= p["evoked_ratio"] <= 10 for p in pairs),
        "ratio_min_max": [min(ratios), max(ratios)],
    }
    return res, row


def figure(data: dict[str, Any], *, theme: str = "light") -> Any:
    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import theme_context

    names = list(data["rows"])
    cols = ("loom: unit mean change of V", "loom: LPLC2 I / g_fe", "loom: LC4 I / g_fe",
            "edge ON 0 deg: unit mean change of V")  # fmt: skip
    with theme_context(theme) as p:
        fig = new_figure(theme, 13.0, 2.0 * len(names) + 0.8)
        for r, name in enumerate(names):
            d = data["rows"][name]
            for c, title in enumerate(cols):
                ax = fig.add_subplot(len(names), len(cols), r * len(cols) + c + 1)
                if c in (0, 3):
                    t, key = (data["t_loom"], "loom_dv") if c == 0 else (data["t_edge"], "edge_dv")
                    for i, f in enumerate(FAMILIES):
                        ax.plot(t, d[key][f], color=p.series[i], lw=1.4, label=f)
                else:
                    tgt = TARGETS[c - 1]
                    ax.plot(data["t_loom"], data["fv_loom"][tgt], color=p.series[2], lw=1.4, label="flyvis")
                    ax.plot(data["t_loom"], d["loom_cur"][tgt], color=p.series[3], lw=1.4, label="units")
                ax.axhline(0, color=p.baseline, lw=0.8)
                ax.axvline(0, color=p.muted, lw=0.6, ls=":")
                ax.grid(color=p.grid, lw=0.5)
                ax.tick_params(labelsize=6)
                if r == 0:
                    ax.set_title(title, fontsize=7)
                if c == 0:
                    ax.set_ylabel(name.replace("_", " "), fontsize=7)
                if r == 0 and c in (0, 1):
                    ax.legend(fontsize=6, frameon=False)
                if r == len(names) - 1:
                    ax.set_xlabel("time from onset (s)", fontsize=7)
        fig.suptitle(f"LPi and Li unit variants ({UNITS_ID}), multiple 1, input map {MAP_ID}", fontsize=9,
                     color=p.ink)  # fmt: skip
    return fig


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=_dt.datetime.now().strftime("ol-variants-%Y%m%dT%H%M%S"))
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)

    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd

    t_start = time.perf_counter()
    m = im.load(im.DERIVED_ROOT / MAP_ID, expect_anatomy=MAP_ANATOMY, expect_calibration=MAP_CALIBRATION)
    tables, doc = load(DERIVED_ROOT / UNITS_ID, expect=UNITS_SHA)
    fe = FlyvisFrontEnd.load()
    chain = im.FrontEndChain(m, fe)
    chain.reset()
    act0 = chain._activity(chain.state.nodes.activity.numpy())  # (2, types, 721), grey
    vpn = m.table("vpn_neurons").set_index("neuron_id").reindex(chain.op.vpn_ids)
    sel = {t: (vpn["type"] == t).to_numpy() for t in TARGETS}
    fam = tables["units"]["family"].to_numpy()
    loom = build_set(D1StimulusConfig.from_yaml(REPO_ROOT / "experiments/D1_gates/stimuli.yaml"))[LOOM]
    seq, t_pan = flyvis_sequences(fe, chain, loom)
    onset = {"edges": round(EDGE["pre_s"] / NATIVE_DT_S), "loom": loom.onset_frame, "panorama": 0}
    fv = {k: summarise(chain.op(s), sel) for k, s in seq.items()}
    grey_f = {t: float(v) for t, v in type_mean(chain.op(act0), sel).items()}
    report: dict[str, Any] = {
        "run": args.run,
        "ol_units": {"id": UNITS_ID, "sha256": doc["sha256"], "tau_s": doc["record"]["tau_s"]},
        "input_map": MAP_ID,
        "loom": {"name": LOOM, "sha256": stimulus_sha256(loom), "frames": loom.n_frames},
        "panorama_render_sample_flyvis_s": round(t_pan, 1),
        "flyvis": {
            k: {t: {"mean_abs": v["abs"][t], "type_mean": float(v["mean"][t].mean())} for t in TARGETS}
            for k, v in fv.items()
        },
        "grey_flyvis_type_mean": grey_f,
        "variants": {},
    }
    rows = {}
    for name, kw in VARIANTS.items():
        for k in MULTIPLES:
            t1 = time.perf_counter()
            op = OlUnits(tables, doc["record"], fe.cell_types, chain.op.vpn_ids, multiple=k, **kw)
            res, row = variant_row(op, act0, seq, onset, fv, grey_f, sel, fam)
            res = {"keywords": kw, "multiple": k, **res, "seconds": round(time.perf_counter() - t1, 1)}
            report["variants"][f"{name}_x{k:g}"] = res
            print(f"{name} x{k:g}", json.dumps({q: res[q] for q in SHOWN}), flush=True)
            if k == 1.0:
                rows[name] = row
    # (b) at the literal floor (tau = step) is the rule as written: Euler rate 1 in both
    report["b_equals_as_written"] = all(
        report["variants"][f"b_tau_floor{n}_x{k:g}"]["rate"] == 1.0 for n in ("", "_norm") for k in MULTIPLES
    )
    report["seconds"] = round(time.perf_counter() - t_start, 1)
    print(json.dumps(report, indent=1, default=str))

    from flybrain.viz.figures import save_themed

    data = {
        "rows": rows,
        "t_loom": loom.time,
        "t_edge": (np.arange(seq["edges"].shape[1]) - onset["edges"]) * NATIVE_DT_S,
        "fv_loom": {t: v[0] for t, v in fv["loom"]["mean"].items()},
    }
    paths = save_themed(figure, data, experiment="WP1_ol_units", run=args.run, name="ol_unit_variants")
    print("\n".join(str(p) for p in paths))
    if not args.no_mlflow:
        task = "added optic-lobe unit variants: stability and VPN currents against flyvis"
        log_report(
            args.run, task, m, {"ol_units_sha256": doc["sha256"]}, report, "ol_unit_variants.json", paths
        )


if __name__ == "__main__":
    main()
