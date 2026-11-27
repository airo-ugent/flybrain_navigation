"""E1 "Time scaling": the step responses L_fe and L_core under the stand-ins, on CPU (a smoke, not a gate
decision or a registration).

    export PATH=$HOME/.local/bin:$PATH
    CUDA_VISIBLE_DEVICES= scripts/polite_run.sh -c 6 -m 32G -g none -t ts-steps -- \\
        uv run --frozen --extra frontend python -I scripts/run_time_scaling_steps.py

L_fe: a full-field luminance step (grey 0.5 to 1.0, ON, and to 0.0, OFF) laid in the world, rendered
through the four fisheye models, sampled with the frozen input map's W, run through the pinned flyvis
member at its registered 20 ms step and turned into VPN currents I_k / g_fe (column_to_vpn, units off).
Pooled response: the mean over VPNs of |I_k(t) - I_k(onset)|, I_k(onset) the current after the last grey
frame. Output frame k is the state after integrating input frame k, so it is placed at the end of that
frame; the step starts at the beginning of its first frame. Also reported: the time to the pooled peak
and to half of it (the response overshoots its final value).

L_core: the male-cns core (torch CSR on CPU, dt 1 ms) at the stand-in operating point (Poisson background
2 Hz into every core neuron, gain 0.06875 mV, g_fe 0.05) is held at the grey current and then stepped,
at a frame boundary and without the one-frame hold, to the front end's final ON or OFF current (the mean
of the last 100 ms of the L_fe run). Rows: 5 conditions (control, two stepped, two chain) x ``trials``;
a trial's rows start from the same state, and every row gets the same Poisson events. Pooled response:
the trial-mean rate of the whole DN pool (signed mean over every DN) minus that of the same trial's grey
control row (paired: the difference is zero before the step, and the network's own fluctuations, common
to both rows, cancel), 1 ms bins, centred 9 ms boxcar. The VPN pool is reported too (its latency is the
core's input filter). As a cross-check, the "chain" rows drive the core with the front end's whole
current time course, held one frame as in the D1 chain (so chain ~ L_fe + L_hold + L_core).

Latency [design]: the time from the step to the first point at which the pooled response's change from
its pre-step baseline reaches half of its final change (mean over the last ``final_ms``) and stays there
for ``hold_ms``; linear interpolation between samples. The 5th to 95th percentile over 200 resamples of
the trials is reported with each core latency. Model time throughout (s = 1).

Outputs: data/derived/E1_time_scaling/<hash>/ (results.yaml, curves.npz, run_card.yaml), figures (light
and dark) in data/figures/E1_time_scaling/<run>/ and an MLflow run in experiment "E1-time-scaling".
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from flybrain.config import canonical_json
from flybrain.core.operating_point import core_neurons, driven_engine, instance_weights
from flybrain.frontend.eye_sampler import base_cameras, render
from flybrain.frontend.flyvis_wrapper.lattice import LATTICE
from flybrain.frontend.flyvis_wrapper.stimuli import GREY
from flybrain.interfaces import input_map as im
from flybrain.provenance.run_card import REPO_ROOT, log, plain_run_card
from flybrain.viz.figures import log_figures, new_figure, save_themed
from flybrain.viz.style import MARKERS, theme_context

_spec = importlib.util.spec_from_file_location("run_d1_gates", Path(__file__).with_name("run_d1_gates.py"))
d1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d1)

DERIVED = REPO_ROOT / "data" / "derived" / "E1_time_scaling"
FIG_EXPERIMENT = "E1_time_scaling"
MLFLOW_EXPERIMENT = "E1-time-scaling"
SMOKE = "smoke under the stand-ins, not a gate decision or a registration"
STAND_INS = (
    "Poisson 2 Hz at gain 0.06875 mV, g_fe 0.05 (from the unregistered 30 Hz target), ties_fixed, no "
    "synapse threshold, histamine excitatory, s = 1, units off, N3c as the type-level rung, the CPU "
    "torch CSR step"
)
FRAME_MS = d1.FRAME_MS  # 20 ms, flyvis' registered step

# Stand-in operating point (experiments/D1_gates/gates_bcd_30.yaml) and the frozen input map.
INPUT_MAP = "data/derived/input_map/68d9cf1e77830221"
INPUT_MAP_ANATOMY = "33fd758b455a82537d70ed532139bed61012f574af1a730ebf965f440641f6d0"
INPUT_MAP_CALIBRATION = "c1d0ea745698e99d0c9709e8953d790bdd397d5b7f289ef375b8995536bb3bc2"
GAIN_MV, DRIVE_HZ, G_FE, DT_MS, SEED = 0.06875, 2.0, 0.05, 1.0, 0
# The connectome and seed 0 of N5, N1 and N3c from the 19-per-rung male-cns ladder (ladder_floor
# bdb15ae76df1d48e, ladder/0.3, ties_fixed).
LADDER_FLOOR = "data/derived/ladder_floor/bdb15ae76df1d48e"
NETWORKS = {
    "connectome": "data/derived/ladder/identity/abdbef8fd7035e0b",
    "N5": "data/derived/ladder/N5/a9f549648f7e40d5",
    "N1": "data/derived/ladder/N1/8b236d4a81471fd0",
    "N3c": "data/derived/ladder/N3c/8a1dad6be2ceefc7",
}
STEPS = {"bright": 1.0, "dark": 0.0}  # full-field step targets from grey (ON and OFF) [design]
SUPERSAMPLE = 3  # render supersampling per output pixel

# Timelines [design]
FE_PRE, FE_STEP = 10, 50  # flyvis frames before and after the step (200 ms, 1 s)
FE_FINAL_MS = 100.0
WARMUP_MS = 300.0  # core under the grey current before the recording
CORE_PRE, CORE_STEP = 15, 35  # recorded frames before and after the step (300 ms, 700 ms)
CORE_BASE_MS, CORE_FINAL_MS = 200.0, 300.0
SMOOTH_MS, HOLD_MS = 9, 10.0
N_BOOT = 200  # trial resamples for the latency interval


# -- latency (pure) -----------------------------------------------------------------------------------------


def boxcar(y: np.ndarray, width: int) -> np.ndarray:
    """Centred moving mean over ``width`` samples (odd), shrinking at the edges."""
    k = np.ones(width)
    return np.convolve(y, k, "same") / np.convolve(np.ones(len(y)), k, "same")


def half_rise(
    t: np.ndarray,
    y: np.ndarray,
    onset: float,
    *,
    final_ms: float,
    base_ms: float = np.inf,
    hold_ms: float = 0.0,
) -> dict[str, Any]:
    """Time from ``onset`` until ``y`` has covered half of its final change and stays beyond it ``hold_ms``.

    Baseline: mean of ``y`` at ``onset - base_ms <= t <= onset``; final change: mean over the last
    ``final_ms`` (``t[-1] - final_ms < t``, so final_ms / dt samples on a grid of step dt; the last sample
    alone when ``final_ms`` is 0) minus the baseline. The crossing is interpolated linearly between the last
    sample short of half and the first one at or beyond it. ``snr`` is |final change| over the standard
    deviation of ``y`` in the final window (inf if constant).
    """
    t, y = np.asarray(t, float), np.asarray(y, float)
    base = float(y[(t >= onset - base_ms) & (t <= onset)].mean())
    fin = (t > t[-1] - final_ms) | (t == t[-1])
    final = float(y[fin].mean()) - base
    sd = float(y[fin].std())
    out = {"baseline": base, "final_change": final, "snr": abs(final) / sd if sd > 0 else float("inf"),
           "latency_ms": None}  # fmt: skip
    if final == 0:
        return out
    z = (y - base) / final  # 1 at the final change, whatever its sign
    for i in np.flatnonzero((t > onset) & (z >= 0.5)):
        if (z[(t >= t[i]) & (t <= t[i] + hold_ms)] >= 0.5).all():
            j = i - 1
            tc = t[i] if j < 0 or t[j] < onset else t[j] + (0.5 - z[j]) / (z[i] - z[j]) * (t[i] - t[j])
            out["latency_ms"] = float(max(tc, onset) - onset)
            break
    return out


def pooled_abs_change(cur: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """(T, n_vpn) currents -> (T,) mean over VPNs of |I_k(t) - I_k(ref)|."""
    return np.abs(cur - ref[None]).mean(axis=1)


def step_currents(grey: np.ndarray, target: np.ndarray, n_pre: int, n_step: int) -> np.ndarray:
    """(n_pre + n_step, n_vpn): ``grey`` for ``n_pre`` frames, then ``target``."""
    return np.vstack([np.repeat(grey[None], n_pre, 0), np.repeat(target[None], n_step, 0)]).astype(np.float32)


def binned(ev: Any, labels: np.ndarray, n_groups: int, rows: int, start: int, n_bins: int) -> np.ndarray:
    """Spike events -> counts (n_groups, rows, n_bins) per 1-step bin from step ``start``; neurons with
    label -1 are dropped."""
    g = labels[ev.neuron]
    b = ev.step - start
    keep = (g >= 0) & (b >= 0) & (b < n_bins)
    c = np.zeros((n_groups, rows, n_bins))
    np.add.at(c, (g[keep], ev.trial[keep], b[keep]), 1.0)
    return c


def median_or_none(xs: list[float | None]) -> float | None:
    v = [x for x in xs if x is not None]
    return float(np.median(v)) if v else None


# -- front end ----------------------------------------------------------------------------------------------


def front_end_steps(m: im.InputMap, fe: Any, op: im.VpnCurrentOperator) -> dict[str, Any]:
    """Columns, I_k / g_fe and the pooled response of each full-field step, with stage wall times (s)."""
    cams, sm = base_cameras(), m.sampler()
    t0 = time.perf_counter()
    cols = {k: sm.sample(render(lambda d, v=v: np.full(len(d), v), cams, SUPERSAMPLE))
            for k, v in {"grey": GREY, **STEPS}.items()}  # fmt: skip
    t_sample = time.perf_counter() - t0
    seqs = {k: np.stack([cols["grey"]] * FE_PRE + [cols[k]] * FE_STEP, axis=1) for k in STEPS}  # (2, T, 721)
    t0 = time.perf_counter()
    act = {k: np.transpose(fe.run(x).data, (1, 0, 2, 3)) for k, x in seqs.items()}  # (T, eyes, types, 721)
    t_flyvis = time.perf_counter() - t0
    act0 = fe.run(np.full((2, 1, LATTICE.n_columns), GREY, dtype=np.float32)).data[:, 0]
    t0 = time.perf_counter()
    cur = {k: op(a) for k, a in act.items()}
    grey = op(act0)
    t_op = time.perf_counter() - t0
    t = (np.arange(FE_PRE + FE_STEP) + 1) * FRAME_MS  # end of each frame
    onset = FE_PRE * FRAME_MS
    n_final = round(FE_FINAL_MS / FRAME_MS)
    out: dict[str, Any] = {"t_ms": t, "onset_ms": onset, "grey": grey, "per_step": {}}
    for k, c in cur.items():
        y = pooled_abs_change(c, c[FE_PRE - 1])  # from the state at the onset (after the last grey frame)
        ts, ys = t[FE_PRE - 1 :], y[FE_PRE - 1 :]
        r = half_rise(ts, ys, onset, final_ms=FE_FINAL_MS)
        peak = int(np.argmax(ys))
        half_peak = half_rise(ts[: peak + 1], ys[: peak + 1], onset, final_ms=0.0)["latency_ms"]
        out["per_step"][k] = r | {
            "peak_ms": float(ts[peak] - onset),
            "peak_over_final": float(ys[peak] / r["final_change"]),
            "half_peak_ms": half_peak,
            "grey_drift": float(pooled_abs_change(c[:FE_PRE], grey).max()),
            "pooled": y,
            "target": c[-n_final:].mean(axis=0),
        }
    n_frames = 2 * (FE_PRE + FE_STEP)
    per_frame = 1000 * (t_sample + t_flyvis + t_op) / n_frames
    out["wall_s"] = {"render_and_sample": t_sample, "flyvis": t_flyvis, "currents": t_op,
                     "frames": n_frames, "per_frame_ms": per_frame}  # fmt: skip
    out["cur"] = cur
    return out


# -- core ---------------------------------------------------------------------------------------------------


def core_rows(fe_out: dict[str, Any], trials: int) -> tuple[list[str], np.ndarray]:
    """Row conditions and currents (frames, rows, n_vpn): grey throughout ("control"), stepped
    ("core <step>") and the front end's own time course held one frame ("chain <step>"), aligned so the
    step falls at recorded frame CORE_PRE."""
    grey = fe_out["grey"]
    conds, cur = ["control"], [step_currents(grey, grey, CORE_PRE, CORE_STEP)]
    for k, r in fe_out["per_step"].items():
        conds.append(f"core {k}")
        cur.append(step_currents(grey, r["target"], CORE_PRE, CORE_STEP))
        lead = CORE_PRE - FE_PRE
        own = np.vstack([np.repeat(grey[None], lead, 0), fe_out["cur"][k]])[: CORE_PRE + CORE_STEP]
        own[:CORE_PRE] = grey  # the control's current before the step (flyvis' grey start differs slightly)
        conds.append(f"chain {k}")
        cur.append(d1.held(own, grey))
    x = np.repeat(np.stack(cur, axis=1), trials, axis=1)
    return conds, x


def run_network(w: Any, x: np.ndarray, trials: int, labels: np.ndarray, vpn_idx: np.ndarray) -> tuple:
    """Counts (2 groups, rows, ms) over the recording and the engine wall time (s)."""
    n_rec = len(x) * round(FRAME_MS / DT_MS)
    n_warm = round(WARMUP_MS / DT_MS)
    t0 = time.perf_counter()
    eng = driven_engine(w, GAIN_MV, "poisson", DRIVE_HZ, np.ones(w.shape[0], bool),
                        dt_ms=DT_MS, n_steps=n_warm + n_rec, seed=SEED, batch=x.shape[1])  # fmt: skip
    eng.v.copy_(eng.v[:trials].repeat(x.shape[1] // trials, 1))  # trial i: the same state in every condition
    d1.run_core(eng, x, torch.as_tensor(vpn_idx), torch.full((x.shape[1], 1), G_FE), n_warm)
    wall = time.perf_counter() - t0
    c = binned(eng.spike_events(), labels, 2, x.shape[1], eng.step_count - n_rec, n_rec)
    mean_rate = float(eng.spike_counts().mean() / (eng.recorded_ms / 1000.0))
    return c, wall, mean_rate


def core_latencies(c: np.ndarray, conds: list[str], trials: int, sizes: tuple[int, int]) -> dict[str, Any]:
    """Per condition and pool: the trial-mean of the rate minus the same trial's control rate (Hz, smoothed;
    zero before the step, since a trial's rows share the initial state and the Poisson events), its
    half_rise, the 5th and 95th percentiles of the latency over ``N_BOOT`` resamples of the trials (with
    replacement), and the latency of the unpaired trial-mean rate for comparison."""
    t = np.arange(c.shape[2]) + 0.5
    onset = CORE_PRE * FRAME_MS
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, trials, (N_BOOT, trials))
    out: dict[str, Any] = {}

    def latency(rows: np.ndarray, g: int) -> dict[str, Any]:
        y = boxcar(rows.mean(axis=0) / sizes[g] * 1000.0 / DT_MS, SMOOTH_MS)
        r = half_rise(t, y, onset, final_ms=CORE_FINAL_MS, base_ms=CORE_BASE_MS, hold_ms=HOLD_MS)
        return r | {"curve": y}

    i0 = conds.index("control")
    for i, cond in enumerate(conds):
        if i == i0:
            continue
        for g, name in enumerate(("DN pool", "VPN pool")):
            raw = c[g, i * trials : (i + 1) * trials]
            rows = raw - c[g, i0 * trials : (i0 + 1) * trials]
            r = latency(rows, g)
            r["unpaired_latency_ms"] = latency(raw, g)["latency_ms"]
            bl = [latency(rows[b], g)["latency_ms"] for b in boot]
            ok = [x for x in bl if x is not None]
            r["boot_p5_p95_ms"] = [float(np.percentile(ok, 5)), float(np.percentile(ok, 95))] if ok else None
            r["boot_undefined"] = len(bl) - len(ok)
            out[f"{cond} | {name}"] = r
    return out


def core_steps(m: im.InputMap, op: im.VpnCurrentOperator, fe_out: dict[str, Any], trials: int) -> tuple:
    """Per network: the stepped core rows run and their latencies; the curves; the core load time (s)."""
    from flybrain.connectome.malecns import load_malecns

    t0 = time.perf_counter()
    core = core_neurons(load_malecns(variant="all"))
    load_s = time.perf_counter() - t0
    ids = pd.Index(core["neuron_id"])
    vpn_idx = ids.get_indexer(op.vpn_ids)
    dn_idx = ids.get_indexer(m.table("dn_pool")["neuron_id"])
    dn_idx = dn_idx[dn_idx >= 0]
    labels = np.full(len(core), -1)
    labels[dn_idx], labels[vpn_idx] = 0, 1
    log(f"core {len(core):,} neurons; DN pool {len(dn_idx)} in the core, VPNs {len(vpn_idx)}; {load_s:.0f} s")

    conds, x = core_rows(fe_out, trials)
    results: dict[str, Any] = {}
    curves: dict[str, np.ndarray] = {}
    for net, path in NETWORKS.items():
        t0 = time.perf_counter()
        w, _ = instance_weights(REPO_ROOT / path, core)
        build_s = time.perf_counter() - t0
        c, wall, rate = run_network(w, x, trials, labels, vpn_idx)
        del w
        lat = core_latencies(c, conds, trials, (len(dn_idx), len(vpn_idx)))
        model_s = (WARMUP_MS + len(x) * FRAME_MS) / 1000.0
        results[net] = {"weights_s": build_s, "engine_s": wall, "rows": x.shape[1],
                        "engine_s_per_row_model_s": wall / x.shape[1] / model_s,
                        "core_mean_rate_hz": rate, **lat}  # fmt: skip
        for k, r in lat.items():
            curves[f"{net}|{k}"] = r["curve"]
            log(f"{net} {k}: {r['latency_ms']} ms, final {r['final_change']:+.3f} Hz, snr {r['snr']:.1f}")
        log(f"{net}: weights {build_s:.0f} s, engine {wall:.0f} s for {x.shape[1]} rows; core {rate:.2f} Hz")
    return results, curves, load_s


# -- figure -------------------------------------------------------------------------------------------------


def fig_steps(fe_out: dict[str, Any], core: dict[str, dict[str, Any]], *, theme: str = "light") -> Any:
    """Normalised pooled step responses: front end (VPN currents) and the DN pool per network."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 11.0, 4.4)
        axs = fig.subplots(1, 2)
        on = fe_out["onset_ms"]
        for i, (k, r) in enumerate(fe_out["per_step"].items()):
            y = r["pooled"][FE_PRE - 1 :] / r["final_change"]
            axs[0].plot(fe_out["t_ms"][FE_PRE - 1 :] - on, y, color=p.series[i], marker=MARKERS[i],
                        label=f"{k} step: L_fe {r['latency_ms']:.1f} ms")  # fmt: skip
        axs[0].set_xlim(-5, 300)
        axs[0].set_title("Front end: mean |I_k - I_k(onset)| over VPNs\n(20 ms flyvis step; end of frame)",
                         fontsize=9)  # fmt: skip
        onset = CORE_PRE * FRAME_MS
        for i, (net, res) in enumerate(core.items()):
            r = res["core bright | DN pool"]
            y = (r["curve"] - r["baseline"]) / r["final_change"]
            lat = "n/a" if r["latency_ms"] is None else f"{r['latency_ms']:.1f} ms"
            axs[1].plot(np.arange(len(y)) + 0.5 - onset, y, color=p.series[i], lw=1.4,
                        label=f"{net}: L_core {lat}, SNR {r['snr']:.1f}")  # fmt: skip
        axs[1].set_xlim(-100, 300)
        axs[1].set_title("Core: DN pool rate minus paired control, step in the VPN current (bright)\n"
                         f"1 ms bins, {SMOOTH_MS} ms centred boxcar", fontsize=9)  # fmt: skip
        for ax in axs:
            ax.axhline(0.5, color=p.ink, lw=0.8, ls=(0, (5, 3)))
            ax.axvline(0.0, color=p.baseline, lw=0.8)
            ax.set_xlabel("time from the step (ms, model time)")
            ax.set_ylabel("change / final change")
            ax.legend(fontsize=7, frameon=False, loc="lower right")
        fig.suptitle(f"E1 time scaling, step responses: {SMOKE}\n" + "\n".join(textwrap.wrap(
            f"stand-ins: {STAND_INS}", 150)), fontsize=8, color=p.ink)  # fmt: skip
    return fig


# -- main ---------------------------------------------------------------------------------------------------


def strip(x: Any) -> Any:
    """Results without arrays, for YAML."""
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not isinstance(v, np.ndarray)}
    return x


def summarise(fe_out: dict[str, Any], results: dict[str, Any]) -> dict[str, Any]:
    """L_fe per step; per network the DN pool L_core, the VPN pool and chain latencies; their medians."""

    def pick(key: str) -> dict[str, Any]:
        v = {n: results[n][key]["latency_ms"] for n in results}
        return {"per_network": v, "median": median_or_none(list(v.values()))}

    l_fe = {k: r["latency_ms"] for k, r in fe_out["per_step"].items()}
    return {
        "L_fe_ms": {"per_step": l_fe, "median": median_or_none(list(l_fe.values()))},
        "L_core_ms": {f"{s} | DN pool": pick(f"core {s} | DN pool") for s in STEPS},
        "core_vpn_pool_ms": {s: pick(f"core {s} | VPN pool") for s in STEPS},
        "chain_dn_pool_ms": {s: pick(f"chain {s} | DN pool") for s in STEPS},
    }


def log_mlflow(card: Any, run: str, summary: dict[str, Any], out: Path, figures: list[Path]) -> None:
    """The run in MLflow experiment MLFLOW_EXPERIMENT: medians as metrics, results, run card and figures."""
    from flybrain.provenance.run_card import mlflow_run

    tags = {**card.tags(), "smoke": "true", "s_applied": "false"}
    client, run_id = mlflow_run(MLFLOW_EXPERIMENT, run, tags)
    metrics = {"L_fe_median_ms": summary["L_fe_ms"]["median"]}
    metrics |= {f"L_core_median_ms.{k}": v["median"] for k, v in summary["L_core_ms"].items()}
    for k, v in metrics.items():
        if v is not None:
            client.log_metric(run_id, k.replace("|", "").replace(" ", "_"), float(v))
    for f in (out / "results.yaml", out / "run_card.yaml"):
        client.log_artifact(run_id, str(f))
    log_figures(figures, run_id, client=client)
    client.set_terminated(run_id, status="FINISHED")
    log(f"MLflow run {run_id}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--scratch", type=Path, help="probe: outputs under this directory, no MLflow")
    args = ap.parse_args()
    if torch.cuda.is_available():
        raise SystemExit("CPU only: run with CUDA_VISIBLE_DEVICES= (or polite_run -g none)")
    log(f"torch threads {torch.get_num_threads()}")
    cfg = {"run_id": "e1-time-scaling-steps", "paper": "A", "experiment": "E1", "status": SMOKE,
           "stand_ins": STAND_INS, "input_map": INPUT_MAP, "gain_mv": GAIN_MV, "drive": "poisson",
           "drive_hz": DRIVE_HZ, "g_fe": G_FE, "dt_ms": DT_MS, "trials": args.trials,
           "networks": NETWORKS, "ladder_floor": LADDER_FLOOR,
           "steps": STEPS, "supersample": SUPERSAMPLE, "fe_frames": [FE_PRE, FE_STEP],
           "core_frames": [CORE_PRE, CORE_STEP], "warmup_ms": WARMUP_MS, "core_base_ms": CORE_BASE_MS,
           "fe_final_ms": FE_FINAL_MS, "core_final_ms": CORE_FINAL_MS, "smooth_ms": SMOOTH_MS,
           "hold_ms": HOLD_MS, "units": "off"}  # fmt: skip
    card = plain_run_card(cfg, engine="torch_csr (CPU)", task="E1 time scaling: L_fe and L_core", seed=SEED,
                          dt=DT_MS)  # fmt: skip
    h = hashlib.sha256(
        canonical_json({"cfg": cfg, "git": [card.provenance.git_sha, card.provenance.git_dirty]}).encode()
    ).hexdigest()[:16]
    run = f"e1-time-scaling-steps-{h}"
    out = (args.scratch / "derived" if args.scratch else DERIVED) / h
    out.mkdir(parents=True, exist_ok=False)
    card.write(out / "run_card.yaml")

    m = im.load(
        REPO_ROOT / INPUT_MAP, expect_anatomy=INPUT_MAP_ANATOMY, expect_calibration=INPUT_MAP_CALIBRATION
    )
    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd

    fe = FlyvisFrontEnd.load("cpu")
    op = im.VpnCurrentOperator.from_map(m, fe.cell_types)
    fe_out = front_end_steps(m, fe, op)
    for k, r in fe_out["per_step"].items():
        log(f"L_fe {k}: {r['latency_ms']} ms (peak {r['peak_ms']:.0f} ms, x{r['peak_over_final']:.2f})")
    log(f"front end wall: {fe_out['wall_s']}")

    results, curves, load_s = core_steps(m, op, fe_out, args.trials)

    summary = summarise(fe_out, results)
    fe_doc = strip({k: v for k, v in fe_out.items() if k != "cur"})
    doc = {"run": run, "status": SMOKE, "stand_ins": STAND_INS, "time_scaling": "model time, s = 1",
           "config": cfg, "summary": summary, "front_end": fe_doc,
           "core_load_s": load_s, "networks": strip(results)}  # fmt: skip
    doc = yaml.safe_load(yaml.safe_dump(doc, sort_keys=False))  # plain floats
    (out / "results.yaml").write_text(yaml.safe_dump(doc, sort_keys=False, width=110), encoding="utf-8")
    np.savez_compressed(out / "curves.npz", **curves,
                        **{f"fe|{k}": r["pooled"] for k, r in fe_out["per_step"].items()})  # fmt: skip
    log(yaml.safe_dump(summary, sort_keys=False))
    root = args.scratch / "figures" if args.scratch else None
    paths = save_themed(fig_steps, fe_out, results, experiment=FIG_EXPERIMENT, run=run, name="step_responses",
                        root=root)  # fmt: skip
    log(f"figures {paths}")
    log(f"done: {out / 'results.yaml'}")
    if not args.scratch:
        log_mlflow(card, run, summary, out, paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
