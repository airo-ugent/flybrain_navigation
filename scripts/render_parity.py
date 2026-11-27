"""Render parity check of docs/06 3.2: do the column outputs stay the same at another render setting?

Project environment, CPU (no Isaac). Compares re-renders of nominal twin episodes (other samples per pixel,
other resolution) with the reference renders on the eye lattice and through the pinned flyvis member:

- **columns**: the four fisheyes sampled with the frozen map's W (240 x 150); a 480 x 300 render with W
  built at that resolution by the sampler's own builder (into ``--scratch``, never under data/: W derives
  from the eye map) and, as a second reading, area-downsampled into the frozen W;
- **flyvis**: the columns after the luminance stage of flybrain/openloop/cache.py through the member,
  every cell type, minus its grey response;
- per episode: relative RMS difference ||x - ref|| / ||ref|| over covered columns and frames, the same
  over the reference's temporal standard deviation (stricter), and the per-column (per type and column)
  Pearson correlation over time. Criterion [stand-in]: relative RMS < 0.05 and median correlation > 0.99
  in every episode, the RMS taken against the temporal SD for columns (their mean luminance would
  otherwise fill the denominator) and against the grey-subtracted response for flyvis;
- ``--gratings``: D1 gate (a) (eye-map directions, eye R; scripts/run_d1_stimuli.py --through-sampler) at
  240 x 150 with the frozen W and at 480 x 300: T4/T5 DSI and the drifting-grating voltage difference.
  The fisheye renderer there is noise free, so samples per pixel have no grating counterpart;
- ``--still``: the frame-to-frame change of still-robot batches (sim/tasks/t1_batch.py --still) per
  samples per pixel, number of environments and people phase, split by a person in the camera's image.

Pairing as the pilot's (flybrain/openloop/blocks.py): room and people seeds, poses within 1 mm.

    scripts/polite_run.sh -c 8 -m 48G -- uv run --frozen --extra frontend python -I \\
        scripts/render_parity.py --scratch DIR --ref data/derived/twin_batches/<run> \\
        --compare 16spp=<dir> 480x300=<dir> --gratings --still <dirs>

Output data/derived/render_parity/<hash>/ (results.yaml, manifest.yaml, run_card.yaml), figures
data/figures/wp2-twin/<run>/, MLflow experiment WP2-twin.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import yaml

from flybrain.config import canonical_json
from flybrain.connectome.sources import sha256_file
from flybrain.frontend.eye_sampler import EYES, base_cameras, eye_tangent_frame
from flybrain.frontend.eye_sampler.sampler import SamplerMatrix, build_sampler
from flybrain.frontend.flyvis_wrapper.lattice import LATTICE
from flybrain.frontend.flyvis_wrapper.stimuli import GREY
from flybrain.frontend.stimuli import (
    D1StimulusConfig,
    EyePath,
    ThroughSamplerConfig,
    build_set,
    grating_dsi,
    orientation_of,
    path_summary,
    render_quadratures,
    run_frontend,
    world_stimulus,
)
from flybrain.interfaces import input_map as im
from flybrain.openloop import cache
from flybrain.openloop.blocks import SEEDS, partner
from flybrain.provenance.run_card import REPO_ROOT, log, mlflow_run, plain_run_card

MAP = REPO_ROOT / "data" / "derived" / "input_map" / "68d9cf1e77830221"
DERIVED = REPO_ROOT / "data" / "derived" / "render_parity"
SAMPLER_CONFIG = REPO_ROOT / "experiments" / "D1_gates" / "through_sampler.yaml"
EXPERIMENT = "WP2-twin"
REL_RMS_MAX, CORR_MIN = 0.05, 0.99  # [stand-in] "the column outputs stay the same"
COLUMN_RMS = "rel_rms_over_sd"  # columns carry the mean luminance; flyvis responses are grey-subtracted
T4T5 = ("T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d")
STAND_INS = (
    "stand-ins: criterion rel. RMS < 0.05 (columns over the temporal SD) and median r > 0.99; "
    "all-visible body masks; placeholder field set; zero arm pose; walking speeds 0.8 to 1.5 m/s; "
    "Rec. 709 luminance"
)


def streams(d: Path) -> dict:
    with np.load(d / "streams.npz") as z:
        return {k: z[k] for k in ("odom_pose", *SEEDS) if k in z}


def sampler_for(shape: tuple[int, int], frozen: SamplerMatrix, dirs, scratch: Path) -> SamplerMatrix:
    """The frozen W at its own size; else W at ``shape`` from the same calibration, directions and
    parameters, built once into ``scratch``."""
    if tuple(shape) == frozen.image_shape:
        return frozen
    target = scratch / f"W-{shape[1]}x{shape[0]}"
    if (target / "W.json").exists():
        return SamplerMatrix.load(target)
    sm = build_sampler(base_cameras(8 * frozen.image_shape[0] // shape[0]), dirs, frozen.params)
    sm.save(target)
    return sm


def compare(x: np.ndarray, ref: np.ndarray, rms: str = "rel_rms") -> dict:
    """x, ref (T, F): relative RMS, RMS over the reference's temporal SD, per-feature correlation; features
    that are not finite (flyvis pads types with fewer columns with NaN) are left out. ``same``: the
    criterion on the ``rms`` measure and the median correlation."""
    keep = np.isfinite(ref).all(0) & np.isfinite(x).all(0)
    x, ref = x[:, keep], ref[:, keep]
    d2 = float(np.mean((x - ref) ** 2))
    sd = ref.std(axis=0)
    xc, rc = x - x.mean(axis=0), ref - ref.mean(axis=0)
    ok = sd > 1e-6 * sd.max()
    r = (xc[:, ok] * rc[:, ok]).sum(0) / np.sqrt((xc[:, ok] ** 2).sum(0) * (rc[:, ok] ** 2).sum(0) + 1e-30)
    out = {
        "rel_rms": np.sqrt(d2 / np.mean(ref**2)),
        "rel_rms_over_sd": np.sqrt(d2 / np.mean(sd**2)),
        "corr_median": np.median(r),
        "corr_p05": np.percentile(r, 5),
        "share_corr_over_bar": np.mean(r > CORR_MIN),
    }
    out = {k: float(v) for k, v in out.items()}
    out["same"] = out[rms] < REL_RMS_MAX and out["corr_median"] > CORR_MIN
    return out


def features(x: np.ndarray, covered: np.ndarray) -> np.ndarray:
    """(T, eyes, ..., 721) -> (T, F) on the covered columns."""
    return np.concatenate([x[:, e][..., covered[e]].reshape(len(x), -1) for e in range(len(covered))], 1)


def responses(fe, grey: np.ndarray, covered: np.ndarray, ep: Path, sm: SamplerMatrix) -> tuple:
    """An episode's columns (T, eyes, 721) through ``sm`` and its flyvis responses minus the grey response
    (T, eyes, types, 721)."""
    cols = cache.sample_episode(ep, sm).astype(np.float32)
    dt = float(np.diff(np.load(ep / "streams.npz")["t"][:2])[0])
    x = cache.adapt(cols, covered, dt).astype(np.float32)
    act = fe.run(np.transpose(x, (1, 0, 2))).data - grey[:, None]  # (eyes, T, types, 721)
    return cols, np.transpose(act, (1, 0, 2, 3))


def episodes(refs: list[Path], cmp_dirs: dict[str, Path], n: int, frozen, dirs, scratch, fe) -> tuple:
    """Per compared setting and episode: column and flyvis parity against the reference; example traces;
    the reference episodes' file hashes."""
    grey = fe.run(np.full((2, 1, LATTICE.n_columns), GREY, np.float32)).data[:, 0]  # (eyes, types, 721)
    t45 = [fe.cell_types.index(t) for t in T4T5]
    cov = frozen.covered
    ref_eps = [r / e for r in refs for e in yaml.safe_load((r / "batch.yaml").read_text())["episodes"]]
    ref_z = [streams(d) for d in ref_eps]
    res: dict = {}
    ref_files: dict = {}
    trace: dict = {}
    pairs = {k: [] for k in cmp_dirs}
    for k, b in cmp_dirs.items():
        for name in yaml.safe_load((b / "batch.yaml").read_text())["episodes"][:n]:
            z = streams(b / name)
            i = partner(z, ref_z)
            pairs[k].append((i, b / name, float(np.abs(z["odom_pose"] - ref_z[i]["odom_pose"]).max())))
    for i in sorted({i for p in pairs.values() for i, *_ in p}):
        t0 = time.perf_counter()
        cols0, act0 = responses(fe, grey, cov, ref_eps[i], frozen)
        ref_files[ref_eps[i].name] = cache.episode_files(ref_eps[i])
        c0, a0, t0_45 = features(cols0, cov), features(act0, cov), features(act0[:, :, t45], cov)
        e_r = EYES.index("R")
        c_r = int(np.argmax(np.where(cov[e_r], cols0[:, e_r].std(0), -1.0)))  # most varying covered column
        trace.setdefault(ref_eps[i].name, {"reference": cols0[:, e_r, c_r]})
        for k, p in pairs.items():
            for j, ep, perr in p:
                if j != i:
                    continue
                shape = np.load(ep / "cam_C01.npz")["images"].shape[1:3]
                variants = {"": sampler_for(shape, frozen, dirs, scratch)}
                if tuple(shape) != frozen.image_shape:
                    variants["/downsampled_into_frozen_W"] = frozen
                for tag, sm in variants.items():
                    cols, act = responses(fe, grey, cov, ep, sm)
                    res.setdefault(k + tag, {})[ref_eps[i].name] = {
                        "episode": ep.name, "files": cache.episode_files(ep), "pose_max_abs_diff": perr,
                        "columns": compare(features(cols, cov), c0, COLUMN_RMS),
                        "flyvis_all_types": compare(features(act, cov), a0),
                        "flyvis_T4_T5": compare(features(act[:, :, t45], cov), t0_45),
                    }  # fmt: skip
                    trace[ref_eps[i].name][k + tag] = cols[:, e_r, c_r]
        log(f"episode {ref_eps[i].name}: {time.perf_counter() - t0:.0f} s")
    return res, trace, ref_files


def gratings(m, fe, w480: SamplerMatrix) -> dict:
    """Gate (a) on the eye-map directions, eye R, at 240 x 150 (frozen W) and 480 x 300."""
    scfg = ThroughSamplerConfig.from_yaml(SAMPLER_CONFIG)
    cfg = D1StimulusConfig.from_yaml(REPO_ROOT / scfg.stimuli_config)
    lat = {n: s for n, s in build_set(cfg).items() if s.params["gate"] == "a"}
    keep = cfg.readouts.direction_selective
    dirs, e, c = m.directions(), EYES.index("R"), LATTICE.central_index
    frame = eye_tangent_frame(dirs.dirs[e, c], "R")
    out, volts = {}, {}
    for label, sm, factor in (("240x150", m.sampler(), 8), ("480x300", w480, 4)):
        p = EyePath("eyemap", "R", dirs, frame, sm, base_cameras(factor), scfg.supersample)
        render_quadratures(p, cfg, sorted({orientation_of(s) for s in lat.values()}))
        stims = {n: world_stimulus(s, p) for n, s in lat.items()}
        volts[label] = run_frontend(fe, stims, keep, [])
        summ = path_summary(grating_dsi(cfg, stims, volts[label], fe.dt), cfg, stims, volts[label], fe.dt)
        out[label] = {k: summ[k] for k in ("median_speed_averaged_dsi", "speed_averaged_dsi")}
    drifting = [n for n in lat if lat[n].params["kind"] == "sine_grating"]
    cov = m.sampler().covered[e] & w480.covered[e]

    def stack(label):  # (frames, F): every drifting grating's T4/T5 voltages minus the grey lead-in
        v = [volts[label][n][:, :, cov] - volts[label][n][:, :1, cov] for n in drifting]
        return np.concatenate([np.moveaxis(x, 1, 0).reshape(x.shape[1], -1) for x in v])

    out["drifting_grating_T4_T5"] = compare(stack("480x300"), stack("240x150"))
    out["dsi_ratio_480_over_240"] = (
        out["480x300"]["median_speed_averaged_dsi"] / out["240x150"]["median_speed_averaged_dsi"]
    )
    out["stimuli"] = len(drifting)
    return out


def still(dirs: list[Path]) -> list[dict]:
    """Frame-to-frame change per still batch and people phase; split by a person in the camera's image."""
    rows = []
    for d in dirs:
        b = yaml.safe_load((d / "batch.yaml").read_text())
        z = np.load(d / "still.npz")
        for ph, name in enumerate(z["phases"]):
            ch, iv = z["change"][ph], z["inview"][ph]
            rows.append({
                "batch": d.name, "spp": b["parameters"]["samples_per_pixel"],
                "envs": b["parameters"]["num_envs"], "phase": str(name), "change_grey": float(ch.mean()),
                "change_person_in_image": float(ch[iv].mean()) if iv.any() else None,
                "change_no_person_in_image": float(ch[~iv].mean()) if (~iv).any() else None,
                "share_person_in_image": float(iv.mean()),
                "change_env_range": [float(ch.mean((1, 2)).min()), float(ch.mean((1, 2)).max())],
            })  # fmt: skip
    return rows


# -- figures -------------------------------------------------------------------------------------------------


def fig_parity(res: dict, ref_label: str, *, theme: str):
    """Relative RMS and median correlation per setting and episode, columns and flyvis; criterion lines."""
    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import MARKERS, palette, theme_context

    p = palette(theme)
    labels = [k for k in res if res[k]]
    with theme_context(theme):
        fig = new_figure(theme, 9.0, 5.4)
        axes = fig.subplots(2, 2)
        for r, what in enumerate(("columns", "flyvis_all_types")):
            rms = COLUMN_RMS if what == "columns" else "rel_rms"
            for c, (key, bar) in enumerate(((rms, REL_RMS_MAX), ("corr_median", CORR_MIN))):
                ax = axes[r, c]
                for j, k in enumerate(labels):
                    ys = [v[what][key] for v in res[k].values()]
                    ax.plot(
                        np.full(len(ys), j), ys, MARKERS[j % len(MARKERS)], color=p.series[j], ms=8, ls=""
                    )
                ax.axhline(bar, color=p.ink, lw=0.8, ls="--")
                ax.set_xticks(range(len(labels)), [k.replace("/", "\n") for k in labels], fontsize=7)
                ax.set_ylabel(f"{what.replace('_', ' ')}: {key.replace('_', ' ')}", fontsize=8)
        title = f"Render parity against {ref_label}, per episode (dashed: criterion). {STAND_INS}"
        fig.suptitle("\n".join(textwrap.wrap(title, 130)), color=p.ink, fontsize=8)
    return fig


def fig_trace(trace: dict, *, theme: str):
    """The most varying covered column of eye R over an episode: reference and each setting."""
    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import palette, theme_context

    p = palette(theme)
    name, tr = next(iter(trace.items()))
    with theme_context(theme):
        fig = new_figure(theme, 9.0, 3.2)
        ax = fig.subplots()
        t = np.arange(len(tr["reference"])) * 0.02
        for j, (k, y) in enumerate(tr.items()):
            ax.plot(t, y, color=p.series[j], lw=2 if j == 0 else 1, label=k)
        ax.set_xlabel("t (s)")
        ax.set_ylabel("column luminance (linear)")
        ax.legend(frameon=False, fontsize=7)
        ax.set_title(f"{name}: covered column of eye R with the highest temporal SD in the reference",
                     fontsize=8, color=p.ink)  # fmt: skip
    return fig


def fig_still(rows: list[dict], *, theme: str):
    """Frame-to-frame change on a still robot against the number of environments, per spp and phase."""
    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import MARKERS, palette, theme_context

    p = palette(theme)
    spps = sorted({r["spp"] for r in rows if sum(q["spp"] == r["spp"] for q in rows) > 3})  # several N
    phases = ("parked", "frozen", "walking")
    with theme_context(theme):
        fig = new_figure(theme, 4.5 * len(spps), 3.4)
        axes = np.atleast_1d(fig.subplots(1, len(spps), sharey=True))
        for ax, spp in zip(axes, spps, strict=True):
            for j, ph in enumerate(phases):
                rs = sorted(
                    (r for r in rows if r["spp"] == spp and r["phase"] == ph), key=lambda r: r["envs"]
                )
                ax.plot([r["envs"] for r in rs], [r["change_grey"] for r in rs], marker=MARKERS[j],
                        color=p.series[j], label=f"people {ph}")  # fmt: skip
            ax.set_xscale("log", base=2)
            ax.set_xlabel("environments")
            ax.set_title(f"{spp} samples per pixel", fontsize=8, color=p.ink)
        axes[0].set_ylabel("mean |frame change| (grey levels)")
        axes[0].legend(frameon=False, fontsize=7)
        fig.suptitle("Still robot: frame-to-frame change (render noise; walking adds motion)", fontsize=9,
                     color=p.ink)  # fmt: skip
    return fig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", nargs="+", type=Path, required=True, help="reference batches (240 x 150)")
    ap.add_argument("--compare", nargs="*", default=[], help="LABEL=BATCH_DIR re-renders")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--gratings", action="store_true", help="gate (a) at 240 x 150 and 480 x 300")
    ap.add_argument("--still", nargs="*", type=Path, default=[], help="still batches")
    ap.add_argument("--scratch", type=Path, required=True, help="where W at other resolutions is built")
    args = ap.parse_args(argv)
    t_start = time.perf_counter()
    cmp_dirs = {k: Path(v) for k, v in (s.split("=", 1) for s in args.compare)}
    m = im.load(MAP)
    frozen, dirs = m.sampler(), m.directions()
    rebuilt = build_sampler(base_cameras(), dirs, frozen.params).sha256() == frozen.sha256()
    log(f"sampler builder reproduces the frozen W: {rebuilt}")
    w480 = sampler_for((300, 480), frozen, dirs, args.scratch)
    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd

    fe = FlyvisFrontEnd.load()
    files = {str(d / "batch.yaml"): sha256_file(d / "batch.yaml") for d in (*args.ref, *cmp_dirs.values())}
    files |= {str(d / "still.npz"): sha256_file(d / "still.npz") for d in args.still}
    crit = {"rel_rms_max": REL_RMS_MAX, "corr_median_min": CORR_MIN, "columns_rms": COLUMN_RMS}
    sources = {"input_map": m.hashes(), "W_480x300_sha256": w480.sha256(), "flyvis": fe.provenance(),
               "files": files, "compare": {k: str(v) for k, v in cmp_dirs.items()},
               "ref": [str(r) for r in args.ref], "episodes": args.episodes,
               "gratings": args.gratings, "criterion": crit}  # fmt: skip
    h = hashlib.sha256(canonical_json(sources).encode()).hexdigest()[:16]
    run, out = f"render-parity-{h}", DERIVED / h
    out.mkdir(parents=True, exist_ok=True)
    config = {"run_id": run, "paper": "A", "experiment": EXPERIMENT, "sources": sources, "criterion": crit,
              "stand_ins": STAND_INS}  # fmt: skip
    card = plain_run_card(config, engine="flyvis-cpu", task="render-parity", dt=fe.dt * 1000)
    card.write(out / "run_card.yaml")
    client, run_id = mlflow_run(EXPERIMENT, run, card.tags())
    res: dict = {"run": run, "mlflow_run_id": run_id, "stand_ins": STAND_INS, "criterion": crit,
                 "builder_reproduces_frozen_W": rebuilt}  # fmt: skip
    paths = []
    from flybrain.viz.figures import log_figures, save_themed

    if cmp_dirs:
        res["episodes"], trace, res["reference_files"] = episodes(
            args.ref, cmp_dirs, args.episodes, frozen, dirs, args.scratch, fe
        )
        res["same"] = {k: all(v[w]["same"] for v in r.values() for w in ("columns", "flyvis_all_types"))
                       for k, r in res["episodes"].items()}  # fmt: skip
        rp = yaml.safe_load((args.ref[0] / "batch.yaml").read_text())["parameters"]
        res["reference"] = (
            f"{rp['samples_per_pixel']} spp, {rp['num_envs']} environment(s) per batch, 240 x 150"
        )
        paths += save_themed(
            fig_parity, res["episodes"], res["reference"], experiment="wp2-twin", run=run, name="parity"
        )
        paths += save_themed(fig_trace, trace, experiment="wp2-twin", run=run, name="column_trace")
        for k, r in res["episodes"].items():
            for ep, v in r.items():
                for w in ("columns", "flyvis_all_types", "flyvis_T4_T5"):
                    for q in ("rel_rms", "rel_rms_over_sd", "corr_median"):
                        client.log_metric(run_id, f"{k}.{ep[-3:]}.{w}.{q}", v[w][q])
    if args.gratings:
        res["gate_a"] = gratings(m, fe, w480)
        client.log_metric(run_id, "gate_a.dsi_ratio_480_over_240", res["gate_a"]["dsi_ratio_480_over_240"])
    if args.still:
        res["still"] = still(args.still)
        paths += save_themed(fig_still, res["still"], experiment="wp2-twin", run=run, name="still_noise")
    res["wall_s"] = round(time.perf_counter() - t_start, 1)
    (out / "results.yaml").write_text(yaml.safe_dump(res, sort_keys=False), encoding="utf-8")
    git = {"git_sha": card.provenance.git_sha, "git_dirty": card.provenance.git_dirty}
    manifest = {"sources": sources, "git": git,
                "outputs": {f: sha256_file(out / f) for f in ("results.yaml", "run_card.yaml")}}  # fmt: skip
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    for f in ("results.yaml", "manifest.yaml", "run_card.yaml"):
        client.log_artifact(run_id, str(out / f))
    log_figures(paths, run_id, client=client)
    client.set_terminated(run_id, status="FINISHED")
    log(f"{run}: {out}; MLflow {run_id}; {res['wall_s']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
