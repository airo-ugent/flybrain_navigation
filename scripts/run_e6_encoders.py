"""E6 encoders: injection sets, REr draws, the H2 floor per set, RE1 and RE2 on the 16-room batch (docs/05 3).

    export PATH=$HOME/.local/bin:$PATH
    scripts/polite_run.sh -c 6 -m 48G -t e6-encoders -- uv run --frozen --extra frontend python -I \\
        scripts/run_e6_encoders.py

The encoders are flybrain/interfaces/range_encoders.py, the sets and draws
flybrain/interfaces/injection_sets.py. RE1 gains are the median grey-steady-state I_k / g_fe of LPLC2 and LC4
in the first episode's nominal cache. The RE2 set, the REr pools and the draws are not in the frozen input
map yet: their hashes go into the manifest and the run card. Output data/derived/range_encoders/<hash>/
(sets, draws, floor, signals per episode, run card, manifest), figures under data/figures/E6_encoders/,
MLflow E6-encoders. Stand-ins: STAND_INS; not a result.
"""

from __future__ import annotations

import argparse
import datetime
import math
import time

import mlflow
import numpy as np
import pandas as pd
import pyarrow.feather as feather
import yaml
from matplotlib.patches import Circle, Polygon

from flybrain.config import canonical_json, sha256_hex
from flybrain.connectome.malecns import ANNOTATIONS, DEFAULT_ROOT
from flybrain.connectome.sources import DATA_ROOT, sha256_file
from flybrain.interfaces import injection_sets as inj
from flybrain.interfaces import input_map as im
from flybrain.interfaces import range_encoders as R
from flybrain.ladder import instance, lesion
from flybrain.ladder.source import ANATOMY_SHA256, CALIBRATION_SHA256, INPUT_MAP, load_source
from flybrain.openloop.cache import episode_files
from flybrain.provenance.run_card import default_tracking_uri, log, log_run_card, plain_run_card
from flybrain.viz.figures import log_figures, new_figure, save_themed
from flybrain.viz.style import MARKERS, theme_context

# 0.1 (17739e456a60dfab) stored the names as object arrays; 0.2 (8744f094359ab8d9) took a_j over all 721
# columns per eye instead of the 673 valid ones
SCHEMA = "range-encoders/0.3"
BATCH = "20261009T083448Z"
INSTANCES = {  # pilot instances (ladder/0.3, ties_fixed): the connectome, N1 and N3c of the E3 pilot, N4s
    "connectome": "identity/abdbef8fd7035e0b",
    "N1-0": "N1/8b236d4a81471fd0",
    "N1-1": "N1/af82dc0027836858",
    "N3c-0": "N3c/8a1dad6be2ceefc7",
    "N3c-1": "N3c/6b2b2ce3aa42bd2b",
    "N4s-0": "N4s/31222d89db4be0c9",
    "N4s-1": "N4s/598c6f444cc8dab5",
    "N4s-2": "N4s/592212290af5db12",
}
STAND_INS = [
    "s = 1", "tie rule ties_fixed", "no synapse threshold", "histamine excitatory",
    "N3c as the type-level rung with its change share beside it",
    "RE1 receptive field = the neuron's whole eye (column assignment and bins are placeholders)",
    "G Gaussian peak 60 deg, SD 30 deg; theta_dot_ref 1 rad/s [verify: Ache et al. 2019]",
    "RE1 gains g_theta, g_theta_dot = median grey-steady-state current I_k / g_fe of LPLC2, LC4",
    "RE2 d_q as clearance to the footprint rectangle", "RE2 S4 (abdominal bristles) empty: no annotation",
    "REr-1 matched on DN-pool distance class and out-degree decile only (DNp01 distance infeasible)",
    "pursuit set LC10* and LoVP92",
    "Kalman filter: acceleration SD 2 m/s^2, measurement SD 0.03 m, gate 0.15 m, 3 missed frames",
    "16-room batch 20261009T083448Z as the pilot material",
]  # fmt: skip


def grey_gains(cache_dir, vpn: pd.DataFrame) -> dict[str, float]:
    """g_theta, g_theta_dot: the median grey-steady-state I_k / g_fe of LPLC2 and of LC4 in a cache."""
    doc = yaml.safe_load((cache_dir / "manifest.yaml").read_text())
    if sha256_file(cache_dir / "grey_current.npy") != doc["files"]["grey_current.npy"]:
        raise ValueError(f"{cache_dir}: grey_current.npy differs from its manifest")
    grey = np.load(cache_dir / "grey_current.npy")
    ids = np.sort(vpn["neuron_id"].to_numpy(np.int64))
    types = vpn.set_index("neuron_id").loc[ids, "type"].to_numpy()
    return {c: float(np.median(grey[types == t])) for t, c in (("LPLC2", "size"), ("LC4", "speed"))}


def sets_and_draws(src, m, seed: int) -> tuple[dict, pd.DataFrame, dict]:
    """RE1 and RE2 targets, the REr-1 and REr-2 draws and their distance distributions."""
    cols = ["bodyId", "type", "class", "subclass", "entryNerve", "rootSide"]
    ann = feather.read_table(DEFAULT_ROOT / ANNOTATIONS, columns=cols).to_pandas().drop_duplicates("bodyId")
    sets = {"RE1": inj.re1_targets(m.table("vpn_neurons")), "RE2": inj.re2_targets(ann)}
    nb = src.neurons
    feat = inj.graph_features(src, (nb["type"] == "DNp01").to_numpy())
    taken = np.concatenate([nb.loc[nb["dn"], "neuron_id"], *(s["neuron_id"] for s in sets.values())])
    free = nb["core"] & ~nb["neuron_id"].isin(taken)
    cls = ann.set_index("bodyId")["class"].reindex(nb["neuron_id"]).to_numpy()
    side = nb.set_index("neuron_id")["side"]
    eyed = nb["side"].isin(["L", "R"])
    sensory = nb["superclass"].astype(str).str.contains("sensory") & (cls != "visual")
    pools = {
        "REr-1": nb.loc[free & nb["vpn"] & ~nb["type"].isin(inj.LOOMING + inj.PURSUIT) & eyed, "neuron_id"],
        "REr-2": nb.loc[free & ~nb["vpn"] & sensory, "neuron_id"],
    }

    def own_eye(sig, ids):  # a drawn VPN keeps its target's channel through its own eye
        return [f"{g.split('/')[0]}/{side[i]}" for g, i in zip(sig, ids, strict=True)]

    signal_of = {"REr-1": own_eye, "REr-2": lambda sig, ids: sig}
    base = {"REr-1": "RE1", "REr-2": "RE2"}
    draws = pd.concat(
        [
            inj.family(f, sets[base[f]], feat, pools[f].to_numpy(), ["dn"], signal_of[f], seed).assign(
                family=f
            )
            for f in base
        ],
        ignore_index=True,
    )
    dist = {}
    for fam, b in base.items():
        d = feat.loc[draws.loc[draws["family"] == fam, "neuron_id"]]
        t = feat.loc[sets[b]["neuron_id"]]
        dist[fam] = {
            f"{k}_class": {"targets": t[k].value_counts().sort_index().to_dict(),
                           "draws_mean": (d[k].value_counts().sort_index() / inj.DRAWS_OPEN_LOOP).to_dict()}
            for k in ("dn", "dnp01")
        }  # fmt: skip
        dist[fam]["pool"] = len(pools[fam])
    return sets, draws, dist


def stored(src, path):
    """A stored ladder instance in source neuron indices (``lesion.stored``), made from ``src``."""
    doc, e = instance.read(path)
    if doc["source_sha256"] != src.sha256():
        raise ValueError(f"{path}: generated from another source")
    return lesion.stored(src, doc, e)


def floor_table(src, sets: dict, draws: pd.DataFrame) -> pd.DataFrame:
    """Changed share of the (set x DN) effective weight per instance and injection set (RE1, RE2, each REr
    draw)."""
    named = {k: s["neuron_id"].to_numpy() for k, s in sets.items()}
    for (fam, k), d in draws.groupby(["family", "draw"]):
        named[f"{fam}:{k}"] = d["neuron_id"].to_numpy()
    union = np.unique(np.concatenate(list(named.values())))
    rows, ref = inj.set_effective_weight(src, stored(src, instance.ROOT / INSTANCES["connectome"]), union)
    out = []
    for name, rel in INSTANCES.items():
        _, eff = inj.set_effective_weight(src, stored(src, instance.ROOT / rel), union)
        for k, v in inj.shares(ref, eff, rows, named).items():
            out.append({"instance": name, "rung": name.split("-")[0], "set": k, "changed_share": v})
        re = {r["set"]: round(r["changed_share"], 3) for r in out[-len(named) :] if r["set"] in sets}
        log(f"floor {name}: {re}")
    return pd.DataFrame(out)


def snapshot_figure(z, obj, sig1, sig2, frames, note, *, theme):
    """Lidar scans, sonar echoes and tracked objects at ``frames`` (top) beside the RE1 currents and the RE2
    rates over the episode (bottom)."""
    t = z["t"]
    with theme_context(theme) as p:
        fig = new_figure(theme, 13.0, 9.0)
        grid = fig.add_gridspec(3, len(frames))
        for i, k in enumerate(frames):
            ax = fig.add_subplot(grid[0, i])
            for s, pts in enumerate(R.lidar_points(z["scan"][k], z["lidar_azimuth"], z["lidar_origin"])):
                pts = pts + R.EYE_XY
                ax.plot(*pts.T, ls="none", marker=".", ms=1.5, color=p.series[s], label=f"scanner {s + 1}")
            sp = R.sonar_points(z["sonar"][k]) + R.EYE_XY
            ax.plot(*sp.T, ls="none", marker="s", ms=4, color=p.series[2], label="sonar echo")
            for d, phi, r, d_dot in obj[k]:
                if d <= R.D_MAX_M and 2 * math.atan2(r, d) >= R.THETA_MIN:
                    c = p.series[3] if d_dot < 0 else p.muted
                    xy = R.EYE_XY + d * np.array([math.cos(phi), math.sin(phi)])
                    ax.add_patch(Circle(xy, r, fill=False, color=c, lw=0.8))
            ax.add_patch(Polygon(z["outline"], fill=False, color=p.ink))
            ax.set_xlim(-5, 5), ax.set_ylim(-5, 5), ax.set_aspect("equal")
            ax.set_title(f"t = {t[k]:.1f} s (base_link, m)", fontsize=8, color=p.ink)
        fig.axes[0].legend(frameon=False, fontsize=6, loc="lower left", markerscale=3)
        ax = fig.add_subplot(grid[1, :])
        for j, c in enumerate(sig1.columns):
            ax.plot(t, sig1[c], color=p.series[j], lw=1.2, label=c)
        for k in frames:
            ax.axvline(t[k], color=p.baseline, lw=0.8)
        ax.set_ylabel("RE1 current (I_k / g_fe)", fontsize=8)
        ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper right")
        ax = fig.add_subplot(grid[2, :], sharex=ax)
        im = ax.imshow(
            sig2.to_numpy().T,
            aspect="auto",
            cmap="viridis",
            vmin=0,
            vmax=R.RATE_MAX_HZ,
            extent=(t[0], t[-1], len(sig2.columns) - 0.5, -0.5),
            interpolation="nearest",
        )
        ax.set_yticks(range(len(sig2.columns)), sig2.columns, fontsize=6)
        ax.set_xlabel("robot time (s)")
        fig.colorbar(im, ax=ax, label="RE2 rate (Hz)")
        fig.suptitle(note, fontsize=9, color=p.ink)
    return fig


def floor_figure(floor: pd.DataFrame, note: str, *, theme: str):
    """Changed share of the (set x DN) effective weight per pilot instance: RE1, RE2 and the REr draws."""
    with theme_context(theme) as p:
        fig = new_figure(theme, 10.0, 4.5)
        ax = fig.subplots()
        names = list(dict.fromkeys(floor["instance"]))[1:]
        groups = [("RE1", "RE1"), ("RE2", "RE2"), ("REr-1:", "REr-1 draws"), ("REr-2:", "REr-2 draws")]
        for j, (pre, label) in enumerate(groups):
            x = np.arange(len(names)) + (j - 1.5) * 0.18
            sel = floor[floor["set"].str.startswith(pre) if pre.endswith(":") else floor["set"] == pre]
            g = sel.groupby("instance")["changed_share"]
            med, lo, hi = (g.quantile(q).reindex(names).to_numpy() for q in (0.5, 0.05, 0.95))
            label += " (median, 5-95%)" if pre.endswith(":") else ""
            ax.errorbar(
                x,
                med,
                yerr=[med - lo, hi - med],
                ls="none",
                marker=MARKERS[j],
                ms=6,
                color=p.series[j],
                label=label,
            )
        ax.axhline(0.30, color=p.critical, lw=0.8, ls="--", label="floor 30%")
        ax.set_xticks(range(len(names)), names, fontsize=8)
        ax.set_ylabel("changed share of (set x DN) effective weight")
        ax.legend(frameon=False, fontsize=7, loc="lower right")
        ax.set_title(note, fontsize=9, color=p.ink)
    return fig


def main(argv: list[str] | None = None) -> int:
    """Injection sets, REr draws, the H2 floor per set; RE1 and RE2 on the 16-room batch; figures; MLflow."""
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    m = im.load(INPUT_MAP, expect_anatomy=ANATOMY_SHA256, expect_calibration=CALIBRATION_SHA256)
    vpn = m.table("vpn_neurons")
    episodes = sorted((DATA_ROOT / "derived" / "twin_batches" / BATCH).glob(f"{BATCH}-e??"))
    cache0 = DATA_ROOT / "derived" / "frontend_cache" / m.map_id / episodes[0].name / "nominal"
    gains = grey_gains(cache0, vpn)
    src = load_source("ties_fixed")
    params = {k: v for k, v in vars(R).items() if k.isupper() and isinstance(v, (int, float))}
    sources = {
        "schema": SCHEMA,
        **m.hashes(),
        "ladder_source_sha256": src.sha256(),
        "instances": INSTANCES,
        "episodes": {e.name: episode_files(e)["streams.npz"] for e in episodes},
        "gains_from": {"cache": str(cache0.relative_to(DATA_ROOT)), "gains": gains},
        "params": params,
        "seed": args.seed,
    }
    run = sha256_hex(canonical_json(sources))[:16]
    out = DATA_ROOT / "derived" / "range_encoders" / run
    if out.exists():
        raise SystemExit(f"{out} exists; nothing is overwritten")
    tmp = out.with_name(f".{run}.partial")
    tmp.mkdir(parents=True)
    log(f"run {run}: gains {gains}")

    sets, draws, dist = sets_and_draws(src, m, args.seed)
    log(f"sets: RE1 {len(sets['RE1'])}, RE2 {len(sets['RE2'])}; {len(draws)} drawn rows")
    floor = floor_table(src, sets, draws)
    del src
    for k, s in sets.items():
        s.to_parquet(tmp / f"{k}.parquet", index=False)
    draws.to_parquet(tmp / "REr_draws.parquet", index=False)
    floor.to_parquet(tmp / "floor.parquet", index=False)

    dirs = m.directions()
    names, figs = [], []
    for e in episodes:
        z = dict(np.load(e / "streams.npz"))
        obj = R.objects(z)
        s1, s2 = R.re1(obj, dirs.dirs, dirs.valid, gains), R.re2(z)
        arrays = {"t": z["t"], "n_objects": np.array([len(o) for o in obj])}
        for k, sig in (("re1", s1), ("re2", s2)):
            arrays |= {k: sig.to_numpy(np.float32), f"{k}_names": np.array(sig.columns, str)}
        np.savez(tmp / f"{e.name}.npz", **arrays)
        names.append(e.name)
        if e == episodes[0]:
            sp = s1.filter(like="speed").sum(axis=1).to_numpy()
            fr = [int(np.argmax(s1.filter(like="size").sum(axis=1))), int(np.argmax(sp)), len(z["t"]) // 2]
            figs.append((z, obj, s1, s2, sorted(set(fr))))
        log(f"{e.name}: {np.mean([len(o) for o in obj]):.1f} objects per frame, RE1 max {s1.max().max():.1f}")

    floor_sum = {}
    for (rung, fam), d in floor.assign(fam=floor["set"].str.split(":").str[0]).groupby(["rung", "fam"]):
        floor_sum[f"{rung}.{fam}"] = float(d["changed_share"].median())
    hashes = {k: inj.sha256(s) for k, s in sets.items()}
    hashes |= {f: inj.draw_hashes(draws[draws["family"] == f]) for f in ("REr-1", "REr-2")}
    cfg = {"run_id": f"e6-encoders-{run}", "paper": "A", "experiment": "E6", "output": run,
           "stand_ins": STAND_INS, "sources": sources, "set_sha256": hashes}  # fmt: skip
    card = plain_run_card(
        cfg, engine="none (encoders and graph only)", task="E6 range encoders and injection sets"
    )
    card.write(tmp / "run_card.yaml")
    files = {f.name: sha256_file(f) for f in sorted(tmp.iterdir())}
    manifest = {
        "schema": SCHEMA,
        "id": run,
        "built_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "built_by": "scripts/run_e6_encoders.py",
        "stand_ins": STAND_INS,
        "sources": sources,
        "set_sizes": {k: s["signal"].value_counts().sort_index().to_dict() for k, s in sets.items()},
        "set_sha256": hashes,
        "rer_distance_classes": dist,
        "floor_median": floor_sum,
        "signals_are": "re1 (T, 4) currents (I_k / g_fe), re2 (T, 16) rates (Hz) per episode; row k: step k",
        "files": files,
    }
    (tmp / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    tmp.rename(out)

    note = "E6 encoders on the 16-room batch, stand-ins (see the manifest): not a result"
    kw = {"experiment": "E6_encoders", "run": run}
    z, obj, s1, s2, fr = figs[0]
    paths = save_themed(snapshot_figure, z, obj, s1, s2, fr, f"{names[0]}: {note}", name="signals_e00", **kw)
    paths += save_themed(
        floor_figure, floor, f"H2 floor per injection set, pilot instances: {note}", name="floor", **kw
    )
    run_id = log_run_card(card, experiment_name="E6-encoders")
    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    for k, v in floor_sum.items():
        client.log_metric(run_id, f"floor.{k}", v)
    for k, s in sets.items():
        client.log_metric(run_id, f"set_size.{k}", len(s))
    client.log_metric(run_id, "wall_s", time.perf_counter() - t0)
    log_figures(paths, run_id, client=client)
    for f in ("manifest.yaml", "floor.parquet"):
        client.log_artifact(run_id, str(out / f), artifact_path="range_encoders")
    log(f"done: {out}, MLflow {run_id} ({time.perf_counter() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
