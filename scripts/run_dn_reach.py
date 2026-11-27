"""Reach of the scene into the DN pool against graph distance from the VPNs (PI decision 63; a smoke, CPU).

    scripts/polite_run.sh -c 8 -m 48G -g none -t dn-reach -- uv run --frozen --extra frontend python -I \\
        scripts/run_dn_reach.py data/derived/openloop_pilot/<hash> [...] [--out data/derived/dn_reach]

The test docs/decisions/wp3-oppoint-grid.md set ("Reading", the CPU test) on stored open-loop pilot states, no
new core run. Every run must hold the same rooms in the same order and the same input map.
1. Per run (an operating point) and stored role: the per-DN scene share S = var(x_nom - x_ego) /
   (var x_nom + var x_ego) per room (docs/decisions/wp3-subthreshold-point.md 5a), time-weighted over rooms
   (S_bar); the strongly reached set S_bar > 0.5; its overlap between points (Jaccard, and the share of the
   smaller set inside the larger).
2. Per role, from its weight matrix (instance_weights, pre x post signed synapse counts): per DN, the shortest
   directed path from any VPN with edge cost 1 / |w| and in hops, and the summed k-synapse weight from the VPN
   set, sum over VPNs of |(W^k)[vpn, dn]| for k = 1, 2, 3 (W^3 through a dense W @ W[:, dn], never 70k x 70k);
   per point, the medians for the strongly reached DNs and the rest, the Mann-Whitney p and the AUC of the
   distance as a predictor of reach (oriented so that 1 means the reached DNs are the nearer or the heavier).
3. The connectome's DN types ranked by their mean S_bar.

Writes results.yaml, reach.npz and manifest.yaml to <out>/<sha256 prefix of the runs' results and manifests>.
Every number a smoke until the registration note is filed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from scipy.sparse.csgraph import dijkstra
from scipy.stats import mannwhitneyu

from flybrain.connectome.malecns import load_malecns
from flybrain.connectome.sources import sha256_file
from flybrain.core.operating_point import core_neurons, instance_weights
from flybrain.interfaces import input_map as im
from flybrain.provenance.run_card import REPO_ROOT, git_state, log

STRONG = 0.5  # S_bar above this: strongly reached (wp3-subthreshold-point.md)
MEASURES = {  # name: True where a larger value means nearer
    "path_inv_w": False,  # shortest directed path from any VPN, edge cost 1 / |w|
    "hops": False,  # the same in hops
    "w1": True,  # sum over VPNs of |W[vpn, dn]|
    "w2": True,  # sum over VPNs of |(W^2)[vpn, dn]|
    "w3": True,  # sum over VPNs of |(W^3)[vpn, dn]|
}
SMOKE = (
    "a smoke on stored open-loop states, not a result; "
    "every number a smoke until the registration note is filed"
)


def scene_share(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """S per column of two (T, n) traces: var(a - b) / (var a + var b), 0 where both are constant."""
    den = a.var(0) + b.var(0)
    return np.where(den > 0, (a - b).var(0) / np.where(den > 0, den, 1.0), 0.0)


def time_weighted(shares: list[np.ndarray], n_frames: list[int]) -> np.ndarray:
    """Mean of per-room shares weighted by each room's frame count."""
    w = np.asarray(n_frames, float)
    return np.asarray(shares).T @ (w / w.sum())


def overlap(a: np.ndarray, b: np.ndarray) -> dict:
    """Sizes, intersection, Jaccard and the share of the smaller set inside the larger, of two masks."""
    n_a, n_b, both = int(a.sum()), int(b.sum()), int((a & b).sum())
    union, small = n_a + n_b - both, min(n_a, n_b)
    return {"n_a": n_a, "n_b": n_b, "both": both, "jaccard": both / union if union else float("nan"),
            "nested": both / small if small else float("nan")}  # fmt: skip


def distances(w: sp.csr_matrix, vpn: np.ndarray, dn: np.ndarray) -> dict[str, np.ndarray]:
    """The MEASURES per DN from the VPN set on the pre x post weights w."""
    a = abs(w).tocsr()
    a.eliminate_zeros()
    cost = a.copy()
    cost.data = 1.0 / cost.data
    out = {
        "path_inv_w": dijkstra(cost, directed=True, indices=vpn, min_only=True)[dn],
        "hops": dijkstra(a, directed=True, indices=vpn, unweighted=True, min_only=True)[dn],
    }
    w = w.tocsr()
    to_dn = w[:, dn].toarray()  # (n, n_dn)
    from_vpn = w[vpn]
    out["w1"] = np.abs(to_dn[vpn]).sum(0)
    out["w2"] = np.abs(from_vpn @ to_dn).sum(0)
    out["w3"] = np.abs(from_vpn @ (w @ to_dn)).sum(0)
    return out


def auc(score: np.ndarray, reached: np.ndarray) -> dict:
    """AUC of score as a predictor of reached (P(reached DN scores above an unreached one), ties half) and the
    two-sided Mann-Whitney p; NaN when either group is empty."""
    x, y = score[reached], score[~reached]
    if not (len(x) and len(y)):
        return {"auc": float("nan"), "p": float("nan")}
    u = mannwhitneyu(x, y, alternative="two-sided")
    return {"auc": float(u.statistic / (len(x) * len(y))), "p": float(u.pvalue)}


def compare(d: dict[str, np.ndarray], reached: np.ndarray) -> dict:
    """Per measure: the medians of the reached DNs and the rest, and the AUC oriented to nearer = reach."""
    out = {}
    for k, larger_is_nearer in MEASURES.items():
        v = d[k]
        out[k] = {"median_reached": float(np.median(v[reached])) if reached.any() else float("nan"),
                  "median_rest": float(np.median(v[~reached])) if (~reached).any() else float("nan"),
                  **auc(v if larger_is_nearer else -v, reached)}  # fmt: skip
    return out


def point_name(cfg: dict, g_fe: float) -> str:
    """g_fe and drive of a run: off, Shiu's kick at its rate, or the sub-threshold kick fraction x rate."""
    if not cfg["drive_hz"]:
        drive = "off"
    elif cfg.get("kick_frac") is None:
        drive = f"{cfg['drive_hz']:g} Hz"
    else:
        drive = f"{cfg['kick_frac']:g} x {cfg['drive_hz']:g} Hz"
    return f"g_fe {g_fe:g}, {drive}"


def role_names(instances: list[str]) -> dict[str, str]:
    """The pilot's state names per instance path (no subject swap): connectome, or <rung>-<id6>."""
    out = {}
    for p in instances:
        doc = yaml.safe_load((REPO_ROOT / p / "manifest.yaml").read_text())
        out[p] = "connectome" if doc["rung"] == "identity" else f"{doc['rung']}-{doc['id'][:6]}"
    return out


def mean_shares(run: Path, res: dict, role: str) -> np.ndarray:
    """S_bar of a stored role over the run's rooms, nominal against ego/nominal."""
    shares, n_frames = [], []
    for b in res["blocks"]:
        with np.load(run / "states" / role / f"{b}.npz") as z:
            x = z["features"].astype(np.float64)
        s = res["streams"][b]
        shares.append(scene_share(x[s.index("nominal")], x[s.index("ego/nominal")]))
        n_frames.append(x.shape[1])
    return time_weighted(shares, n_frames)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", type=Path, nargs="+", help="openloop_pilot run directories (one per point)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data/derived/dn_reach")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()

    runs, roles, inst = {}, {}, {}
    for d in args.runs:
        d = REPO_ROOT / d  # not resolved: openloop_pilot is a symlink to the data drive
        res = yaml.safe_load((d / "results.yaml").read_text())
        man = yaml.safe_load((d / "manifest.yaml").read_text())
        cfg = yaml.safe_load((REPO_ROOT / man["config"]).read_text())
        if cfg.get("subject"):
            raise SystemExit(f"{d}: a subject swap is outside this test")
        name = point_name(cfg, res["g_fe"]["g_fe"])
        runs[name] = (d, res, cfg)
        names = role_names(cfg["instances"])
        roles[name] = [n for n in names.values() if (d / "states" / n).is_dir()]
        inst |= {n: p for p, n in names.items()}
    first = next(iter(runs.values()))
    for d, res, cfg in runs.values():
        if res["blocks"] != first[1]["blocks"] or cfg["input_map"] != first[2]["input_map"]:
            raise SystemExit(f"{d}: other rooms, room order or input map than {first[0]}")
    log(f"points: {list(runs)}; rooms {[b.split('-')[-1] for b in first[1]['blocks']]}")

    sbar = {}
    for name, (d, res, _) in runs.items():
        for role in roles[name]:
            sbar[name, role] = mean_shares(d, res, role)
            log(f"{name} {role}: S_bar > {STRONG} for {int((sbar[name, role] > STRONG).sum())} DNs "
                f"({time.perf_counter() - t0:.0f} s)")  # fmt: skip

    cfg = first[2]
    m = im.load(REPO_ROOT / cfg["input_map"], expect_anatomy=cfg["input_map_anatomy"],
                expect_calibration=cfg["input_map_calibration"])  # fmt: skip
    pool = m.table("dn_pool")
    core = core_neurons(load_malecns(variant=cfg["weights_variant"]))
    ids = pd.Index(core["neuron_id"])
    vpn = ids.get_indexer(np.sort(m.table("vpn_neurons")["neuron_id"].to_numpy(np.int64)))
    dn = ids.get_indexer(pool["neuron_id"])
    if (vpn < 0).any() or (dn < 0).any():
        raise SystemExit("VPNs or DN-pool neurons outside the core")
    dist = {}
    for role, p in inst.items():
        w, _ = instance_weights(REPO_ROOT / p, core)
        dist[role] = distances(w, vpn, dn)
        del w
        log(f"{role}: distances ({time.perf_counter() - t0:.0f} s)")

    measures = {
        "path_inv_w": "shortest directed path from any VPN, edge cost 1 / |w| (w the signed synapse count)",
        "hops": "the same in hops",
        **{f"w{k}": f"sum over VPNs of |(W^{k})[vpn, dn]|, W pre x post signed" for k in (1, 2, 3)},
    }
    results = {"status": SMOKE, "threshold_S_bar": STRONG, "n_dn": len(dn), "n_vpn": len(vpn),
               "points": {k: str(d.relative_to(REPO_ROOT)) for k, (d, _, _) in runs.items()},
               "rooms": first[1]["blocks"], "instances": inst, "measures": measures,
               "auc": "P(a strongly reached DN is nearer or heavier than one not), ties half"}  # fmt: skip
    results["reach"] = {
        f"{n} | {r}": {"n_strong": int((s > STRONG).sum()), "share_strong": float((s > STRONG).mean()),
                       "median_S_bar": float(np.median(s)), "share_S_bar_gt_0.1": float((s > 0.1).mean())}
        for (n, r), s in sbar.items()
    }  # fmt: skip
    results["overlap"] = {}
    for r in inst:
        sets = {n: sbar[n, r] > STRONG for n in runs if (n, r) in sbar}
        o = {f"{a} / {b}": overlap(sets[a], sets[b]) for a, b in combinations(sets, 2)}
        o["all points"] = {
            "in every point": int(np.logical_and.reduce(list(sets.values())).sum()),
            "in any point": int(np.logical_or.reduce(list(sets.values())).sum()),
        }
        results["overlap"][r] = o
    results["distance_all_dns"] = {
        r: {k: {"median": float(np.median(v)), "share_finite": float(np.isfinite(v).mean()),
                "share_zero": float((v == 0).mean())} for k, v in d.items()}
        for r, d in dist.items()
    }  # fmt: skip
    results["reach_vs_distance"] = {f"{n} | {r}": compare(dist[r], s > STRONG) for (n, r), s in sbar.items()}

    types = pool["type"].astype(str).to_numpy()
    conn = np.mean([s for (n, r), s in sbar.items() if r == "connectome"], axis=0)
    by_type = pd.DataFrame({"type": types, "S_bar": conn, "strong": conn > STRONG}).groupby("type")
    t = by_type.agg(n=("S_bar", "size"), mean_S_bar=("S_bar", "mean"), n_strong=("strong", "sum"))
    t = t.sort_values(["mean_S_bar", "n"], ascending=[False, False])
    rows = t.reset_index().to_dict("records")
    results["connectome_types"] = {
        "over": "S_bar averaged over every point, then over the type's DNs",
        "n_types": len(t), "n_types_mean_below_0.01": int((t["mean_S_bar"] < 0.01).sum()),
        "most": rows[:15], "least": rows[::-1][:15],
    }  # fmt: skip
    results["wall_s"] = time.perf_counter() - t0
    results = json.loads(json.dumps(results, default=float))
    save(results, sbar, dist, pool, runs, args.out)
    return 0


def save(results: dict, sbar: dict, dist: dict, pool: pd.DataFrame, runs: dict, root: Path) -> None:
    """results.yaml, reach.npz and manifest.yaml under a hash of the runs' results and manifests."""
    sources = {str(d.relative_to(REPO_ROOT) / f): sha256_file(d / f)
               for d, _, _ in runs.values() for f in ("results.yaml", "manifest.yaml")}  # fmt: skip
    config = {"threshold_S_bar": STRONG, "measures": list(MEASURES)}
    key = hashlib.sha256(json.dumps({"sources": sources, "config": config}, sort_keys=True).encode())
    out = root / key.hexdigest()[:16]
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False), encoding="utf-8")
    np.savez_compressed(
        out / "reach.npz",
        neuron_id=pool["neuron_id"].to_numpy(np.int64),
        type=pool["type"].to_numpy(str),
        side=pool["side"].to_numpy(str),
        **{f"S_bar/{n}/{r}": s for (n, r), s in sbar.items()},
        **{f"{k}/{r}": v for r, d in dist.items() for k, v in d.items()},
    )  # fmt: skip
    sha, dirty = git_state()
    outputs = {f: sha256_file(out / f) for f in ("results.yaml", "reach.npz")}
    manifest = {"status": SMOKE, "sources": sources, "config": config, "git_sha": sha, "git_dirty": dirty,
                "outputs": outputs}  # fmt: skip
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    log(f"wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
