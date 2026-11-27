"""RO-lin restricted to the strongly reached DN columns (a smoke, CPU; open question 1 of
docs/decisions/wp3-dn-reach-connectivity.md).

    scripts/polite_run.sh -c 6 -m 32G -g none -t dn-reach-readout -- \\
        uv run --frozen --extra frontend python -I scripts/run_dn_reach_readout.py \\
        data/derived/openloop_pilot/<hash> [...] \\
        --reach data/derived/dn_reach/<hash> [--out data/derived/dn_reach_readout]

Per run (an operating point of the reach output) and stored role, RO-lin from the stored DN features to
e_perp, nested CV over the run's rooms (flybrain.readout.ridge's folds and standardiser), on the nominal
and the ego/nominal stream (so I and I - I_ego), on these column sets:
  all       the 1,316 DN columns (the plan's grid reproduces the run's stored I)
  reached   S_bar > 0.5 at this point for this role (the reach output's S_bar)
  random-s  as many columns drawn from the unreached ones, numpy default_rng(s), s = 0, 1, 2 (the control)
  fixed     the role's reached set at the drive-off point of the reach output (not at that point itself)
N6 is the reference: all columns only. Two lambda settings in one pass: "plan" (the plan's grid, one lambda
for both outputs, as nested_cv) and "per_output" (1e-2 to 1e6 in half decades, one lambda per output; the
grid record's "wide per output").

Writes results.yaml, columns.npz (the column indices of every set) and manifest.yaml to
<out>/<sha256 prefix of the inputs and settings>. Every number a smoke until the registration note is filed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import yaml

from flybrain.connectome.sources import sha256_file
from flybrain.provenance.run_card import REPO_ROOT, git_state, log
from flybrain.readout.features import standardiser
from flybrain.readout.ridge import INNER, LAMBDAS, OUTER, block_folds, r2, ridge_path

_spec = importlib.util.spec_from_file_location(
    "run_d2_pilot_stats", Path(__file__).with_name("run_d2_pilot_stats.py")
)
d2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d2)

STRONG = 0.5  # S_bar above this: strongly reached (as the reach output)
SEEDS = (0, 1, 2)
WIDE = np.logspace(-2, 6, 17)
GRID = np.unique(np.concatenate([LAMBDAS, WIDE]))
STREAMS = ("nominal", "ego/nominal")
OFF = "g_fe 0.05, off"  # the drive-off point whose reached set is the fixed set
SMOKE = (
    "a smoke on stored open-loop states, not a result; "
    "every number a smoke until the registration note is filed"
)


def column_sets(s_bar: np.ndarray, s_bar_off: np.ndarray | None) -> dict[str, np.ndarray]:
    """Column indices per set: all, reached, random-<seed> (as many unreached ones), fixed (if given)."""
    reached = s_bar > STRONG
    rest = np.flatnonzero(~reached)
    sets = {"all": np.arange(len(s_bar)), "reached": np.flatnonzero(reached)}
    for s in SEEDS:
        sets[f"random-{s}"] = np.sort(np.random.default_rng(s).choice(rest, reached.sum(), replace=False))
    if s_bar_off is not None:
        sets["fixed"] = np.flatnonzero(s_bar_off > STRONG)
    return sets


def _largest_min(err: np.ndarray, sub: np.ndarray) -> float:
    """The lambda of ``sub`` with the least err (err over GRID); ties to the larger lambda."""
    idx = np.flatnonzero(np.isin(GRID, sub))
    e = err[idx]
    return float(GRID[idx[len(e) - 1 - np.argmin(e[::-1])]])


def ncv(x: np.ndarray, y: np.ndarray, blocks: np.ndarray) -> dict:
    """Nested CV of ridge from x to y by block: per mode (plan, per_output) I, the R² per output and the
    lambdas per outer fold. "plan" equals flybrain.readout.ridge.nested_cv."""
    outer = block_folds(blocks, OUTER)
    pred = {m: np.full(y.shape, np.nan) for m in ("plan", "per_output")}
    lams = {m: [] for m in pred}
    for f in range(OUTER):
        tr, te = outer != f, outer == f
        xt, yt = x[tr], y[tr]
        inner = block_folds(blocks[tr], INNER)
        err = 0
        for g in np.unique(inner):
            a, b = inner != g, inner == g
            mu, sd = standardiser(xt[a])
            z = (xt[b] - mu) / sd
            path = ridge_path((xt[a] - mu) / sd, yt[a], GRID)
            err = err + np.array([((yt[b] - z @ w - c) ** 2).sum(0) for w, c in path])
        chosen = {"plan": [_largest_min(err.sum(1), LAMBDAS)] * y.shape[1],
                  "per_output": [_largest_min(err[:, j], WIDE) for j in range(y.shape[1])]}  # fmt: skip
        mu, sd = standardiser(xt)
        need = sorted({lam for v in chosen.values() for lam in v})
        fits = dict(zip(need, ridge_path((xt - mu) / sd, yt, need), strict=True))
        z = (x[te] - mu) / sd
        for m, ls in chosen.items():
            for j, lam in enumerate(ls):
                w, c = fits[lam]
                pred[m][te, j] = z @ w[:, j] + c[j]
            lams[m].append(ls)
    out = {}
    for m, p in pred.items():
        s = r2(y, p)
        out[m] = {"I": float(s.mean()), "r2": s.tolist(), "lam": lams[m]}
    return out


def features(run: Path, res: dict, role: str) -> dict[str, np.ndarray]:
    """The stored DN features of a role per stream over the run's rooms, (T, 1316) float64."""
    sub = "states_n6/N6-s0" if role == "N6" else f"states/{role}"
    parts = {k: [] for k in STREAMS}
    for b in res["blocks"]:
        with np.load(run / sub / f"{b}.npz") as z:
            f = z["features"]
        for k in STREAMS:
            parts[k].append(f[res["streams"][b].index(k)].astype(np.float64))
    return {k: np.concatenate(v) for k, v in parts.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", type=Path, nargs="+", help="openloop_pilot run directories of the reach output")
    ap.add_argument("--reach", type=Path, required=True, help="the dn_reach output directory")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data/derived/dn_reach_readout")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()

    reach_dir = REPO_ROOT / args.reach
    reach = yaml.safe_load((reach_dir / "results.yaml").read_text())
    names = {v: k for k, v in reach["points"].items()}
    with np.load(reach_dir / "reach.npz") as z:  # S_bar only: no object arrays read
        s_bar = {tuple(k.split("/")[1:]): z[k] for k in z.files if k.startswith("S_bar/")}

    runs = {}
    for d in args.runs:
        rel = str(d)
        if rel not in names:
            raise SystemExit(f"{d}: not a point of {args.reach}")
        run = REPO_ROOT / d  # not resolved: openloop_pilot is a symlink to the data drive
        res = yaml.safe_load((run / "results.yaml").read_text())
        if res["blocks"] != reach["rooms"]:
            raise SystemExit(f"{d}: other rooms or room order than the reach output")
        runs[names[rel]] = (run, res, yaml.safe_load((run / "manifest.yaml").read_text()))
    out_dir, sources, config = target(runs, reach_dir, args.out)
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists: nothing is overwritten")

    results = {"status": SMOKE, "reach": str(args.reach), "threshold_S_bar": STRONG, "seeds": list(SEEDS),
               "fixed_set_from": OFF, "streams": list(STREAMS), "rooms": reach["rooms"],
               "lambda": {"plan": LAMBDAS.tolist(), "per_output": WIDE.tolist()},
               "points": {k: str(v[0].relative_to(REPO_ROOT)) for k, v in runs.items()},
               "fits": {}}  # fmt: skip
    columns = {}
    for name, (run, res, man) in runs.items():
        ep, blocks = d2.perpendicular_error(res, man)
        roles = [r for (p, r) in s_bar if p == name] + ["N6"]
        for role in roles:
            x = features(run, res, role)
            if role == "N6":
                sets = {"all": np.arange(x["nominal"].shape[1])}
            else:
                sets = column_sets(s_bar[name, role], s_bar.get((OFF, role)) if name != OFF else None)
            out = {}
            for k, cols in sets.items():
                fit = {s: ncv(x[s][:, cols], ep, blocks) for s in STREAMS}
                diff = {m: fit["nominal"][m]["I"] - fit["ego/nominal"][m]["I"] for m in fit["nominal"]}
                out[k] = {"n_columns": len(cols), **fit, "I_minus_I_ego": diff}
                columns[f"{name}/{role}/{k}"] = cols
            stored = res["information_retained"][role]
            out["all"]["stored_I"] = {s: stored[s] for s in STREAMS}
            out["all"]["plan_minus_stored"] = {s: out["all"][s]["plan"]["I"] - stored[s] for s in STREAMS}
            if role != "N6":
                draws = [out[f"random-{s}"] for s in SEEDS]
                out["random_mean"] = {
                    m: {**{s: float(np.mean([d[s][m]["I"] for d in draws])) for s in STREAMS},
                        "I_minus_I_ego": float(np.mean([d["I_minus_I_ego"][m] for d in draws]))}
                    for m in ("plan", "per_output")
                }  # fmt: skip
            results["fits"][f"{name} | {role}"] = out
            i_nom = {
                k: [v["nominal"][m]["I"] for m in ("plan", "per_output")]
                for k, v in out.items()
                if "nominal" in v
            }
            summary = "; ".join(f"{k} {a:+.4f} / {b:+.4f}" for k, (a, b) in i_nom.items())
            log(f"{name} {role}: I {summary} ({time.perf_counter() - t0:.0f} s)")
    results["wall_s"] = time.perf_counter() - t0
    save(json.loads(json.dumps(results, default=float)), columns, out_dir, sources, config)
    return 0


def target(runs: dict, reach_dir: Path, root: Path) -> tuple[Path, dict, dict]:
    """The output directory (a hash of the inputs and the settings), the source hashes and the settings."""
    sources = {str(d.relative_to(REPO_ROOT) / f): sha256_file(d / f)
               for d, _, _ in runs.values() for f in ("results.yaml", "manifest.yaml")}  # fmt: skip
    sources |= {
        str(reach_dir.relative_to(REPO_ROOT) / f): sha256_file(reach_dir / f)
        for f in ("results.yaml", "reach.npz")
    }
    config = {"threshold_S_bar": STRONG, "seeds": list(SEEDS), "fixed_set_from": OFF,
              "streams": list(STREAMS), "grid": GRID.tolist()}  # fmt: skip
    key = hashlib.sha256(json.dumps({"sources": sources, "config": config}, sort_keys=True).encode())
    return REPO_ROOT / root / key.hexdigest()[:16], sources, config


def save(results: dict, columns: dict, out: Path, sources: dict, config: dict) -> None:
    """results.yaml, columns.npz and manifest.yaml in out."""
    out.mkdir(parents=True)
    (out / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False), encoding="utf-8")
    np.savez_compressed(out / "columns.npz", **columns)
    sha, dirty = git_state()
    outputs = {f: sha256_file(out / f) for f in ("results.yaml", "columns.npz")}
    manifest = {"status": SMOKE, "sources": sources, "config": config, "git_sha": sha, "git_dirty": dirty,
                "outputs": outputs}  # fmt: skip
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    log(f"wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
