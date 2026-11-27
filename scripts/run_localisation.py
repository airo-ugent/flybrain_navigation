"""Localisation readout on an open-loop pilot's stored states: a diagnostic beside H1, never a gate.

    export PATH=$HOME/.local/bin:$PATH
    scripts/polite_run.sh -c 6 -m 32G -g none -t localisation -- env CUDA_VISIBLE_DEVICES= \\
        uv run --frozen --extra frontend python -I scripts/run_localisation.py \\
        data/derived/openloop_pilot/<hash>

PI decision 24 (Antonelo's task: where am I, from the DN state history), defined in
flybrain/readout/localisation.py and docs/decisions/wp3-localisation-readout.md. Per substrate the nominal
row of the pilot's stored states (``features`` (rows, T, n_dn), row 0 nominal; core instances under
states/<name>/<episode>.npz, N6 under states_n6/<name>/, each file's SHA-256 checked against the pilot's
manifest), over the pilot's episodes in its order (an instance whose replay held fewer blocks reads the ones
it has); a pilot without states_n6/ gets N6-s0 from its nominal front-end cache (ladder/n6.features on the
held currents, seed 0, as the pilot writes it). Targets from each episode's logged streams: the route
progress s, its fraction of the route, and as classes the room (floor plan) and the route quintile of s / L
(PI decision 46). A clock (elapsed time t, t², t³) on each instance's own steps and folds shows how much of
s is time alone; each R² is reported beside its gain over the clock (R² minus the clock's on the same steps,
PI decision 46; an instance with fewer blocks is scored, with its clock, on its prefix). Writes
data/derived/localisation/<hash>/results.yaml (never over an existing one; the results-file layout of
sprint 30c, LAYOUT, under a new spec hash) and prints two tables per instance and per-rung median: the raw
scores, the window beside the current state, and the clock's R² with each input's gain over it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

from flybrain.config import canonical_json, sha256_hex
from flybrain.connectome.sources import sha256_file
from flybrain.openloop import cache
from flybrain.provenance.run_card import REPO_ROOT, git_state, log
from flybrain.readout import localisation as loc
from flybrain.readout.ridge import INNER, LAMBDAS, OUTER

DERIVED = REPO_ROOT / "data" / "derived" / "localisation"
STATUS = "a diagnostic beside H1, never a gate; every number a smoke until the registration note is filed"
TARGETS = ("s_m", "s_fraction")
CLASSES = ("room", "quintile")
LAYOUT = (
    "2 (sprint 30c, PI decision 46): per substrate window, now and clock, each with r2, room and quintile; "
    "window and now with gain_over_clock"
)


def n6_from_cache(res: dict, eps: list[Path], n_dn: int) -> tuple[list[np.ndarray], dict]:
    """N6-s0's nominal state per episode from the pilot's front-end cache, rounded to float32 as the pilot
    stores states_n6/, and its sources (the cache's currents, file -> SHA-256)."""
    from flybrain.ladder import n6
    from flybrain.openloop.states import held

    xs, src = [], {}
    for d in eps:
        c, doc = cache.read(Path(res["frontend_cache"]) / d.name / "nominal", mmap=True)
        x = n6.features(held(c["currents"], c["grey_current"])[None], n_dn, 0)[0]
        xs.append(x.astype(np.float32).astype(np.float64))  # through the pilot's float32 file contract
        src[f"frontend_cache/{d.name}/nominal/currents.npy"] = doc["files"]["currents.npy"]
    return xs, src


def substrates(pilot: Path, eps: list[Path]) -> tuple[dict, dict]:
    """Nominal states per substrate (a list over its episodes, float64, in the pilot's order) and their
    sources (file -> SHA-256, checked against the pilot's manifest)."""
    pinned = yaml.safe_load((pilot / "manifest.yaml").read_text())["outputs"]
    xs, src = {}, {}
    for sub in ("states", "states_n6"):
        for d in sorted(p for p in (pilot / sub).glob("*") if p.is_dir()):
            for ep in eps:
                f = d / f"{ep.name}.npz"
                if not f.exists():
                    break
                key = str(f.relative_to(pilot))
                if sha256_file(f) != pinned.get(key):
                    raise ValueError(f"{f}: SHA-256 differs from the pilot's manifest")
                with np.load(f) as z:
                    xs.setdefault(d.name, []).append(z["features"][0].astype(np.float64))
                src[key] = pinned[key]
    if not any(n.startswith("N6") for n in xs):
        res = yaml.safe_load((pilot / "results.yaml").read_text())
        n_dn = next(iter(xs.values()))[0].shape[1]
        xs["N6-s0"], n6_src = n6_from_cache(res, eps, n_dn)
        src |= n6_src
    return xs, src


def rung(name: str) -> str:
    return name.split("-")[0]


def medians(table: dict) -> dict:
    """Per rung the median over its instances of every score, in ``loc.scores``' form."""
    out = {}
    for r in sorted({rung(n) for n in table}):
        rows = [table[n] for n in table if rung(n) == r]
        out[r] = {"instances": len(rows)}
        for w in ("window", "now", "clock"):
            out[r][w] = {"r2": np.median([x[w]["r2"] for x in rows], axis=0).tolist()}
            for c in CLASSES:
                acc = [x[w][c]["accuracy"] for x in rows if x[w][c]]
                out[r][w][c] = {"accuracy": float(np.median(acc))} if acc else None
            if w != "clock":
                out[r][w]["gain_over_clock"] = np.median([x[w]["gain_over_clock"] for x in rows], 0).tolist()
    return out


def table_lines(per: dict, med: dict) -> list[str]:
    """Two tables: the raw scores (R² of each target, the room and quintile accuracies, the window beside the
    current state), then the clock's R² on the same steps and each input's gain over it."""
    targets, ws = (("s", 0), ("frac", 1)), ("window", "now")
    raw = [(f"{lab}/{w[:3]}", w, "r2", i) for lab, i in targets for w in ws]
    classes = (("room", "room"), ("quint", "quintile"))
    raw += [(f"{lab}/{w[:3]}", w, c, None) for lab, c in classes for w in ws]
    gain = [(f"{lab}/clk", "clock", "r2", i) for lab, i in targets]
    gain += [(f"+{lab}/{w[:3]}", w, "gain_over_clock", i) for lab, i in targets for w in ws]

    def row(cols, name: str, blocks, d: dict) -> str:
        vals = [(d[w][k] or {}).get("accuracy") if i is None else d[w][k][i] for _, w, k, i in cols]
        return f"{name:<16}{blocks:>7}" + "".join(f"{'-':>10}" if v is None else f"{v:10.3f}" for v in vals)

    lines = []
    gain_title = "gain over the clock (+: R² minus the clock's on the same steps):"
    for title, cols in (("", raw), (gain_title, gain)):
        lines += [title] if title else []
        lines += [f"{'substrate':<16}{'blocks':>7}" + "".join(f"{lab:>10}" for lab, *_ in cols),
                  *(row(cols, n, d["blocks"], d) for n, d in per.items()), "per-rung median:",
                  *(row(cols, f"{r} (K={d['instances']})", "", d) for r, d in med.items())]  # fmt: skip
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pilot", type=Path)
    pilot = ap.parse_args(argv).pilot.resolve()
    cfg = yaml.safe_load((pilot / "run_card.yaml").read_text())["config"]
    eps = [REPO_ROOT / p for p in cfg["episodes"]]
    zs = []
    for d in eps:
        with np.load(d / "streams.npz") as f:
            zs.append({k: f[k] for k in ("t", "progress", "route", "floor_rects", "floor_bounds")})
    xs, src = substrates(pilot, eps)
    spec = {"pilot": pilot.name, "sources": src, "lags": list(loc.LAGS), "lambdas": LAMBDAS.tolist(),
            "folds": [OUTER, INNER], "targets": list(TARGETS), "classes": list(CLASSES),
            "quintiles": loc.QUINTILES, "layout": LAYOUT}  # fmt: skip
    out = DERIVED / sha256_hex(canonical_json(spec))[:16]
    if (out / "results.yaml").exists():
        raise SystemExit(f"{out / 'results.yaml'} exists; not rewritten")
    log(f"{STATUS}\npilot {pilot.name}: {len(xs)} substrates, {len(eps)} episodes; out {out}")

    poses, rooms = [loc.pose_target(z) for z in zs], [loc.room_key(z) for z in zs]
    elapsed = [z["t"] - z["t"][0] for z in zs]
    per = {}
    for n, x in xs.items():
        k, lens = len(x), [len(a) for a in x]
        blocks, pose = np.repeat(np.arange(k), lens), np.concatenate(poses[:k])
        classes = {"room": np.repeat(rooms[:k], lens), "quintile": loc.quintile(pose[:, 1])}
        sc = loc.scores(np.concatenate(x), pose, classes, blocks, np.concatenate(elapsed[:k]))
        per[n] = {"rung": rung(n), "blocks": k, **sc}
        log(f"{n}: window {per[n]['window']}, now {per[n]['now']}, clock {per[n]['clock']}")
    med = medians(per)
    lines = table_lines(per, med)
    for c in CLASSES:
        sc = next((d["window"][c] for d in per.values() if d["window"][c]), None)
        chance = f"majority share {sc['chance']:.3f}" if sc else "not scored (under two in two outer folds)"
        lines.append(f"{c} chance: {chance}")
    print("\n".join([f"Localisation readout on pilot {pilot.name}: {STATUS}", *lines]))
    sha, dirty = git_state()
    results = {
        "status": STATUS, "pilot": pilot.name, "git": {"git_sha": sha, "git_dirty": dirty},
        "episodes": [d.name for d in eps],
        "definition": {
            "targets": "s_m: the logged route progress (m); s_fraction: s over the route length; classes "
            "(those in two or more outer folds), one-hot ridge, argmax: room, the logged floor plan; "
            f"quintile, the route quintile of s / L ({loc.QUINTILES} classes)",
            "inputs": f"the nominal row of the stored states at lags {list(loc.LAGS)} frames (window) and at "
            f"lag 0 (now), on the steps at least {max(loc.LAGS)} frames into their episode",
            "readout": "flybrain/readout/ridge.nested_cv: standardised on the training folds (SD floor 1), "
            f"{OUTER} outer and {INNER} inner folds by episode, {len(LAMBDAS)} lambdas",
            "scores": "held-out R² per target (pooled outer-fold predictions), class accuracy against the "
            "majority share",
            "clock": "elapsed time (t, t², t³) through the same readout on each substrate's steps and folds; "
            "gain_over_clock: the input's R² minus the clock's, per target",
        },
        "layout": LAYOUT,
        "per_substrate": per,
        "per_rung_median": med,
        "table": lines,
        "sources": src,
        "spec_hash": out.name,
    }  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False), encoding="utf-8")
    log(f"done: {out / 'results.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
