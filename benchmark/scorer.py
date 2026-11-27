"""The CPU scorer (docs/06 section 4.4; docs/04 sections 1.2, 1.8, 1.9 item 7c and E3 steps 1 and 2).

A substrate hands in one feature matrix (T, D) per stream (its DN-pool states, or features of any kind).
Per condition, RO-lin (flybrain/readout/ridge.py: standardised features, nested CV with five outer and four
inner folds by scene block) predicts e_perp over the split's scored blocks: the main part, or the zone part
for T4.8; I is the unclipped R² of the pooled outer-fold predictions, the mean over v_x and omega. The
clutter-free re-drives give I_ego on the same blocks, and I - I_ego is the ego-corrected statistic.
I_deg is the mean over the split's held-out conditions present (each with its variants), I_nom the
nominal value. Each statistic is ranked against the shipped instance scores per rung with the rank test of
analysis/rank_test.py (larger is better, ties against the substrate). Not yet here: the nominal adjustment,
cross-modal transfer and robustness without refit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from analysis.rank_test import effect, rank_p
from benchmark import loaders
from benchmark.schema import HELD_OUT_ZONE, Split, Stream, base
from flybrain.readout.ridge import nested_cv

EGO = "ego/"


def scored_blocks(split: Split, condition: str) -> tuple[str, ...]:
    """The blocks a condition is scored on: the zone part for T4.8, else the main part."""
    return split.zone if base(condition) == HELD_OUT_ZONE else split.main


def information(streams: list[Stream], split: Split, features: dict, targets: dict) -> dict[str, float]:
    """I per condition ('ego/<condition>' for the clutter-free streams) over its scored blocks, which must
    all have that stream; ``features`` and ``targets`` map stream id to (T, D) and (T, 2)."""
    out = {}
    for cond, free in sorted({(s.condition, s.clutter_free) for s in streams}):
        blocks = scored_blocks(split, cond)
        by = {s.block: s.id for s in streams if (s.condition, s.clutter_free) == (cond, free)}
        if not set(blocks) & set(by):
            continue
        if missing := sorted(set(blocks) - set(by)):
            raise ValueError(f"{cond}: no stream for scored blocks {missing}")
        ids = [by[b] for b in blocks]
        x = np.concatenate([features[i] for i in ids]).astype(np.float64)
        y = np.concatenate([targets[i] for i in ids])
        block = np.repeat(np.arange(len(ids)), [len(targets[i]) for i in ids])
        out[(EGO if free else "") + cond] = nested_cv(x, y, block)["I"]
    return out


def statistics(info: dict[str, float], split: Split) -> dict[str, float]:
    """Flat statistics: I/<condition>, I-I_ego/<condition>, I_nom, I_deg and their ego-corrected forms."""
    conds = [c for c in info if not c.startswith(EGO)]
    out = {f"I/{c}": v for c, v in info.items()}
    corr = {c: info[c] - info[EGO + c] for c in conds if EGO + c in info}
    out |= {f"I-I_ego/{c}": v for c, v in corr.items()}
    held = [c for c in conds if base(c) in split.held_out]
    for name, d in (("I", info), ("I-I_ego", corr)):
        if "nominal" in d:
            out[f"{name}_nom"] = d["nominal"]
        if held and all(c in d for c in held):
            out[f"{name}_deg"] = float(np.mean([d[c] for c in held]))
    return out


def rank(stats: dict[str, float], nulls: dict) -> dict:
    """Rank p and effect of every statistic against each rung's instances (rungs with K >= 2)."""
    out = {}
    for rung in sorted({v["rung"] for v in nulls.values()}):
        members = [v["scores"] for v in nulls.values() if v["rung"] == rung]
        if len(members) < 2:
            continue
        for k, s0 in stats.items():
            if k.startswith(f"I/{EGO}") or not all(k in m for m in members):
                continue
            null = np.array([m[k] for m in members])
            out[f"{rung}/{k}"] = {"K": len(null), "p": rank_p(s0, null), **effect(s0, null)}
    return out


def score(root: Path, split_name: str, features: dict[str, np.ndarray]) -> dict:
    """Score a substrate's features on the benchmark at ``root`` and rank it against the shipped nulls."""
    streams = loaders.load_index(root)
    split = loaders.load_split(root, split_name, streams)
    scored = {b for s in streams for b in scored_blocks(split, s.condition)}
    streams = [s for s in streams if s.block in scored]
    targets = {s.id: loaders.arrays(root, s)["e_perp"] for s in streams}
    stats = statistics(information(streams, split, features, targets), split)
    return {"statistics": stats, "rank": rank(stats, loaders.load_nulls(root))}
