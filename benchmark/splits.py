"""Disjoint splits by scene block (docs/06 section 4.4; docs/04 sections 1.4 and 1.7).

Held-out zone rule: every block recorded in the held-out zone goes to the zone part, where only T4.8 is
scored; the zone never enters the pilot or the main part. The other blocks are permuted with the split's
registered seed; the first ``n_pilot`` serve D2 only [design: on the robot the pilot session is its own
courses], the rest are the main part.
"""

from __future__ import annotations

import numpy as np

from benchmark.schema import HELD_OUT_ZONE, Split, Stream, base


def make_split(name: str, zones: dict[str, str], seed: int, n_pilot: int, held_out_zone: str | None,
               seen: list[str], held_out: list[str]) -> Split:  # fmt: skip
    """Split of the blocks ``zones`` (block -> zone)."""
    zone = sorted(b for b, z in zones.items() if z == held_out_zone)
    rest = sorted(set(zones) - set(zone))
    order = np.random.default_rng(seed).permutation(len(rest))
    return Split(
        name=name, seed=seed, held_out_zone=held_out_zone if zone else None,
        pilot=sorted(rest[i] for i in order[:n_pilot]), main=sorted(rest[i] for i in order[n_pilot:]),
        zone=zone, seen=seen, held_out=held_out,
    )  # fmt: skip


def check(split: Split, streams: list[Stream]) -> None:
    """Raise unless every stream's block is in one part, the zone part holds exactly the held-out zone's
    blocks and T4.8 streams lie in it."""
    parts = {*split.pilot, *split.main, *split.zone}
    blocks = {s.block for s in streams}
    if blocks != parts:
        raise ValueError(f"blocks without a part: {sorted(blocks - parts)}; parts without streams: "
                         f"{sorted(parts - blocks)}")  # fmt: skip
    in_zone = {s.block for s in streams if s.zone == split.held_out_zone}
    if in_zone != set(split.zone):
        raise ValueError(f"zone part {sorted(split.zone)} is not the held-out zone {sorted(in_zone)}")
    stray = sorted({s.block for s in streams if base(s.condition) == HELD_OUT_ZONE} - set(split.zone))
    if stray:
        raise ValueError(f"{HELD_OUT_ZONE} streams outside the held-out zone: {stray}")
