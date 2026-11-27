"""Benchmark records (docs/06 section 4.4; docs/04 E4 and section 1.7).

A stream is one recording under one condition: the nominal course, a camera-loss pattern applied in the
eye sampler (same frames, other W), a recorded lighting state, or the clutter-free re-drive of the course
(docs/04 1.9 item 7c), which shares its course's scene block and labels. Its arrays are one .npz per stream;
the frames stay with the recording. The split file assigns whole scene blocks to the pilot, main and
held-out-zone parts and lists the conditions seen in training and the held-out ones.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

CAMERAS = ("C01", "C02", "C03", "C04")
N_EYES, N_COLUMNS = 2, 721  # docs/05 2.2: 1,442 column samples per frame
N_SECTORS = 8  # docs/05 3: S0 to S7, 45 deg each
ID = r"^[A-Za-z0-9._-]+$"
CONDITION = r"^(nominal|T4\.(S|[1-9]))(-[A-Za-z0-9]+)*$"  # a docs/04 1.7 id, optionally with a variant
HELD_OUT_ZONE = "T4.8"  # the texture condition is the held-out building zone on real replay (docs/04 1.7)


def base(condition: str) -> str:
    """The docs/04 id of a condition: 'T4.7-dim-warm' -> 'T4.7'."""
    return condition.split("-")[0]


def array_shapes(n: int) -> dict[str, tuple[int, ...]]:
    """Shape of every array of an n-step stream."""
    return {
        "t": (n,),  # s from the recording's start
        "frame_idx": (n,),  # index into the recording's frames
        "columns": (n, N_EYES, N_COLUMNS),  # luminance column samples under the stream's condition
        "range_sectors": (n, N_SECTORS),  # nearest scan return per sector (m), base_link, inf if none
        "odom_pose": (n, 3),  # x, y, yaw
        "twist": (n, 3),  # v_x, v_y, omega
        "y": (n, 2),  # teacher command (v_x, omega)
        "y_free": (n, 2),  # obstacle-free chain
        "e": (n, 2),  # y - y_free
        "g_hat": (n, 2),  # frozen goal model on f_c
        "e_perp": (n, 2),  # the H1 target e - g_hat
        "f_c": (n, 3),  # sin phi_c, cos phi_c, min(d_c, 2.5 m)
    }


class Stream(BaseModel):
    """One stream of the benchmark index."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=ID)
    recording: str = Field(pattern=ID)
    block: str = Field(pattern=ID)
    zone: str = Field(pattern=ID)
    condition: str = Field(pattern=CONDITION)
    lost_cameras: tuple[str, ...] = ()
    clutter_free: bool = False
    n_steps: int = Field(gt=0)
    step_s: float = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _cameras(self) -> Stream:
        lost = self.lost_cameras
        if len(set(lost)) != len(lost) or not set(lost) <= set(CAMERAS):
            raise ValueError(f"lost cameras {self.lost_cameras}: distinct ids from {CAMERAS}")
        return self


def check_arrays(s: Stream, arrays: dict[str, np.ndarray]) -> None:
    """Raise unless ``arrays`` has exactly the stream's arrays at their shapes, labels finite."""
    want = array_shapes(s.n_steps)
    if set(arrays) != set(want):
        raise ValueError(f"{s.id}: arrays {sorted(arrays)}, expected {sorted(want)}")
    for k, shape in want.items():
        if arrays[k].shape != shape:
            raise ValueError(f"{s.id}: {k} has shape {arrays[k].shape}, expected {shape}")
    for k in ("t", "columns", "y", "y_free", "e", "g_hat", "e_perp", "f_c"):
        if not np.isfinite(arrays[k]).all():
            raise ValueError(f"{s.id}: {k} is not finite")


class Split(BaseModel):
    """Scene blocks per part and the condition lists (docs/06 section 4.4 degradation splits)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=ID)
    seed: int = Field(ge=0)
    held_out_zone: str | None = None
    pilot: tuple[str, ...]  # D2 only, never scored
    main: tuple[str, ...] = Field(min_length=1)
    zone: tuple[str, ...] = ()  # the held-out zone's blocks: T4.8 only
    seen: tuple[str, ...]  # conditions seen in training (T4.S)
    held_out: tuple[str, ...]  # held-out conditions, docs/04 ids

    @model_validator(mode="after")
    def _disjoint(self) -> Split:
        parts = [*self.pilot, *self.main, *self.zone]
        if len(set(parts)) != len(parts):
            raise ValueError("a scene block is in more than one part, or twice in one")
        if set(self.seen) & set(self.held_out):
            raise ValueError(f"conditions both seen and held out: {set(self.seen) & set(self.held_out)}")
        if bool(self.zone) != (self.held_out_zone is not None):
            raise ValueError("zone blocks need a held-out zone and a held-out zone needs blocks")
        return self
