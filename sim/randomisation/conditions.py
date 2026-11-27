"""Lighting and texture conditions of the twin rooms (docs/04 section 1.7: T4.S training ranges, T4.7, T4.8).

Every value is [design], unregistered: docs/04 names the conditions but registers no range. T4.7 has two
stand-ins on either side of the training ranges (dimmer and warmer, brighter and cooler), both with hard
shadows; exposure stays fixed as on the robot (docs/05 2.1), so the bright one may clip. The rooms
are open at the top under one dome light shared by the batch (a batch has one condition); each room
adds two sphere lights below its wall tops, so no room lights another. ``appearance`` turns one
environment's uniform draws into its lights and textures, so that the same room seed under two
conditions differs only in what the conditions change (paired comparisons).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Condition:
    dome: float  # dome light intensity (Isaac units), shared by the batch
    intensity: tuple[float, float]  # sphere light intensity (Isaac units), uniform
    kelvin: tuple[float, float]  # colour temperature (K), uniform
    light_radius: float  # m; small gives hard shadows
    textures: str  # texture set of sim/randomisation/textures.py


NOMINAL = Condition(800.0, (3.0e3, 1.0e4), (3500.0, 6500.0), 0.3, "train")
CONDITIONS = {
    "nominal": NOMINAL,  # within the training ranges (T4.S)
    "T4.7-dim-warm": Condition(200.0, (1.0e3, 2.0e3), (2000.0, 2700.0), 0.02, "train"),  # out of range
    "T4.7-bright-cool": Condition(1200.0, (1.5e4, 3.0e4), (8000.0, 10000.0), 0.02, "train"),  # out of range
    "T4.8-heldout-textures": replace(NOMINAL, textures="heldout"),
}
TINT = (0.75, 1.0)  # per-channel diffuse tint of a texture, uniform
SCALE = (0.5, 1.5)  # texture repeats per metre, uniform


def lerp(lo_hi, v) -> float:
    """The point a fraction v of the way from lo to hi."""
    return float(lo_hi[0] + v * (lo_hi[1] - lo_hi[0]))


def surface(pool: list[str], u) -> dict:
    """A texture from pool, its tint and its scale from five uniform draws u."""
    return {
        "texture": pool[int(u[0] * len(pool))],
        "tint": [lerp(TINT, v) for v in u[1:4]],
        "scale": lerp(SCALE, u[4]),
    }


def appearance(condition: str, rng: np.random.Generator) -> dict:
    """Lights, floor and wall textures of one environment under ``condition``; a fixed number of draws."""
    from sim.randomisation.textures import names

    c = CONDITIONS[condition]
    u = rng.random(12)
    pool = names(c.textures)
    return {
        "condition": condition,
        "intensity": lerp(c.intensity, u[0]),
        "kelvin": lerp(c.kelvin, u[1]),
        "light_radius": c.light_radius,
        "floor": surface(pool, u[2:7]),
        "wall": surface(pool, u[7:12]),
    }
