"""The T4 degradation battery (docs/04 1.7, docs/05 2.8): one registered id and one function per condition.

T4 acts in L1, so every substrate gets the same degraded input. A condition acts at one or more stages:

- ``sampler``: lost cameras. A lost camera contributes no pixels; its columns pass to the neighbouring
  cameras up to 88 deg off their boresights and only columns none reaches take grey (docs/05 2.8), so the
  condition selects the W built without those cameras, never a mask on nominal columns.
- ``columns``: sampled luminance columns, before adaptation and the front end (frame loss, flicker); the
  uncovered columns keep the fixed grey (docs/05 2.8).
- ``currents``: cached I_k / g_fe (latency, exact from the front end's grey steady state).
- ``scans``: what the range encoders read, never L0 (lidar off, transient scan loss).
- ``render``: lighting and texture conditions of sim/randomisation/conditions.py (same id there).
- ``scene``: a scene class (glass), not built.

Where it applies: ``both`` (the same function in the twin's closed loop and on the open-loop cache),
``twin`` (only the renderer can produce it; the cache then holds its render as a nominal stream).
Seen conditions (T4.S) may enter training data; held-out ones never do. Every number marked [stand-in] is
unregistered (docs/04 registers the conditions, not their parameters). Random patterns are drawn from
``rng(id, seed, *key)`` with the episode's key (flybrain/openloop/blocks.seeds: a T1 episode's episode_seed, a
loop-room episode's room and people seeds), so a re-render of an episode (same seeds) gets the same pattern.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp

from flybrain.interfaces import injection as inj

CAMERAS = ("C01", "C02", "C03", "C04")  # front, rear, left, right (docs/05 2.1)
FLICKER_AMPLITUDE = 0.05  # [stand-in] relative luminance ripple left after the 10 ms exposure
FLICKER_BEAT_HZ = (0.0, 1.0)  # [stand-in] beat of the 100 Hz ripple against the frame clock, uniform


def rng(cond: str, seed: int, *key: int) -> np.random.Generator:
    """The generator of one condition on one episode keyed by its seeds (paired renders share them)."""
    return np.random.default_rng([seed, *key, zlib.crc32(cond.encode())])


def frame_loss(cols: np.ndarray, covered, g: np.random.Generator, period_s: float) -> np.ndarray:
    """T4.S transient frame loss: lost frames repeat the last frame set (a held grey is grey, so
    ``covered`` is unused)."""
    return inj.hold(cols, inj.frame_loss(g, len(cols), period_s))


def flicker(cols: np.ndarray, covered: np.ndarray, g: np.random.Generator, period_s: float) -> np.ndarray:
    """T4.S mains flicker: covered columns times 1 + a cos(2 pi f t + phi), f and phi drawn per episode;
    uncovered columns keep their grey."""
    f, phi = g.uniform(*FLICKER_BEAT_HZ), g.uniform(0.0, 2 * np.pi)
    t = np.arange(len(cols)) * period_s
    gain = 1.0 + FLICKER_AMPLITUDE * np.cos(2 * np.pi * f * t + phi)
    out = cols.copy()
    out[:, covered] = (cols[:, covered] * gain[:, None]).astype(cols.dtype)
    return out


def latency(cur: np.ndarray, grey: np.ndarray, g: np.random.Generator, period_s: float) -> np.ndarray:
    """T4.S latency: currents delayed by the injected latency in whole frames, grey before frame 0."""
    n = inj.delay_frames_n(inj.total_s(inj.sample_latency(g)), period_s)
    return inj.delay_frames(cur, n, grey)


def scan_loss(scan: np.ndarray, g: np.random.Generator, period_s: float) -> np.ndarray:
    """T4.S transient scan loss: lost steps repeat the last scan pair (same rule as frame loss)."""
    return inj.hold(scan, inj.frame_loss(g, len(scan), period_s))


def lidar_off(scan: np.ndarray, g: np.random.Generator, period_s: float) -> np.ndarray:
    """T4.5, and T4.6 with all cameras lost: no lidar return reaches the range encoders."""
    return inj.lidar_off(scan)


def lost_sampler(m, lost: tuple[str, ...]):
    """W of the frozen map ``m`` without the ``lost`` cameras (docs/05 2.8, one W per pattern).

    Single-camera W are in the map; other patterns are built from the map's cameras, body masks,
    directions and kernel (checked against the map's hashes) and cached under data/derived/eye_sampler/;
    all four lost leaves every column grey."""
    nominal = m.sampler()
    if not lost:
        return nominal
    if len(lost) == 1:
        return m.sampler(lost[0])
    params = replace(nominal.params, dropped=tuple(lost))
    if set(lost) == set(CAMERAS):
        zero = np.zeros_like(nominal.covered)
        return replace(
            nominal, W={k: sp.csr_matrix(w.shape) for k, w in nominal.W.items()}, covered=zero,
            coverage=np.zeros(zero.shape), coverage_unmasked=np.zeros(zero.shape),
            assignment=np.zeros_like(nominal.assignment), params=params,
        )  # fmt: skip
    from flybrain.frontend.eye_sampler.camera import base_cameras, calibration_sha256
    from flybrain.frontend.eye_sampler.sampler import cached_sampler

    masks = m.components["body_masks"].payload
    cams = tuple(c.with_mask(masks[c.cam_id]) for c in base_cameras())
    dirs = m.directions()
    if (calibration_sha256(cams), dirs.sha256()) != (nominal.calibration_sha256, nominal.directions_sha256):
        raise ValueError("the map's cameras or directions differ from the code's; rebuild the map")
    return cached_sampler(cams, dirs, params)


@dataclass(frozen=True)
class Degradation:
    id: str
    definition: str
    used_in: str  # docs/04 1.7
    seen: bool  # T4.S (training) or held out
    applies: str  # both, twin
    lost: tuple[str, ...] = ()
    columns: Callable | None = None  # (cols, covered, rng, period_s), before adaptation
    currents: Callable | None = None  # (cur, grey, rng, period_s)
    scans: Callable | None = None  # (scan, rng, period_s)
    render: bool = False  # a render condition of sim/randomisation/conditions.py
    scene: bool = False  # a scene class
    params: dict = field(default_factory=dict)
    status: str = "implemented"

    @property
    def stages(self) -> list[str]:
        at = {"sampler": self.lost, "columns": self.columns, "currents": self.currents, "scans": self.scans,
              "render": self.render, "scene": self.scene}  # fmt: skip
        return [k for k, v in at.items() if v]


SEEN = "beside held-out results"
LOSS = {"rate_hz": inj.FRAME_LOSS_RATE_HZ, "max_s": inj.FRAME_LOSS_MAX_S}
REGISTRY = {
    d.id: d
    for d in (
        Degradation("nominal", "no degradation", "every comparison", True, "both"),
        *(
            Degradation(f"T4.S-lost-{k}", f"{n} camera lost for the episode", SEEN, True, "both", (k,),
                        params={"p_episode": inj.P_CAMERA_LOSS, "of": list(inj.SEEN_LOST)})
            for k, n in zip(inj.SEEN_LOST, ("rear", "left", "right"), strict=True)
        ),
        Degradation("T4.S-frames", "transient frame loss up to 200 ms, last frame set held", SEEN, True,
                    "both", columns=frame_loss, params=LOSS),
        Degradation("T4.S-flicker", "50 Hz mains flicker", SEEN, True, "both", columns=flicker,
                    params={"amplitude": FLICKER_AMPLITUDE, "beat_hz": list(FLICKER_BEAT_HZ),
                            "columns": "covered"}),
        Degradation("T4.S-latency", "latency jitter: injected capture, sync and transport latency", SEEN,
                    True, "both", currents=latency,
                    params={"bounds_ms": {k: list(v) for k, v in inj.LATENCY_MS.items()}}),
        Degradation("T4.S-scans", "transient scan loss, last scan held", SEEN, True, "both",
                    scans=scan_loss, params=LOSS),
        Degradation("T4.1", "front camera lost", "H1", False, "both", ("C01",)),
        Degradation("T4.2", "front and left cameras lost", "H1", False, "both", ("C01", "C03")),
        Degradation("T4.3", "three cameras lost, rear kept", "H1", False, "both", ("C01", "C03", "C04")),
        Degradation("T4.4", "all cameras lost (every column grey)", "H2 range-only set, pipeline check, "
                    "E6-C, E10", False, "both", CAMERAS),
        Degradation("T4.5", "both lidars removed from L1", "E6-C", False, "both", scans=lidar_off),
        Degradation("T4.6", "sonar only: all cameras and both lidars removed from L1", "E6-C", False, "both",
                    CAMERAS, scans=lidar_off),
        Degradation("T4.7-dim-warm", "out-of-distribution lighting: dimmer, warmer, hard shadows", "H1",
                    False, "twin", render=True),
        Degradation("T4.7-bright-cool", "out-of-distribution lighting: brighter, cooler, hard shadows", "H1",
                    False, "twin", render=True),
        Degradation("T4.8-heldout-textures", "out-of-distribution textures (held-out set)", "H1", False,
                    "twin", render=True),
        Degradation("T4.9", "glass partitions", "E6-C", False, "twin", scene=True,
                    status="not built: a Paper C scene class; RTX lidar and acoustic behaviour on glass "
                    "[verify] decide whether the ray casters can serve"),
    )
}  # fmt: skip


def table() -> list[dict]:
    """The registry as rows (id, definition, used in, seen, stages, applies, parameters, status)."""
    return [
        {"id": d.id, "definition": d.definition, "used_in": d.used_in, "seen": d.seen, "stages": d.stages,
         "applies": d.applies, "lost": list(d.lost), "params": d.params, "status": d.status}
        for d in REGISTRY.values()
    ]  # fmt: skip
