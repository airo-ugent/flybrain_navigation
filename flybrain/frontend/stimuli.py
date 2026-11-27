"""D1 gate stimuli on the flyvis lattice: the registered set for gates (a) to (d) with their controls.

The set is declared in ``experiments/D1_gates/stimuli.yaml`` (:class:`D1StimulusConfig`) and built by
:func:`build_set`; every stimulus carries a ``gate``, a ``role`` and, for a control, what it controls.

- (a) drifting sine gratings in a grey-surround aperture (the flyvis wrapper golden's), with static and
  counterphase baselines;
- (b), (c) a looming dark disc with its motion-energy-matched receding (:func:`receding_disc`),
  luminance-matched dimming and motion-energy-matched translating controls;
- (d) full-field panoramas along the horizontal lattice axis, with full-field static and counterphase
  baselines (no grey surround: a deviation from docs/04 section 1.9 item 5, open for the PI).

Hygiene (docs/04 section 1.9 item 5): *luminance* of a frame is ``sum_c (I_c - 0.5)``; *motion energy* is
``sum_c |I_c(k) - I_c(k - 1)|`` (frame 0 against grey), a declared proxy, not an Adelson-Bergen energy.
Grating baselines are not energy matched; :func:`grating_control_hygiene` records by how much. Times are
model time at the flyvis step; angles are in the lattice frame (0 deg along +x, 5.8 deg per column).

Gate (a) on an eye (:class:`EyePath`): the same gratings laid on the sphere around an eye's central column,
seen through the eye sampler or at the column directions, and their central-column DSI readout
(:func:`path_summary`), configured by ``experiments/D1_gates/through_sampler.yaml``
(:class:`ThroughSamplerConfig`); used by scripts/run_d1_stimuli.py --through-sampler and
scripts/render_parity.py.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from flybrain.config import canonical_json, sha256_hex
from flybrain.frontend.eye_sampler import EYES, EyeDirections, SamplerMatrix, render, tangent_deg
from flybrain.frontend.flyvis_wrapper.lattice import LATTICE
from flybrain.frontend.flyvis_wrapper.pin import INTER_COLUMN_DEG, NATIVE_DT_S
from flybrain.frontend.flyvis_wrapper.selectivity import KNOWN_PREFERRED_DEG, dsi, peak_responses
from flybrain.frontend.flyvis_wrapper.stimuli import (
    GREY,
    LatticeStimulus,
    _render,
    _timeline,
    looming_disc,
    sine_grating,
)
from flybrain.provenance.run_card import log

Gate = Literal["a", "b", "c", "d"]
Role = Literal["test", "control"]

# An aperture larger than the lattice (radius 15 columns = 87 deg): full field, no surround.
FULL_FIELD_DEG = 1000.0
# A control counts as motion-energy matched within this fraction of the test's mean per-frame energy.
ENERGY_MATCH_TOL = 0.05


def luminance(frames: np.ndarray) -> np.ndarray:
    """(n_frames,) summed deviation from grey over columns (negative for a dark disc)."""
    return (np.asarray(frames, dtype=np.float64) - GREY).sum(axis=-1)


def motion_energy(frames: np.ndarray) -> np.ndarray:
    """(n_frames,) summed absolute change from the previous frame (frame 0 against grey)."""
    f = np.asarray(frames, dtype=np.float64)
    prev = np.concatenate([np.full_like(f[:1], GREY), f[:-1]], axis=0)
    return np.abs(f - prev).sum(axis=-1)


def stimulus_sha256(stim: LatticeStimulus) -> str:
    """SHA-256 of the float32 frames, the step and the onset frame (registers the stimulus)."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(stim.frames, dtype=np.float32).tobytes())
    h.update(f"{stim.dt!r}|{stim.onset_frame}|{stim.frames.shape}".encode())
    return h.hexdigest()


def surround_mask(aperture_deg: float) -> np.ndarray:
    """True for columns outside the aperture (held at grey)."""
    return np.hypot(*LATTICE.xy.T) * INTER_COLUMN_DEG > aperture_deg


# -- grating baselines and the translating disc ----------------------------------------------------------


def static_grating(
    orientation_deg: float,
    period_deg: float = 30.0,
    contrast: float = 1.0,
    duration_s: float = 2.0,
    pre_s: float = 0.5,
    dt: float = NATIVE_DT_S,
    aperture_deg: float = 12 * INTER_COLUMN_DEG,
) -> LatticeStimulus:
    """A grating at zero speed: the drifting grating's frame 0 held, same luminance and contrast."""
    s = sine_grating(orientation_deg, 0.0, period_deg, contrast, duration_s, pre_s, 0.0, dt, aperture_deg)
    return replace(
        s, params={**s.params, "kind": "static_grating", "orientation_deg": float(orientation_deg)}
    )


def counterphase_grating(
    orientation_deg: float,
    temporal_frequency_hz: float,
    period_deg: float = 30.0,
    contrast: float = 1.0,
    duration_s: float = 2.0,
    pre_s: float = 0.5,
    dt: float = NATIVE_DT_S,
    aperture_deg: float = 12 * INTER_COLUMN_DEG,
) -> LatticeStimulus:
    """A standing grating 0.5 + 0.5 c sin(k p.d) cos(2 pi f t): equal motion towards +d and -d.

    The cosine makes onset show the full-contrast pattern, as the drifting grating does.
    """
    if period_deg < 2 * INTER_COLUMN_DEG:
        raise ValueError(f"period {period_deg} deg is below two columns; it would alias on the lattice")
    if temporal_frequency_hz >= 0.5 / dt:
        raise ValueError(f"temporal frequency {temporal_frequency_hz} Hz is at or above the frame Nyquist")
    times, n_pre, n_stim = _timeline(pre_s, duration_s, 0.0, dt)
    d = np.array([np.cos(np.radians(orientation_deg)), np.sin(np.radians(orientation_deg))])
    k = 2 * np.pi / period_deg
    w = 2 * np.pi * temporal_frequency_hz

    def field_fn(x: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
        if t < 0 or t >= duration_s - 1e-12:
            return np.full_like(x, GREY)
        return GREY + GREY * contrast * np.sin(k * (x * d[0] + y * d[1])) * np.cos(w * t)

    params = {
        "kind": "counterphase_grating",
        "orientation_deg": float(orientation_deg),
        "temporal_frequency_hz": float(temporal_frequency_hz),
        "period_deg": float(period_deg),
        "contrast": float(contrast),
        "aperture_deg": float(aperture_deg),
        "n_stim_frames": int(n_stim),
        "supersample": True,
    }
    return LatticeStimulus(_render(field_fn, times, LATTICE, aperture_deg, True), dt, n_pre, params)


def _disc_frame(centre: np.ndarray, diameter_deg: float, level: float, aperture_deg: float) -> np.ndarray:
    def fn(x: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
        return np.where(np.hypot(x - centre[0], y - centre[1]) <= diameter_deg / 2, level, GREY)

    return _render(fn, np.zeros(1), LATTICE, aperture_deg, True)[0]


def translating_disc(
    reference: LatticeStimulus,
    diameter_deg: float = 25.0,
    direction_deg: float = 0.0,
    offset_deg: float = 0.0,
) -> LatticeStimulus:
    """A fixed-size disc entering the aperture and moving so its motion energy tracks ``reference``.

    The disc starts with its leading edge on the aperture boundary, on the line along ``direction_deg``
    shifted sideways by ``offset_deg``. Each frame it advances by the smallest step (bisection over 0 to
    one diameter, to 1e-3 of a diameter) whose motion energy reaches the reference's; a frame whose
    target one diameter of travel cannot reach is capped and counted (``n_energy_capped``).
    """
    rp = reference.params
    level = float(rp["disc_level"])
    aperture = float(rp["aperture_deg"])
    target = motion_energy(reference.frames)
    d = np.array([np.cos(np.radians(direction_deg)), np.sin(np.radians(direction_deg))])
    side = offset_deg * np.array([-d[1], d[0]])
    on = reference.onset_frame
    frames = np.full_like(reference.frames, GREY)
    pos = np.full(reference.n_frames, np.nan)
    s = -(aperture + diameter_deg / 2)
    prev = np.full(LATTICE.n_columns, GREY, dtype=np.float32)
    capped = 0

    def energy(s_new: float) -> float:
        return float(np.abs(_disc_frame(s_new * d + side, diameter_deg, level, aperture) - prev).sum())

    for k in range(on, reference.n_frames):
        if target[k] > 0:
            lo, hi = 0.0, diameter_deg
            if energy(s + hi) < target[k]:
                capped += 1
            else:
                while hi - lo > 1e-3 * diameter_deg:
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if energy(s + mid) < target[k] else (lo, mid)
            s += hi
        prev = _disc_frame(s * d + side, diameter_deg, level, aperture)
        frames[k] = prev
        pos[k] = s
    params = {
        "kind": "translating_disc",
        "matched_to": rp["kind"],
        "diameter_deg": float(diameter_deg),
        "direction_deg": float(direction_deg),
        "offset_deg": float(offset_deg),
        "disc_level": level,
        "aperture_deg": aperture,
        "path_deg": [None if np.isnan(p) else float(p) for p in pos],
        "n_energy_capped": int(capped),
        "centre_deg": [0.0, 0.0],
    }
    return LatticeStimulus(frames.astype(np.float32), reference.dt, on, params)


def recede_frames(
    loom: np.ndarray, onset: int, loom_sizes: list[float], start_deg: float, disc: np.ndarray
) -> np.ndarray:
    """The receding disc from the loom's frames: the grey lead-in, then the loom's frames after onset
    played backwards, each frame whose size is at least ``start_deg`` replaced by ``disc`` (the disc at
    ``start_deg``). ``loom_sizes`` are the loom's sizes after onset, in loom order; frames may be
    (n, 721) on the lattice or (n, eyes, 721) through the sampler."""
    rev = np.array(loom[onset:][::-1], copy=True)
    rev[np.asarray(loom_sizes, dtype=np.float64)[::-1] >= start_deg] = disc
    return np.concatenate([loom[:onset], rev])


def match_recede(
    loom: np.ndarray, onset: int, loom_sizes: list[float], disc_at: Callable[[float], np.ndarray]
) -> tuple[np.ndarray, dict[str, Any]]:
    """The receding disc energy matched to the loom: same motion energy summed over the trial.

    The rule (PI decision 7, 2026-10-12): the disc keeps the loom's l/|v| course played backwards and
    its contrast; only its starting size is lowered. It appears at a size D (the onset step from grey),
    holds D while the reversed course is above D, then shrinks with it to the loom's first size. D is
    found by bisection between the loom's first and largest size (to 1e-3 of the largest) on the summed
    motion energy against the loom's, and of the two final bracket ends the one nearer the loom's is
    kept (the sampled columns make the sum step in D); if D at the largest size cannot reach the
    loom's, it is capped (flagged).
    The summed energy is monotone in D (the onset step and the shrink both grow with D), so bisection
    holds. ``disc_at(D)`` renders the disc at D in the frames' layout (lattice or sampled columns).
    """
    n = len(loom)

    def frames(d: float) -> np.ndarray:
        return recede_frames(loom, onset, loom_sizes, d, disc_at(d))

    def total(d: float) -> float:
        return float(motion_energy(frames(d).reshape(n, -1)).sum())

    target = float(motion_energy(np.asarray(loom).reshape(n, -1)).sum())
    lo, hi = float(min(loom_sizes)), float(max(loom_sizes))
    step = 1e-3 * hi
    capped = total(hi) < target
    if not capped:
        while hi - lo > step:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if total(mid) < target else (lo, mid)
    d = min((lo, hi), key=lambda x: abs(total(x) - target))
    ratio = total(d) / target
    return frames(d), {"start_deg": d, "energy_total_ratio": ratio, "energy_capped": bool(capped)}


def receding_disc(loom: LatticeStimulus) -> LatticeStimulus:
    """The gate (b) receding disc, energy matched to ``loom`` on the lattice (:func:`match_recede`)."""
    rp = loom.params
    level, ap = float(rp["disc_level"]), float(rp["aperture_deg"])
    centre = np.asarray(rp["centre_deg"], dtype=np.float64)
    on = loom.onset_frame
    sizes = [float(s) for s in rp["size_deg"][on:]]
    frames, rec = match_recede(loom.frames, on, sizes, lambda d: _disc_frame(centre, d, level, ap))
    d = rec["start_deg"]
    params = {
        **rp,
        "kind": "looming_disc_recede",
        "matched_to": rp["kind"],
        "size_deg": [None] * on + [min(s, d) for s in sizes[::-1]],
        "start_size_deg": d,
        "energy_total_ratio": rec["energy_total_ratio"],
        "energy_capped": rec["energy_capped"],
    }
    return LatticeStimulus(frames.astype(np.float32), loom.dt, on, params)


# -- the registered set ---------------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GratingSpec(_Strict):
    period_deg: float = Field(gt=0)
    contrast: float = Field(gt=0, le=1)
    duration_s: float = Field(gt=0)
    directions_deg: tuple[float, ...]
    speeds_deg_s: tuple[float, ...]
    control_orientations_deg: tuple[float, ...]

    @model_validator(mode="after")
    def _controls_have_tests(self) -> GratingSpec:
        # grating_control_hygiene sets each control against the drifting gratings along its orientation
        missing = set(self.control_orientations_deg) - set(self.directions_deg)
        if missing:
            raise ValueError(f"control_orientations_deg {sorted(missing)} are not among directions_deg")
        return self


class PanoramaSpec(_Strict):
    period_deg: float = Field(gt=0)
    contrast: float = Field(gt=0, le=1)
    duration_s: float = Field(gt=0)
    directions_deg: tuple[float, ...]
    speeds_deg_s: tuple[float, ...]


class LoomSpec(_Strict):
    l_over_v_s: tuple[float, ...]
    start_deg: float = Field(gt=0)
    max_deg: float = Field(gt=0)
    hold_s: float = Field(ge=0)
    centre_deg: tuple[float, float]
    disc_level: float = Field(ge=0, le=1)
    translate_diameter_deg: float = Field(gt=0)
    translate_direction_deg: float


class Readouts(_Strict):
    """flyvis cell types shown and summarised per gate (docs/05 sections 2.5 and 3.2)."""

    direction_selective: tuple[str, ...]
    lplc2_feed: tuple[str, ...]
    lc4_feed: tuple[str, ...]
    lc4_feed_candidates: tuple[str, ...]


class MovieSpec(_Strict):
    fps: float = Field(gt=0)
    size: tuple[int, int]
    stimuli: tuple[str, ...]


class D1StimulusConfig(_Strict):
    """``experiments/D1_gates/stimuli.yaml``."""

    run_id: str = Field(pattern=r"^[A-Za-z0-9._-]+$")
    experiment: str
    mlflow_experiment: str
    dt_s: float
    pre_s: float = Field(ge=0)
    aperture_columns: float = Field(gt=0)
    gratings: GratingSpec
    panoramas: PanoramaSpec
    looms: LoomSpec
    readouts: Readouts
    dsi_threshold_fraction: float = Field(gt=0, le=1)
    dsi_skip_s: float = Field(ge=0)
    reference_golden: str
    movies: MovieSpec

    @model_validator(mode="after")
    def _native_step(self) -> D1StimulusConfig:
        if abs(self.dt_s - NATIVE_DT_S) > 1e-12:
            raise ValueError(f"dt_s {self.dt_s} differs from the flyvis native step {NATIVE_DT_S}")
        for key, spec in (("gratings", self.gratings), ("panoramas", self.panoramas)):
            # the hygiene window (frames after the onset frame) must not be empty
            if round(spec.duration_s / self.dt_s) < 2:
                raise ValueError(f"{key}.duration_s {spec.duration_s} gives fewer than two frames at dt_s")
        return self

    @property
    def aperture_deg(self) -> float:
        return self.aperture_columns * INTER_COLUMN_DEG

    def config_hash(self) -> str:
        """SHA-256 of the canonical JSON of the resolved config (as flybrain.config.RunConfig)."""
        return sha256_hex(canonical_json(self.model_dump(mode="json")))

    @classmethod
    def from_yaml(cls, path: str | Path) -> D1StimulusConfig:
        with open(path, encoding="utf-8") as fh:
            return cls.model_validate(yaml.safe_load(fh))


def _tag(
    stim: LatticeStimulus, name: str, gate: Gate, role: Role, controls: str | None, **extra: Any
) -> LatticeStimulus:
    params = {**stim.params, **extra, "name": name, "gate": gate, "role": role, "controls": controls}
    params["luminance"] = luminance(stim.frames).round(6).tolist()
    params["motion_energy"] = motion_energy(stim.frames).round(6).tolist()
    return replace(stim, params=params)


def _fmt(x: float) -> str:
    return f"{x:g}".replace("-", "m").replace(".", "p")


def grating_name(direction_deg: float, speed_deg_s: float) -> str:
    return f"a_grating_d{_fmt(direction_deg)}_v{_fmt(speed_deg_s)}"


def panorama_name(direction_deg: float, speed_deg_s: float) -> str:
    return f"d_panorama_d{_fmt(direction_deg)}_v{_fmt(speed_deg_s)}"


def build_set(cfg: D1StimulusConfig) -> dict[str, LatticeStimulus]:
    """Every registered stimulus by name, in a fixed order (gate a, d, then b/c per l/|v|)."""
    out: dict[str, LatticeStimulus] = {}
    ap, pre, dt = cfg.aperture_deg, cfg.pre_s, cfg.dt_s
    for gate, spec, ap_g, namer in (
        ("a", cfg.gratings, ap, grating_name),
        ("d", cfg.panoramas, FULL_FIELD_DEG, panorama_name),
    ):
        common = {"period_deg": spec.period_deg, "contrast": spec.contrast, "duration_s": spec.duration_s,
                  "pre_s": pre, "dt": dt, "aperture_deg": ap_g}  # fmt: skip
        full = {"full_field": True} if gate == "d" else {}
        for d in spec.directions_deg:
            for v in spec.speeds_deg_s:
                s = sine_grating(d, v, **common)
                extra = {"kind": "panorama", **full} if full else {}
                out[namer(d, v)] = _tag(s, namer(d, v), gate, "test", None, **extra)
        tests = "a_gratings" if gate == "a" else "d_panoramas"
        orients = spec.control_orientations_deg if gate == "a" else spec.directions_deg[:1]
        for o in orients:
            name = f"{gate}_static_o{_fmt(o)}"
            out[name] = _tag(static_grating(o, **common), name, gate, "control", tests, **full)
            for v in spec.speeds_deg_s:
                name = f"{gate}_counterphase_o{_fmt(o)}_v{_fmt(v)}"
                s = counterphase_grating(o, v / spec.period_deg, **common)
                out[name] = _tag(s, name, gate, "control", f"{tests}_v{_fmt(v)}", **full)

    lm = cfg.looms
    for lv in lm.l_over_v_s:
        kw: dict[str, Any] = {"l_over_v_s": lv, "start_deg": lm.start_deg, "max_deg": lm.max_deg,
                              "hold_s": lm.hold_s, "centre_deg": lm.centre_deg, "disc_level": lm.disc_level,
                              "pre_s": pre, "dt": dt, "aperture_deg": ap}  # fmt: skip
        tag = f"lv{_fmt(lv * 1000)}ms"
        loom = looming_disc("loom", **kw)
        test = f"bc_loom_{tag}"
        out[test] = _tag(loom, test, "b", "test", None)
        out[f"bc_recede_{tag}"] = _tag(receding_disc(loom), f"bc_recede_{tag}", "b", "control", test)
        tr = translating_disc(loom, lm.translate_diameter_deg, lm.translate_direction_deg)
        out[f"bc_translate_{tag}"] = _tag(
            tr, f"bc_translate_{tag}", "b", "control", test, centre_deg=list(lm.centre_deg)
        )
        out[f"bc_dim_{tag}"] = _tag(looming_disc("dim", **kw), f"bc_dim_{tag}", "b", "control", test)
    return out


# -- readout helpers (pure numpy on flyvis responses) ----------------------------------------------------


def outward_weights(
    types: tuple[str, ...], centre_deg: tuple[float, float] = (0.0, 0.0), inward: bool = False
) -> np.ndarray:
    """(n_types, 721) weights max(0, cos(phi_c - theta_type)), phi_c the outward direction of column c.

    A declared proxy of LPLC2's dendritic sampling; columns within half a column of the centre get 0.
    ``inward=True`` weights motion towards the centre, the opponent term LPi neurons are thought to supply
    (docs/05 section 2.5). Types must be T4x/T5x.
    """
    xy = LATTICE.xy_deg - np.asarray(centre_deg, dtype=np.float64)
    phi = np.arctan2(xy[:, 1], xy[:, 0])
    w = np.empty((len(types), LATTICE.n_columns))
    for i, t in enumerate(types):
        if not (t.startswith(("T4", "T5")) and t[-1] in KNOWN_PREFERRED_DEG):
            raise ValueError(f"{t} is not a T4/T5 subtype")
        c = np.cos(phi - np.radians(KNOWN_PREFERRED_DEG[t[-1]]))
        w[i] = np.clip(-c if inward else c, 0.0, None)
    w[:, np.hypot(xy[:, 0], xy[:, 1]) < 0.5 * INTER_COLUMN_DEG] = 0.0
    return w


def baseline_delta(trace: np.ndarray, onset_frame: int) -> np.ndarray:
    """Subtract the last pre-onset frame (the grey steady state) along axis -2 (frames)."""
    if onset_frame < 1:
        raise ValueError("needs at least one grey frame before onset")
    return trace - trace[..., onset_frame - 1 : onset_frame, :]


def lplc2_feed_map(dv: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """dv (n_types, n_frames, 721) -> (n_frames, 721) outward-weighted rectified increase."""
    return np.einsum("tfc,tc->fc", np.clip(np.nan_to_num(dv), 0.0, None), weights)


def lc4_feed_map(dv: np.ndarray) -> np.ndarray:
    """dv (n_types, n_frames, 721) -> (n_frames, 721) mean rectified increase over the types."""
    return np.nanmean(np.clip(dv, 0.0, None), axis=0)


def field_sum(maps: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """(n_frames, 721) -> (n_frames,) summed over the columns in ``mask`` (all if None)."""
    m = np.nan_to_num(maps)
    return m.sum(axis=-1) if mask is None else m[:, mask].sum(axis=-1)


# -- hygiene of the grating controls ---------------------------------------------------------------------


def _window(stim: LatticeStimulus) -> slice:
    """Stimulus frames after the onset frame (the onset jump from grey is common to test and control)."""
    return slice(stim.onset_frame + 1, stim.onset_frame + int(stim.params["n_stim_frames"]))


def luminance_modulation(stim: LatticeStimulus) -> float:
    """Half the peak-to-peak summed luminance in the stimulus window, as a fraction of the aperture mean."""
    lum = luminance(stim.frames)[_window(stim)]
    n_cols = int((~surround_mask(float(stim.params["aperture_deg"]))).sum())
    return float((lum.max() - lum.min()) / 2.0 / (GREY * n_cols))


def control_ratios(control: LatticeStimulus, test: LatticeStimulus) -> dict[str, Any]:
    """Motion energy and luminance modulation of ``control`` against ``test`` over the stimulus window."""
    ec, et = motion_energy(control.frames)[_window(control)], motion_energy(test.frames)[_window(test)]
    mean_ratio = float(ec.mean() / et.mean()) if et.mean() > 0 else float("nan")
    return {
        "energy_mean_ratio": mean_ratio,
        "energy_peak_ratio": float(ec.max() / et.max()) if et.max() > 0 else float("nan"),
        "energy_mean": float(ec.mean()),
        "test_energy_mean": float(et.mean()),
        "luminance_modulation": luminance_modulation(control),
        "test_luminance_modulation": luminance_modulation(test),
        "motion_energy_matched": bool(np.isfinite(mean_ratio) and abs(mean_ratio - 1) <= ENERGY_MATCH_TOL),
    }


def grating_control_hygiene(
    cfg: D1StimulusConfig, stims: dict[str, LatticeStimulus]
) -> dict[str, dict[str, Any]]:
    """Each static and counterphase control of gates (a) and (d) against the drifting gratings it accompanies.

    A counterphase control along o at speed v is set against the drifting grating in direction o at v; a
    static control along o against those in direction o at every speed. Returns control name ->
    {"against": {test name: :func:`control_ratios`}, "summary": text}.
    """
    out: dict[str, dict[str, Any]] = {}
    for name, st in stims.items():
        kind = st.params["kind"]
        if kind not in ("static_grating", "counterphase_grating"):
            continue
        gate = st.params["gate"]
        o = float(st.params["orientation_deg"])
        spec, namer = (cfg.gratings, grating_name) if gate == "a" else (cfg.panoramas, panorama_name)
        speeds = [v for v in spec.speeds_deg_s if kind == "static_grating" or name.endswith(f"_v{_fmt(v)}")]
        against = {namer(o, v): control_ratios(st, stims[namer(o, v)]) for v in speeds}
        pct = f"{100 * np.nanmean([r['energy_mean_ratio'] for r in against.values()]):.0f}%"
        lum = max(r["test_luminance_modulation"] for r in against.values())
        label = "static" if kind == "static_grating" else "counterphase"
        out[name] = {
            "against": against,
            "summary": (
                f"{label}: {pct} of the drifting grating's motion energy, not matched; luminance modulation "
                f"{100 * luminance_modulation(st):.1f}% vs {100 * lum:.1f}% for the drifting grating"
            ),
        }
    return out


# -- gate (a) on an eye: world gratings through the eye sampler or at the column directions ------------
#
# A drifting grating 0.5 + A sin(k p.d - w t) is 0.5 + cos(w t) S - sin(w t) C, with S and C its sine and
# cosine phases. Rendering and sampling are linear, so two renders per orientation and eye give every
# frame exactly (frame locked); a few frames are rendered one at a time as a check (quadrature_check).
# The direct path evaluates S and C at the column directions instead: against it, the sampler path's
# ratio is the sampler's effect alone; the direct path against the lattice is the effect of the
# directions (spacing and rotation in column units). On the analytic directions the direct path differs
# from the lattice only by the lattice's 19-point anti-aliasing.

EDGE_TOL_DEG = 1e-6  # columns exactly on the aperture edge (12 columns) count as inside, as on the lattice


def grating_field(
    frame: np.ndarray, orientation_deg: float, cfg: D1StimulusConfig
) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """d -> (A, phase): the world grating is 0.5 + A sin(phase - w t), A = 0.5 c inside the aperture."""
    g = cfg.gratings
    th = np.radians(orientation_deg)
    k = 2.0 * np.pi / g.period_deg

    def fn(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy = tangent_deg(d, frame)
        inside = np.hypot(xy[:, 0], xy[:, 1]) <= cfg.aperture_deg + EDGE_TOL_DEG
        return np.where(inside, GREY * g.contrast, 0.0), k * (xy[:, 0] * np.cos(th) + xy[:, 1] * np.sin(th))

    return fn


def quadrature_scenes(frame: np.ndarray, orientation_deg: float, cfg: D1StimulusConfig) -> tuple[Any, Any]:
    """The sine and cosine phase scenes (deviation from grey) of the world grating."""
    fld = grating_field(frame, orientation_deg, cfg)

    def s_scene(d: np.ndarray) -> np.ndarray:
        amp, ph = fld(d)
        return amp * np.sin(ph)

    def c_scene(d: np.ndarray) -> np.ndarray:
        amp, ph = fld(d)
        return amp * np.cos(ph)

    return s_scene, c_scene


def drive(st: LatticeStimulus) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame coefficients (a, b) of the sine and cosine phases: frame = 0.5 + a S + b C.

    Drifting and static gratings: a = cos(w t), b = -sin(w t) (static: w = 0); counterphase: a = cos(w t),
    b = 0. Both are 0 outside the stimulus window (grey lead-in), as the lattice stimuli are.
    """
    pr = st.params
    t = st.time
    on = (t > -1e-9) & (t < pr["n_stim_frames"] * st.dt - 1e-9)
    w = 2.0 * np.pi * float(pr.get("temporal_frequency_hz", 0.0))
    a = np.where(on, np.cos(w * t), 0.0)
    b = np.zeros_like(a) if pr["kind"] == "counterphase_grating" else np.where(on, -np.sin(w * t), 0.0)
    return a, b


def orientation_of(st: LatticeStimulus) -> float:
    pr = st.params
    return float(pr["orientation_deg"] if "orientation_deg" in pr else pr["direction_deg"])


@dataclass
class EyePath:
    """A direction set and an eye, seen through the sampler ``sm`` or, with ``sm`` None, without it.

    Without the sampler the scene is evaluated at the column directions and every column with a direction
    counts as covered. ``quad`` holds the sampled sine and cosine phases per orientation.
    """

    directions: str
    eye: str
    dirs: EyeDirections
    frame: np.ndarray
    sm: SamplerMatrix | None = None
    cams: tuple[Any, ...] = ()
    supersample: int = 1
    quad: dict[float, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.directions}{'' if self.sm is not None else '-direct'}.{self.eye}"

    @property
    def index(self) -> int:
        return EYES.index(self.eye)

    @property
    def covered(self) -> np.ndarray:
        if self.sm is None:
            return np.asarray(self.dirs.valid[self.index], dtype=bool)
        return self.sm.covered[self.index]

    def columns(self, scene: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """(721,) ``scene`` (deviation from grey) on this path; 0 where no column is reached."""
        e = self.index
        if self.sm is None:
            v = np.zeros(LATTICE.n_columns)
            v[self.covered] = scene(np.asarray(self.dirs.dirs[e][self.covered], dtype=np.float64))
            return v
        v = self.sm.sample(render(scene, self.cams, self.supersample))[e].copy()
        v[~self.covered] = 0.0
        return v


def render_quadratures(path: EyePath, cfg: D1StimulusConfig, orientations: list[float]) -> None:
    """Sample the sine and cosine phases of every orientation on ``path`` (in place)."""
    for o in orientations:
        s_scene, c_scene = quadrature_scenes(path.frame, o, cfg)
        path.quad[o] = (path.columns(s_scene), path.columns(c_scene))


def world_stimulus(st: LatticeStimulus, path: EyePath) -> LatticeStimulus:
    """The lattice stimulus ``st`` as seen on ``path`` (same timeline and params)."""
    s, c = path.quad[orientation_of(st)]
    a, b = drive(st)
    frames = GREY + a[:, None] * s[None] + b[:, None] * c[None]
    params = {k: v for k, v in st.params.items() if k not in ("luminance", "motion_energy")}
    params["path"] = (
        f"eye sampler, {path.directions} directions, eye {path.eye}"
        if path.sm is not None
        else f"no sampler, grating at the {path.directions} column directions, eye {path.eye}"
    )
    params["aperture"] = "world angle around the eye's central column"
    return LatticeStimulus(np.clip(frames, 0.0, 1.0).astype(np.float32), st.dt, st.onset_frame, params)


class SamplerMovieSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    directions: Literal["eyemap", "analytic"]
    eye: Literal["R", "L"]
    fps: float = Field(gt=0)
    size: tuple[int, int]
    stimuli: tuple[str, ...]


class ThroughSamplerConfig(BaseModel):
    """``experiments/D1_gates/through_sampler.yaml``: gate (a) through the eye sampler."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(pattern=r"^[A-Za-z0-9._-]+$")
    stimuli_config: str
    directions: tuple[Literal["eyemap", "analytic"], ...]
    eyes: tuple[Literal["R", "L"], ...]
    direct: tuple[Literal["eyemap", "analytic"], ...]  # direction sets also run without the sampler
    supersample: int = Field(ge=1)
    fwhm_deg: float = Field(gt=0)
    centre_region_hex_radius: int = Field(ge=0)
    check_frames: tuple[int, ...]
    figure_frame: int = Field(ge=0)
    movies: SamplerMovieSpec

    @model_validator(mode="after")
    def _non_empty(self) -> ThroughSamplerConfig:
        if not self.directions or not self.eyes:
            raise ValueError("directions and eyes must not be empty")
        if any(len(set(x)) != len(x) for x in (self.directions, self.eyes, self.direct)):
            raise ValueError("directions, eyes and direct must not repeat")
        return self

    @property
    def primary(self) -> str:
        """The path gate (a) is read on: the first direction set and the first eye."""
        return f"{self.directions[0]}.{self.eyes[0]}"

    @classmethod
    def from_yaml(cls, path: str | Path) -> ThroughSamplerConfig:
        with open(path, encoding="utf-8") as fh:
            return cls.model_validate(yaml.safe_load(fh))


# -- gate (a) readout ---------------------------------------------------------------------------------


def run_frontend(
    fe: Any, stims: dict[str, LatticeStimulus], keep: tuple[str, ...], timing: list[dict[str, float]]
) -> dict[str, np.ndarray]:
    """name -> (n_keep_types, n_frames, 721) float32 voltages; stimuli of equal length run 8 at a time.

    ``timing`` receives one record per flyvis call: wall seconds, stimuli in the batch, model seconds.
    """
    out: dict[str, np.ndarray] = {}
    by_len: dict[int, list[str]] = {}
    for n, s in stims.items():
        by_len.setdefault(s.n_frames, []).append(n)
    slots = [fe.cell_types.index(t) for t in keep]
    for names in by_len.values():
        for i in range(0, len(names), 8):
            chunk = names[i : i + 8]
            t0 = time.perf_counter()
            r = fe.run(np.stack([stims[n].frames for n in chunk]))
            wall = time.perf_counter() - t0
            for j, n in enumerate(chunk):
                out[n] = np.ascontiguousarray(np.moveaxis(r.data[j][:, slots, :], 1, 0))
            model_s = stims[chunk[0]].n_frames * stims[chunk[0]].dt
            timing.append({"wall_s": wall, "n_stimuli": float(len(chunk)), "model_s": model_s})
            log(f"  flyvis: {len(chunk)} stimuli x {r.data.shape[1]} frames in {wall:.1f} s")
    return out


def grating_dsi(
    cfg: D1StimulusConfig, stims: dict[str, LatticeStimulus], volts: dict[str, np.ndarray], dt_s: float
) -> dict[str, np.ndarray]:
    """Peak responses and DSI at every column: peaks (type, dir, speed, col), dsi and pref (type, speed, col).

    volts[name] is (n_types, n_frames, 721) for the direction-selective types in readout order.
    """
    g = cfg.gratings
    dirs, speeds = g.directions_deg, g.speeds_deg_s
    s0 = stims[grating_name(dirs[0], speeds[0])]
    tr = np.stack([[volts[grating_name(d, v)] for v in speeds] for d in dirs])  # (dir, speed, type, f, col)
    tr = np.moveaxis(tr, (2, 4), (0, 3))  # (type, dir, speed, col, frame)
    peaks = peak_responses(tr, s0.onset_frame, s0.params["n_stim_frames"], dt_s, cfg.dsi_skip_s)
    d_val, d_pref = dsi(np.moveaxis(peaks, 1, -1), dirs)  # (type, speed, col)
    return {"peaks": peaks, "dsi": d_val, "pref": d_pref}


def path_summary(
    tab: dict[str, np.ndarray],
    cfg: D1StimulusConfig,
    stims: dict[str, LatticeStimulus],
    volts: dict[str, np.ndarray],
    dt_s: float,
) -> dict[str, Any]:
    """Central-column DSI (the wrapper-golden readout) and the preferred peak against the baselines."""
    types, speeds, dirs = (
        cfg.readouts.direction_selective,
        cfg.gratings.speeds_deg_s,
        cfg.gratings.directions_deg,
    )
    c = LATTICE.central_index
    d_c = tab["dsi"][:, :, c]  # (type, speed)
    avg = d_c.mean(axis=1)
    s0 = stims[grating_name(dirs[0], speeds[0])]

    def peak(name: str, i: int) -> float:
        return float(peak_responses(volts[name][i, :, c], s0.onset_frame, s0.params["n_stim_frames"], dt_s))

    ctrl: dict[str, Any] = {}
    for i, t in enumerate(types):
        o = f"o{(0.0 if t[-1] in 'ab' else 90.0):g}"
        st = peak(f"a_static_{o}", i)
        row = {}
        for j, v in enumerate(speeds):
            k = int(np.argmax(tab["peaks"][i, :, j, c]))
            pk = float(tab["peaks"][i, k, j, c])
            cp = peak(f"a_counterphase_{o}_v{v:g}", i)
            row[f"{v:g}"] = {
                "preferred_peak": pk,
                "null_peak": float(tab["peaks"][i, (k + len(dirs) // 2) % len(dirs), j, c]),
                "static_peak": st,
                "counterphase_peak": cp,
                "above_both_controls": bool(pk > max(st, cp)),
            }
        ctrl[t] = row
    per_speed = {f"{v:g}": j for j, v in enumerate(speeds)}
    return {
        "dsi": {t: {v: float(d_c[i, j]) for v, j in per_speed.items()} for i, t in enumerate(types)},
        "speed_averaged_dsi": dict(zip(types, map(float, avg), strict=True)),
        "preferred_deg": {
            t: {v: float(tab["pref"][i, j, c]) for v, j in per_speed.items()} for i, t in enumerate(types)
        },
        "median_speed_averaged_dsi": float(np.median(avg)),
        "controls": ctrl,
    }
