# D1 gates: stimuli on the flyvis lattice

Protocol: [docs/04 section 2, E1](../../docs/04-experiment-protocols.md#e1-engine-shiu-replication-and-d1-circuit-validation-gate),
gate rows (a) to (d), and the stimulus hygiene of docs/04 section 1.9 item 5. Pass criteria are defined
there and nowhere else; the front end is docs/05 section 2 and the layout docs/06.

## Config

| File | What | Schema |
|---|---|---|
| `stimuli.yaml` | The registered D1 stimulus set on the 721-column lattice at the flyvis step (20 ms), with the readout cell types and the movie list | `flybrain.frontend.stimuli.D1StimulusConfig` |
| `through_sampler.yaml` | Gate (a) through the eye sampler: direction sets, eyes, render supersampling, kernel FWHM, secondary readout region, movie list | `ThroughSamplerConfig` in `flybrain/frontend/stimuli.py` |

## Stimuli (`flybrain/frontend/stimuli.py`)

| Gate | Test stimulus | Controls |
|---|---|---|
| (a) T4/T5 DSI | drifting sine gratings, 8 directions x 15/30/60 deg/s, 30 deg period, contrast 1, inside a 12-column aperture (the flyvis wrapper golden's gratings) | null direction (same frames, mirrored: matched luminance and motion energy); static grating; counterphase grating (both directions at once) |
| (b), (c) loom | dark disc expanding at l/\|v\| = 40 ms from 5 to 60 deg, then held 0.2 s | receding disc (time-reversed); dimming disc (luminance matched frame by frame); translating 25 deg disc (motion energy matched frame by frame) |
| (d) rotating panoramas | full-field gratings along the horizontal lattice axis, both directions, three speeds | full-field static and counterphase gratings |

Every stimulus is frame locked (one frame per 20 ms step, sample-and-hold, 19 sub-points per column),
has a grey lead-in of 0.5 s and, except the full-field panoramas, a fixed grey surround. Luminance is the
summed deviation from grey over columns; motion energy is the summed absolute frame-to-frame change (a
declared proxy). Each stimulus is registered by the SHA-256 of its frames (`stimuli.json` per run).

## Running

```bash
export PATH=$HOME/.local/bin:$PATH
scripts/polite_run.sh -c 16 -m 64G -- uv run --frozen --extra frontend python -I \
    scripts/run_d1_stimuli.py --config experiments/D1_gates/stimuli.yaml
# options: --run NAME, --movies config|all|none, --movie NAME (repeatable), --no-mlflow
```

About 40 s of flyvis on CPU for the 46 stimuli and 5 to 9 s per movie. Outputs:

- `data/figures/D1_gates/<run>/`: `a_dsi_per_type`, `a_tuning_per_direction`, `a_timecourses`,
  `d_panorama_responses`, `bc_loom_timecourses_lv40ms`, `bc_hygiene_lv40ms` (light and `.dark`, PNG and SVG);
- `data/animations/D1_gates/<run>/<stimulus>.mp4`: stimulus on the lattice | T4a-d and T5a-d voltage
  change | LPLC2-feed and LC4-feed proxy maps, with both proxies summed over the aperture beneath;
- `data/derived/D1_gates/<run>/results.yaml` and `stimuli.json`;
- MLflow experiment `D1-stimuli` (all of the above, metrics per DSI, asymmetry and loom ratio).

## Readouts and what they are not

- **(a)** is computed as in the wrapper golden (central column, peak rectified voltage after a 0.5 s onset
  skip, vector-sum DSI) and compared with 0.8 x the golden's median speed-averaged DSI. Here the gratings
  are put on the lattice directly; the gate proper runs them through the eye sampler (not built yet).
- **(b)/(c) proxies.** LPLC2 and LC4 are core (L2) neurons, so the front end can only show what feeds them
  (docs/05 section 3.2: LPLC2 from T4/T5, LC4 from lobula columnar input). The *LPLC2-feed proxy* sums
  rectified T4/T5 voltage increases weighted by how well each subtype's preferred direction points away
  from the disc centre; the *opponent* variant subtracts the inward-weighted sum, a stand-in for the LPi
  inhibition flyvis lacks (docs/05 section 2.5). The *LC4-feed proxy* is the mean rectified increase of
  the Tm and TmY types (docs/05 section 2.5); T2, T2a and T3 are listed as candidates only. None of these
  is gate (b) or (c).
- **(d)** is front-end only: one eye cannot tell rotation from translation, and the DNa01/DNa02
  asymmetry and the LPTC sub-check need the core.

## Gate (a) status and open decisions (2026-10-07)

- The run does not decide gate (a). Its reference, `tests/golden/goldens/flyvis/grating_t4t5.npz`, is the
  wrapper's own golden: the same code, the same stimuli and the same member, so the run reproduces it
  exactly (max |dDSI| = 0.000). The run reports `golden_reproduced` (MLflow metric
  `a.golden_reproduced`), not a pass; the dashed line at 0.8 x the golden median is labelled as the
  threshold that would apply if the golden were the flyvis reference. Gate (a) needs the eye sampler
  and an independent flyvis reference. **Open for the PI (dated 2026-10-07):** what "the flyvis
  reference" of docs/04 E1 row (a) is: the published Lappalainen et al. 2024 DSI values, or a wrapper
  golden registered at D1.
- Grating controls are baselines, not matched controls (docs/04 section 1.9 item 5). The counterphase
  grating carries 58 to 65% of the drifting grating's motion energy (mean per frame after onset), the
  static grating none; the drifting grating's summed luminance modulates by 1.8 to 2.9% of the aperture
  mean, both controls by 0. The ratios are in `stimuli.json` (key `hygiene`), in `results.yaml`
  (`control_hygiene`) and in the titles of `a_timecourses` and `d_panorama_responses`. For DSI the
  matched control is the mirrored null direction.
- **Open for the PI (dated 2026-10-07):** gate (d) panoramas are full field, with no fixed grey
  surround, a deviation from docs/04 section 1.9 item 5. Accept it (a rotating panorama fills the
  field) or add a surround.
- Each run writes `run_card.yaml` (identity and provenance; config hash of the D1 config, engine the
  flyvis member, dt 20 ms) beside `results.yaml`, logs it to MLflow with the card's tags, and records
  the flyvis qRTF (wall s per model s, per batch call and per stimulus). There is no input map yet
  (lattice direct). The run card schema has no front-end subset; qRTF lives in results and metrics.

## Gate (a) through the eye sampler (`--through-sampler`, added 2026-10-07)

docs/04 E1 row (a) reads "T4/T5 direction selectivity through our sampler". This mode takes the gate (a)
gratings and controls of `stimuli.yaml` (24 drifting gratings, 2 static, 6 counterphase), lays them on
the sphere around each eye's central column, renders them through the four fisheye models
(`flybrain.frontend.eye_sampler.render`, scene at infinity) and samples them onto the lattice with W
(`cached_sampler`). It then runs the pinned member on CPU and compares the DSI per type with the same
gratings put on the lattice directly.

```bash
scripts/polite_run.sh -c 16 -m 64G -- uv run --frozen --extra frontend python -I \
    scripts/run_d1_stimuli.py --through-sampler --sampler-config experiments/D1_gates/through_sampler.yaml
# options as above: --run NAME, --movies config|all|none, --movie NAME, --no-mlflow
```

The run takes about 3 minutes: renders 2 s per path, flyvis about 120 s for 224 stimuli (lattice, four
sampler paths, two direct paths), and each movie about 12 s.

- **World gratings.** The lattice-frame grating 0.5 + 0.5 c sin(k (x cos a + y sin a) - w t) is defined
  on the sphere with (x, y) the azimuthal equidistant coordinates (deg) around the eye's central-column
  direction. +x is anterior (horizontal, forward for both eyes) and +y is dorsal, which are flyvis'
  lattice axes. Period, speed and the 12-column aperture (69.6 deg) are angles, with grey (0.5) outside.
  With the analytic placeholder directions this is exactly the inverse of the column placement.
- **Frames.** Rendering and sampling are linear, so every frame is 0.5 + cos(w t) S - sin(w t) C. Here S
  and C are the rendered and sampled sine and cosine phases (two renders per orientation and eye), and
  frames are locked to the 20 ms step. A few frames are rendered and sampled one at a time as a check
  (`quadrature_check` in results.yaml).
- **Paths.** The eye-map directions (the gate reading; GPL data used at run time only) and the analytic
  placeholder (a control that isolates the kernel). Each runs for eye R (the gate reading) and eye L.
- **Direct paths** (`direct: [eyemap]`, keys `eyemap-direct.R`, `eyemap-direct.L`). The same world
  gratings point-sampled at the eye-map column directions, with no render and no W. Against them the
  sampler path's ratio (`gate_a.paths.<path>.against_direct`, `gate_a.sampler_effect`) is the sampler's
  effect alone. The direct path's own ratio against the lattice is the effect of the directions: the eye
  map is about 4.4 deg per column at the centre against flyvis' 5.8 deg, so the same grating has a
  different period and speed in column units. The two ratios multiply to the ratio against the lattice.
  On the analytic directions a direct path equals the lattice gratings without the lattice's 19-point
  anti-aliasing (unit test).
- **Readout.** As in the wrapper golden: central column, peak rectified voltage after a 0.5 s skip, and
  vector-sum DSI averaged over the three speeds. The gate number is the ratio of medians over the eight
  types (sampler median / lattice-direct median) against 0.8. Also reported: the median of per-type
  ratios, a centre-region median (covered columns within hex radius 2), preferred-direction shifts,
  and controls (preferred peak above the static and counterphase baselines).
- **Reference: open for the PI.** Either the lattice-direct DSI of the same member on the same gratings,
  or the same directions without the sampler. Both ratios are reported; the top-level
  `gate_a.ratio_of_medians` and `meets_fraction` stay those against the lattice. Run
  d1-sampler-20261007-1420: eyemap.R 1.084 against the lattice, 0.999 against eyemap-direct.R (sampler
  alone), eyemap-direct.R 1.086 against the lattice; analytic.R 1.002. T5b, T5c and T5d (2.02, 1.66,
  1.63 against the lattice) are 1.04, 0.98 and 0.99 against the direct path, so their inflation is
  the directions', not the sampler's.
- **Coverage.** results.yaml `coverage.<path>` gives the following:
  - the centre column's direction, coverage and camera weights;
  - the columns inside the world aperture, and those covered or unreached (index, u, v, azimuth,
    elevation, coverage);
  - the dominant camera per column and the feathered columns;
  - the W weight share and the pixels used per camera;
  - the lattice spacing and rotation at the centre;
  - the sampler hashes (W, calibration, directions).

Outputs:

- `data/figures/D1_gates/<run>/`, in light and dark:
  - `a_sampler_dsi`: DSI per type for each path, the per-type ratio against the lattice, and the
    per-type ratio of each sampler path against its direct path, each against 0.8;
  - `a_sampler_tuning`: polar tuning at 30 deg/s for the lattice, eye-map R and analytic R paths;
  - `a_sampler_stimulus_<path>`: the world stimulus with seams, the aperture and unreached columns,
    then the column-to-camera map, the sampled lattice, lattice direct, and the difference.
- `data/animations/D1_gates/<run>/sampler_<stimulus>.mp4`, laid out as stimulus | sampled lattice |
  T4/T5 responses:
  - the world stimulus and the four fisheye images;
  - the sampled lattice and lattice direct;
  - T4a-d and T5a-d maps, with central-column traces through the sampler (solid) and lattice direct
    (dashed).
- `data/derived/D1_gates/<run>/results.yaml`, `stimuli.json` and `run_card.yaml`. The run card's config is
  both YAML files and its hash covers both.
- MLflow experiment `D1-stimuli`, tagged `mode=through-sampler`, with the W, directions and calibration
  hashes as `input_map.*` tags.

Not modelled here:

- the luminance stage of docs/05 2.4 (W takes linear luminance in [0, 1]);
- measured body masks (the placeholder is all-visible);
- parallax (the scene is at infinity);
- the male-cns direction check of docs/05 2.2.

Eye-map-derived outputs stay under data/ and are never committed.
