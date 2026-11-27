# WP2: full re-render coverage and the render parity check (2026-10-09)

Status: docs/04 section 1.9 item 7c coverage (ego-motion-only re-render of every nominal episode, T4.7 on
every room) and the parity check docs/06 3.2 asks for ("a WP2 parity check may lower the render
resolution if the column outputs stay the same"). **No gate, no registered value.** Builds on
wp2-twin-campaign.md (same twin, rooms, conditions; Isaac Sim 6.1.0 with Isaac Lab 3.0.0-EA, GPU 0,
headless). Stand-ins for open PI decisions in force: placeholder field set, all-visible body masks, zero
arm pose, HM-c coupling-preserving saturation, walking speeds 0.8 to 1.5 m/s, 64 samples per pixel for
campaigns, Rec. 709 luminance; the parity criterion below is a stand-in.

## What exists

| Path | Runs in | What |
|---|---|---|
| `sim/sensors/fisheye.py` | both | `eye_cameras(doc, scale)`: the map's cameras at an integer multiple of 240 x 150 (pixel centres as `FisheyeModel.downsampled`; at scale 2 equal to the sampler builder's `base_cameras(4)`, tested); `sees(cam, points)`: points inside a camera's image (lens model, no occlusion) |
| `sim/tasks/t1_batch.py` | Isaac Lab | `--scale 2` renders the eyes at 480 x 300; `--still F`: robots held at their start poses, F frame pairs per phase (people parked, frozen at t = 0, walking), frame-to-frame change per environment and camera and a person-in-image flag to `still.npz`; `render_scale` in the manifest |
| `scripts/render_parity.py` (new) | project, CPU | columns (frozen W; at 480 x 300 a W built by `build_sampler` into scratch, never under data/, plus a reading area-downsampled into the frozen W) and flyvis responses (luminance stage of `openloop/cache.py`, pinned member, every type minus its grey response) against a reference render; gate (a) at both resolutions through `run_d1_stimuli.py`'s sampler path (the gate (a) helpers and `ThroughSamplerConfig` moved to `flybrain/frontend/stimuli.py` in the sprint-8 quality pass); the still-noise table; figures, results, run card, MLflow WP2-twin |
| `sim/tests/test_render_parity.py` | project | 7 tests (scaled cameras equal the builder's, `sees`, the parity measures, NaN-padded flyvis types dropped, covered-column features, the column criterion over the temporal SD) |

## 1. Coverage (pilot episode format, the pilot's pairing rule)

| Run | What | Exit | Wall (loop) | GPU growth | MLflow |
|---|---|---|---|---|---|
| 20261009T125456Z | T4.7-dim-warm, 16 rooms, seed 100 (rooms of every nominal episode) | 0, all checks pass | 1,142 s (1,037 s) | 8.3 GB | 59e05cf53cfc40239e44b0b60f2f0ba4 |
| 20261009T131417Z | ego-motion-only re-render of all 16 nominal episodes of 20261009T083448Z, one 16-environment batch | 0, all checks pass (16 rooms redrawn equal) | 979 s (876 s) | 8.3 GB | 0a31589dd56045e28f4ebe661e20ebea |

Pairing through `flybrain/openloop/blocks.partner` against 20261009T083448Z: every T4.7 episode pairs with
its nominal one by room and people seeds at pose difference 0.0 (bit-identical drive), every ego episode
at 1.9e-6 m or rad (limit 1e-3). 5.3 GB and 5.9 GB on disk. The ego batch's stand-segment frame change
(no people) is 13.6 to 15.4 grey levels, the T4.7 batch's 9.3 to 10.4 (section 3 explains both).

**Environment slot matters (new).** Floors and walls carry their texture projected in world space
(wp2-twin-campaign.md), and Isaac Lab centres the environment grid, so a room's texture phase depends on
its slot *and on the batch size*. Time-averaged still frames (40 frames, C03) of the same episode differ
by 2.0 grey levels between two 4-environment renders but by 2.1 to 8.5 between the 4- and the
16-environment render, and by 3.0 to 11.0 against a 1-environment render. The two sets above sit in the
nominal batch's slots (16 environments, environment i = episode e_i), so they are texture-matched. The
sprint 7 renders the running pilot uses are not: T4.7 20261009T084719Z (4 environments) and ego
20261009T085231Z (2 environments) show other texture phases than their nominal episodes, so the
pilot's lit and I - I_ego comparisons on them carry a texture change besides the intended one.

## 2. Parity check

Measures per episode (scripts/render_parity.py): relative RMS ||x - ref|| / ||ref|| over covered columns
and frames; the same over the reference's temporal SD (stricter; in results.yaml); Pearson correlation
over time per column (per type and column for flyvis), median over columns. flyvis responses are the
member's voltages minus its grey response. **Criterion [stand-in]: relative RMS < 0.05 and median
correlation > 0.99, columns and flyvis, every episode; for columns the RMS is taken over the reference's
temporal SD (revised after review, see Reading).** Column luminance carries its mean (a column can sit at
0.687 for most of an episode), so ||x - ref|| / ||ref|| divides by the DC level and is small for any
setting; flyvis responses are grey-subtracted, so their relative RMS has no such floor. The two halves
were not on the same footing; the column half now uses the variance-relative measure. A repeat at the same setting and batch size is
bit-identical on this renderer (sprint 7), so the reference itself carries one realisation of the path
tracer's noise; a 128 spp reference was added to see how far 64 spp is from a less noisy render
(256 spp renders black frames, see below).

Re-renders of nominal episodes e00 to e03 (4 environments, same slots, poses identical):

| Run | Setting | Wall (loop) | GPU growth | MLflow |
|---|---|---|---|---|
| 20261009T133057Z | 64 spp, 240 x 150 | 296 s (258 s) | 6.8 GB | f26dd01cc2704c9e874871291eddc4d2 |
| 20261009T133554Z | 16 spp, 240 x 150 | 201 s (163 s) | 6.1 GB | ad3854fc7ae347d5af3a7d95d5b12b47 |
| 20261009T133916Z | 64 spp, 480 x 300 | 1,002 s (880 s) | 8.3 GB | 73d6e30b338947cd9799b015009a6b86 |
| 20261009T162446Z | 128 spp, 240 x 150 | 426 s (388 s) | 7.6 GB | 014d1d30a7404bf5a22b198301bebfe0 |

Results (ranges over the 4 episodes; rr relative RMS, r median correlation):

| Reference | Compared | columns rr | columns rr/SD | columns r | flyvis rr | flyvis r | T4/T5 rr | T4/T5 r |
|---|---|---|---|---|---|---|---|---|
| 128 spp | 64 spp | 0.012 to 0.014 | 0.089 to 0.098 | 0.9925 to 0.9950 | 0.064 to 0.076 | 0.986 to 0.993 | 0.137 to 0.157 | 0.962 to 0.984 |
| 128 spp | 16 spp | 0.025 to 0.028 | 0.181 to 0.194 | 0.979 to 0.986 | 0.112 to 0.131 | 0.961 to 0.980 | 0.232 to 0.264 | 0.901 to 0.956 |
| 128 spp | 480 x 300 (64 spp) | 0.012 to 0.016 | 0.094 to 0.103 | 0.9937 to 0.9953 | 0.062 to 0.078 | 0.9895 to 0.9930 | 0.127 to 0.150 | 0.972 to 0.986 |
| 64 spp | 16 spp | 0.025 to 0.028 | 0.179 to 0.193 | 0.977 to 0.984 | 0.116 to 0.136 | 0.957 to 0.978 | 0.244 to 0.278 | 0.890 to 0.951 |
| 64 spp | 480 x 300 | 0.014 to 0.017 | 0.105 to 0.115 | 0.991 to 0.994 | 0.072 to 0.089 | 0.985 to 0.991 | 0.148 to 0.174 | 0.960 to 0.981 |

Runs with the revised column criterion (same inputs; every measure identical to the first runs, largest difference 0.0; the
column `same` flag, the parity figure's column row on rr/SD and the trace column, the most varying covered
column of eye R, are new): render-parity-02b5a704137e517c (128 spp reference, MLflow ab22e82ba0ca43bbad476daca41dc79a),
render-parity-d8bff5d76ff91b53 (64 spp reference, d58eba0a1e8043d09d49fe462478c69a), both under `data/derived/render_parity/<hash>/` with
figures `data/figures/wp2-twin/render-parity-<hash>/parity` and `column_trace` (light and dark). The
first runs, render-parity-95e42e4866c75d26 and render-parity-08d924f4017a6a2b (MLflow
c1edf45742a14f959d8a72a4875ab46e, de4e5054f4444780a9fb5102f5925cb7), stay on disk as superseded: their
`same` flags and figures used the column RMS over ||ref||. The 480 x 300 render sampled with its own W and the same render
area-downsampled into the frozen W agree to the third decimal in every measure. The sampler's builder
reproduces the frozen W bit for bit at 240 x 150 (SHA-256 equal).

Gate (a) gratings (eye-map directions, eye R; the fisheye renderer there is noise free, so only
resolution can be compared): median speed-averaged T4/T5 DSI 0.3132 at 240 x 150 (the registered D1
value) and 0.3133 at 480 x 300, ratio 1.0003; T4/T5 voltages over the 24 drifting gratings rr 0.0012,
r 0.9999998.

Against the campaign renders themselves (render-parity-9d8878c1fecd7ce9, MLflow 989af7ef68f84de5a3610a37fd8b674c; first run
render-parity-7317296469ccda48, MLflow f002baa02b54464ca3dc8570df1daa25, superseded the same way; reference 20261009T083448Z, 16 environments) every 4-environment
re-render, 64 spp included, gives columns rr 0.023 to 0.090 and r 0.959 to 0.984, flyvis rr up to 0.42:
this compares other texture phases and noise levels (section 1, section 3), not render settings.

**Reading (revised after review).** By the stand-in criterion no setting keeps "the column outputs the
same", on the columns alone as well as with flyvis. The first reading ("on the columns alone, 64 spp and
480 x 300 pass against 128 spp") rested on the column RMS over ||ref||, which includes the mean luminance;
under the variance-relative measure the columns fail too, 64 against 128 spp at 0.089 to 0.098 and
480 x 300 against 128 spp at 0.094 to 0.103, about twice the 0.05 bar. "Columns pass, flyvis fails" was
therefore an artefact of the measure, not a property of the front end: the render-to-render difference (noise) is
about a tenth of the columns' temporal variation and passes into flyvis, most into the motion channels
(T4/T5 rr 0.13 to 0.16). The criterion has no noise-floor control either: the reference is one noise
realisation of a bit-identical renderer, so a "fail" may be the reference's own noise. What holds without
a criterion: resolution does not change the outputs beyond render noise (gratings identical; 480 x 300 and
its downsample equal; 480 x 300 at 64 spp is about as far from 128 spp as 240 x 150 at 64 spp), so the
240 x 150 render is not the binding cost. Samples per pixel are: going from 64 to 16 spp roughly doubles
every difference measure.

## 3. Render noise sources (the campaign record's [verify])

Mean absolute frame-to-frame change (grey levels, all pixels and channels, 40 frame pairs) with the robot
held at its start pose, rooms of seeds 100 onwards, clutter in place; people parked / frozen at t = 0 /
walking (person centre in a camera's image in 90 to 100 % of camera frames when present):

| spp | 1 environment | 16 | 32 | 64 |
|---|---|---|---|---|
| 16 | 11.32 / 11.68 / 11.75 | 21.82 / 22.01 / 22.01 | | 21.95 / 21.99 / 21.99 |
| 32 | 8.45 / 8.76 / 8.84 | | | |
| 64 | 6.51 / 6.78 / 6.87 | 14.44 / 14.66 / 14.65 | 17.40 / 17.57 / 17.56 | (over 12 GB, not run) |
| 128 | 5.20 / 5.45 / 5.54 | | | |

Runs 20261009T135600Z, 135617Z, 135720Z, 135916Z, 135930Z, 140003Z, 154720Z, 155130Z (MLflow under
WP2-twin, 21 metrics each); figure `data/figures/wp2-twin/render-parity-9d8878c1fecd7ce9/still_noise` (first drawn under render-parity-7317296469ccda48).

**The number of environments is the source.** Per-tile noise more than doubles from 1 to 16
environments at 64 spp and keeps growing at 32; at 16 spp it saturates at about 22 from 16 environments
on. People add 0.04 to 0.36 grey levels when present and at most 0.09 more when walking. This explains the
campaign record's 14 to 16 (16 environments) against 7.3 (2-environment ego re-render): batch size, not
the walkers. In the driving episodes: 1 environment at 128 spp 5.4 to 6.3, 4 at 128 spp 7.0 to 7.9, 4
at 64 spp 9.1 to 10.1, 4 at 16 spp 16.1 to 17.6, 16 at 64 spp 13.6 to 15.9.

## GPU and wall time

GPU 0 only, `polite_run -c 8 -m 48G -g 0`, each Isaac run with `timeout`; growth over the other user's
idle 76.3 GB: at most 10.5 GB (32 environments still, 64 spp); every run under the 12 GB cap. Walls:
13 to 115 s for the still runs (249 s for the overlapped 32 spp probe), 250 to 260 s per 1-environment 128 spp episode, the rest in the tables.
The CPU parity runs took 330 to 400 s each (about 80 s per episode for four settings). The 16-environment
loops ran at 23 (T4.7) and 27 (ego) environment steps/s against 40 in sprint 7, with the CPU pilot
running alongside [verify].

## What went wrong on the way

1. The first T4.7 attempt (20261009T123649Z, empty, removed) died in the renderer at 584 s: `timeout:
   the monitored command dumped core`, exit 139, in `omni.syntheticdata` `_post_process_graph_tick`
   under `Camera.data`. The identical rerun passed.
2. **256 spp renders black frames** (mean grey 0 to 1.8; still change 0.0 to 0.45) with no error; two
   1-environment 256 spp episodes (20261009T153837Z, 154202Z, exit 1 on `every_image_not_constant`) were
   removed, the still probe 20261009T155152Z kept as the record. The RTX real-time path tracer seems to
   cap samples per pixel between 128 and 256 [verify].
3. Four 1-environment 128 spp episodes (20261009T155229Z, 155649Z, 160104Z, 160518Z) were rendered as a
   low-noise reference before the slot effect was found; their texture phases differ from every batch,
   so they are not used for parity (kept, 1.3 GB, MLflow logged). The 4-environment 128 spp batch
   replaced them.
4. While killing that chain, the seed-102 256 spp process outlived its tmux session for about 2 minutes
   and overlapped the 32 spp still probe (20261009T154720Z): that probe's GPU growth (848 MiB) is not
   meaningful; its noise values are unaffected.
5. Superseded parity runs (the self-comparison and gratings smokes went to a scratch MLflow store; three
   early CPU runs with a figure layout fault or the slot-mismatched reference) were deleted with their
   MLflow runs.

## [verify]

- The samples-per-pixel cap between 128 and 256; whether the per-environment noise growth is a
  per-frame sample budget of the renderer (it saturates at 16 spp).
- The slower 16-environment loops (CPU contention with the pilot, or the card).
- `sees` is a centre-in-image test without occlusion; the people-in-view split is coarse.
- **Noise-floor control (missing).** The parity criterion needs the difference between two noise
  realisations at the same setting, slot and batch size; the renderer is bit-identical on a repeat and our
  code exposes no path-tracer seed (only `/rtx/rtpt/spp` is set). Whether a Kit setting changes the
  sampling sequence at the same slot and batch size is unchecked; failing that, the still runs'
  frame-to-frame change (section 3) is a pixel-level floor that has not been carried through the columns
  and flyvis.

## Open for the PI

- **Render setting (A2).** Lower resolution is free (no output change); fewer samples is not: 16 spp
  fails the stand-in on columns and doubles the flyvis difference. Noise grows with batch size, so
  throughput gained by more environments per batch is paid in noise (64 spp: 6.5 grey levels at 1
  environment, 14.4 at 16, 17.4 at 32). Options: register a noise budget per column and type (and the
  criterion that goes with it), choose spp and batch size against it, or another render mode (denoiser,
  raster) checked the same way.
- **The parity criterion itself.** Under the variance-relative measure no setting passes, on the columns
  either (64 against 128 spp: columns 0.089 to 0.098, flyvis 0.06 to 0.08 grey-relative and 0.11 to 0.13
  over its SD). The first reading's "columns pass" divided the column RMS by the mean luminance; the two
  halves of the criterion were not on the same footing. Register the measure's normalisation (over the
  temporal SD, or against a noise budget), whether flyvis enters it and at which aggregation, and the
  reference: without a noise-floor control (a second noise realisation at the same setting, see [verify])
  no setting can be shown to pass, since the reference is itself one realisation.
- **Texture projection.** World-space textures make a room's appearance depend on its slot and batch
  size; either renders that are compared must share batch size and slot (as the two sets here do), or
  the textures move to UVs in room coordinates. The pilot's sprint 7 T4.7 and ego renders are affected;
  the rerun on the full coverage should use 20261009T125456Z and 20261009T131417Z.
