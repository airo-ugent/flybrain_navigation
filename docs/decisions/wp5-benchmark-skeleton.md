# WP5 record: the real-replay benchmark skeleton (sprint 9, task 4)

Status: code and tests done 2026-10-09; reference run on **simulated stand-in data** (the 16-room twin
batch), not the benchmark and not a result. Authorities: docs/06 section 4.4 (release plan), section 5
(benchmark test tier); docs/04 E4 (C3), sections 1.2 (rank test), 1.4 (scene blocks), 1.7 (T4), 1.8 (I),
1.9 item 7c (I − I_ego), E3 steps 1 and 2; docs/05 sections 2.8, 3 and 6.6. Every run uses the stand-ins
for the PI's open decisions (listed in the stand-in index and below).

## What exists

| Path | Content |
|---|---|
| `benchmark/schema.py` | pydantic `Stream` (one recording under one condition: id, recording, scene block, zone, docs/04 condition id with an optional variant, lost cameras, clutter-free flag, steps, step, SHA-256 of its arrays) and `Split`; `array_shapes` and `check_arrays` (t, frame index, 2 x 721 columns, 8 range sectors, pose, twist, y, y_free, e, ĝ, e⊥, f_c) |
| `benchmark/splits.py` | `make_split` (held-out zone rule; the rest permuted by the registered seed into pilot and main) and `check` against the streams |
| `benchmark/loaders.py` | directory layout (index, streams/<id>.npz, recordings/<rec>/cam_<k>.npz, splits/, nulls.yaml); hash-checked reads; frames at the stream's frame indices |
| `benchmark/scorer.py` | I per condition by RO-lin's nested scene-blocked CV (`flybrain.readout.ridge.nested_cv`), I_ego on the clutter-free streams, I − I_ego, I_nom, I_deg; rank p and effect per rung (`analysis.rank_test`) |
| `benchmark/datasheet.md` | the docs/06 4.4 list as a datasheet skeleton with [verify] marks |
| `benchmark/reference/standin.py` | builds the stand-in benchmark directory from the twin batch and the sprint 8 pilot, and its null scores |
| `benchmark/reference/run.py` | scores N6 and the DINOv2 baseline on it, ranks them; figure, MLflow |
| `benchmark/reference/results.yaml` | the reference results (stand-in data) |
| `tests/benchmark/test_benchmark.py` | 15 tests (below) |

## Design choices (where the plan is silent)

1. **Unit = stream.** A camera-loss condition is the same recording with another sampler W (docs/05 2.8),
   so it is its own stream sharing the recording's frames; a lighting state is another recording; the
   clutter-free re-drive is a recording flagged `clutter_free` with its course's block and labels.
2. **Split parts.** `pilot` (D2 only), `main` (scored), `zone` (the held-out zone's blocks; only T4.8 is
   scored there, the zone never enters pilot or main). Pilot blocks are drawn by the seed [design]; on the
   robot the pilot session is its own courses and would be listed, not drawn.
3. **Scored set.** Each condition is refit over its part's blocks, all of which must have that stream
   (otherwise the scorer raises). I_deg is the mean over the split's held-out conditions present (variants
   of one id each count); with no ego render of T4.7, I − I_ego has no degraded mean.
4. **Ranking a substrate.** The scorer ranks the substrate's statistic as s_0 against each rung's
   instances (ties against the substrate); rungs with K < 2 are skipped. The nominal adjustment,
   cross-modal transfer and robustness without refit (docs/06 4.4 scorer list) are not yet in.
5. **Range sectors** (stand-in): nearest return of both scanners per 45 deg sector centred on 0, 45, ...
   deg in base_link (docs/05 3); inf where a sector has none; sonar not included.

## Reference run (simulated stand-in data)

**Stand-in benchmark** (`python -I -m benchmark.reference.standin`, 6 cores, 23:35 to 23:37):
`data/derived/benchmark_standin/a8e5df2d68836609/` (index, 80 streams of 300 steps, 71 MB; recordings as
symlinks to the twin episodes; split; nulls; manifest of source hashes; run card; MLflow C3-benchmark,
run standin-a8e5df2d68836609). 16 blocks (twin batch 20261009T083448Z), five streams each: nominal, T4.1
(C01 lost in the sampler), T4.7-dim-warm (batch 20261009T125456Z), clutter-free nominal and T4.1 (batch
20261009T131417Z), every 5th frame (10 Hz), labels and columns from the sprint 8 pilot
(openloop_pilot/5a875502d72c72ad). Split `main`, seed 0: pilot e02, e03, e10, e11; main the other 12; one
zone, so no zone part and no T4.8. ĝ out-of-fold R² on e −0.087 and −0.103, so ĝ = 0 under the rule
(e⊥ = e). The episode e01 in the main part is the one whose v_x noise ceiling was −2.0 in the pilot.

Shipped null scores (the scorer on the pilot's DN-pool states, 12 main blocks, K = 2 per rung,
descriptive):

| instance | I_nom | I T4.1 | I T4.7 | I_deg | I − I_ego nominal | I − I_ego T4.1 |
|---|---|---|---|---|---|---|
| N1-8b236d | −0.001 | −0.002 | 0.007 | 0.003 | 0.029 | 0.029 |
| N1-af82dc | −0.008 | −0.000 | 0.004 | 0.002 | 0.022 | 0.026 |
| N3c-6b2b2c | −0.006 | −0.012 | −0.011 | −0.011 | 0.024 | 0.019 |
| N3c-8a1dad | −0.011 | −0.014 | −0.015 | −0.014 | 0.025 | 0.019 |
| N5-695045 | −0.013 | −0.008 | −0.005 | −0.006 | 0.015 | 0.023 |
| N5-a9f549 | −0.002 | −0.004 | 0.003 | −0.000 | 0.028 | 0.027 |
| connectome | −0.006 | −0.013 | −0.011 | −0.012 | 0.028 | 0.012 |

On 10 Hz and 12 blocks every DN-pool I is near zero (the pilot at 50 Hz on 16 blocks had about −0.06);
I − I_ego is positive (0.012 to 0.029) because I_ego is about −0.03.

**Reference substrates** (`python -I -m benchmark.reference.run data/derived/benchmark_standin/a8e5df2d68836609`,
detached in tmux c3-reference from 23:38, 6 cores; output `data/derived/benchmark_reference/<hash>/`, copy
in `benchmark/reference/results.yaml`, figure `data/figures/C3_benchmark/reference-<hash>/scores`):

- **N6**: I_nom 0.131, I T4.1 0.096, I T4.7 0.095, I_deg 0.095; I_ego 0.007 (nominal) and 0.012 (T4.1),
  so I − I_ego 0.124 and 0.084. Above both instances of every rung on every statistic (p = 1/3, the
  minimum at K = 2).
- **DINOv2** (ViT-S/14 on the sampler frames, one backbone pass per recording, both samplers on it; 36
  recordings, about 2 h 10 min): I_nom 0.174, I T4.1 0.176, I T4.7 0.153, I_deg 0.164; I_ego -0.106
  (nominal and T4.1), so I − I_ego 0.281 and 0.282. Above both instances of every rung on every
  statistic (p = 1/3), and above N6 on every statistic. Its I_ego is negative (the clutter-free streams
  predict e⊥ worse than a constant), so its I − I_ego is the largest of all substrates.

Run `data/derived/benchmark_reference/3154594810968a82/` (finished 01:50, results copied to
`benchmark/reference/results.yaml`), MLflow C3-benchmark run 3dd6264c55e144b996ff62458095ee99 (name
`reference-3154594810968a82`). Figure: `data/figures/C3_benchmark/reference-3154594810968a82/scores` as
run; redrawn from the saved results with `flybrain.openloop.figures.information` (the shared figure, after
the review pass removed the copy in `benchmark/reference/run.py`) as `reference-3154594810968a82-r3/scores`
(per substrate, one marker per statistic). `-r2` is a stale redraw with the legend over the data, left in
place.

## Tests

`tests/benchmark/test_benchmark.py` (15 tests, about 1 s): a planted substrate (features = e⊥ plus noise of
SD 0.5 nominal and 1.0 under T4.1, pure noise on the clutter-free streams; 24 blocks, 4 pilot blocks
without features) recovers I = 0.8 and 0.5 within 0.03 and 0.04, I_ego near 0, I_deg = I(T4.1), rank
p = 1/(K + 1) above three instances; the scorer refuses a scored block without its stream; splits are
disjoint, cover every block, put exactly the held-out zone in the zone part, reproduce by seed and differ
by seed; the split rejects shared blocks and conditions both seen and held out; `check` rejects T4.8
outside the zone and blocks without a part; the schema rejects eight malformed records (unknown
condition, trailing space, unknown or repeated camera, zero steps, a path in the id, a short hash, an
extra field); the schema accepts every id of the T4 registry (`flybrain/interfaces/degradations.py`,
e.g. `T4.S-lost-C02`; condition variants may now hold capitals, a review fix); `check_arrays` rejects a
wrong shape, a missing array and non-finite labels; the loader rejects a stream file whose hash differs
and an index with duplicate ids.

## Open for the PI

- **Stream rate** of the release (the twin's 50 Hz control period, 10 Hz as here, or the camera rate) and
  the label lag ℓ (0 here).
- **Pilot blocks**: listed (the designated real pilot session) or drawn by seed as here; the number.
- **Which null instances ship** (rungs, K = 99 each, generator version and seeds) and whether the
  connectome's own scores ship beside them.
- **Range sectors**: lidar only or with the sonars (interface open), nearest return or another statistic.
- **Datasheet [verify] items**: clearance, licence of column samples and derived tables, the calibration
  shipped (W), IMU in the schema.
- Carried over: the DINOv2 input (RGB against luminance, upsampling) and its 1 Hz SD floor in the readout
  (docs/decisions/wp3-baselines.md).
