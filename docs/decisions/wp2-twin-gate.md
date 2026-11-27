# WP2: twin-gate statistics and the injection distributions (2026-10-09)

Status: machinery for the twin fidelity gate (docs/04 1.10, docs/06 2.1 `sim/twin_gate`) and for latency
injection and dropout augmentation (docs/05 1.3 and 2.8, docs/04 1.7 T4.S); **no gate result, no
registered value**. The demonstration compares two different twin scenes, not a real recording with its
matched simulated scene, so its verdicts mean nothing about fidelity. Stand-ins of the PI's open
decisions apply throughout: all-visible body masks, zero arm pose, the placeholder field set, walking
speeds 0.8 to 1.5 m/s (plus the sprint-wide list on the board).

## What exists

| Path | What |
|---|---|
| `sim/twin_gate/stats.py` | per-sensor tables of samples from an episode directory: camera (luminance, adapted contrast per covered column, temporal change, spatial-frequency power on the hex lattice, temporal band power), scanner (range, hit fraction, returns per scan, nearest return in the scan plane), sonar (readings, echo fraction per step), odometry (twist and its residual from the applied command); per-episode summary rows |
| `sim/twin_gate/gate.py` | distance per statistic, `THRESHOLDS`, pooling of an arm's episodes, the pass table, per-sensor verdicts; `range_error` and `detection_by_angle` for the docs/04 rows that need the gate kit's surveyed targets |
| `sim/twin_gate/run.py` | statistics of the named episodes, the comparison of arm a (reference) against arm b (simulated) with an optional repeat render of b, outputs, figures, MLflow |
| `flybrain/interfaces/injection.py` | latency distribution and its use as a command delay or frame delay; T4.S camera loss and frame loss; hold; lidar off |
| `tests/unit/test_twin_gate.py`, `tests/unit/test_injection.py` | 10 and 5 tests on synthetic data |

Plain numpy and scipy in the project environment. Camera statistics use the eye sampler's columns
(frozen map 68d9cf1e77830221: 88 deg cut, body mask in W) and the cache's luminance (sRGB decode,
Rec. 709 weights) and 1 s adaptation, as both arms will. A real recording has to be converted to the twin's
episode format (cam_C0k.npz, streams.npz, manifest.yaml) [design].

## Distances and thresholds

| Distance | Used for |
|---|---|
| KS statistic, pooled samples | luminance, temporal change |
| KS per covered column, median over columns | adapted contrast (docs/04: "per-column adapted-contrast distribution"; the aggregation over columns is not registered, the median is a stand-in) |
| Relative difference of means, \|b/a - 1\| | temporal band power (docs/04 "within ±25%"), spatial-frequency power |
| Wasserstein-1, in the statistic's unit | every scanner, sonar and odometry statistic |

Thresholds: only where docs/04 1.10 registers one for a statistic computed here: adapted contrast KS <= 0.1
and band power within 0.25. **Every other statistic has no threshold (None)**: the twin-gate recordings
set them, registered before D2; until then they are reported and never gate. A sensor is "fail" if any
thresholded statistic fails, "pass" if one passes and none fails, else "unset". docs/04's lidar range
error (median <= 3 cm, 95th percentile <= 10 cm) and sonar detection by incidence angle (±0.2 per 10 deg
bin) need surveyed targets that the episodes lack; the functions exist, they were not run.

Stand-ins [design, unregistered]: temporal bands (0.1, 1], (1, 5], (5, 25] Hz (Welch, 256-frame segments
at 50 Hz); spatial frequencies 1/16, 1/8, 1/4 and 1/2 cycles per column spacing, six orientations, by a
non-uniform DFT on the flyvis lattice positions of each eye's covered columns; the scan-plane statistic
(nearest return from base_link's origin per step, both scanners).

## Run

`uv run --frozen --extra frontend python -m sim.twin_gate.run --a 20261007T172536Z --b 20261008T180823Z
--repeat 20261008T154509Z` under polite_run (8 cores, 48 GB), 47 s. Statistics on all three recorded
episodes (the 2 s delay smoke 20261008T153935Z left out); a = the first scene (20 s, empty room), b = the
people episode (60 s), repeat = the earlier render of the people episode. Outputs
`data/derived/twin_gate/b5a3f3230464a9f9/` (per-episode samples as npz, summary.csv, gate.csv,
manifest.yaml with episode file hashes, input-map hashes, the W hash, config and output hashes, git SHA
45ad487 with the dirty flag true, as the work is uncommitted); figures
`data/figures/wp2-twin-gate/b5a3f3230464a9f9/{camera,scanner,sonar,odometry}{,.dark}.{png,svg}`; MLflow
WP2-twin-gate run 314e4b31223e430a9aacdaa17aa414dc with run card, 23 distance metrics and the verdicts.
(A first run with a clipped figure note was deleted with its directory and MLflow run.)

Rerun after the sprint 7 review (2026-10-09), same command and episodes: the camera's kernel-mass
coverage statistic is removed (it is a property of the frozen W, the same in both arms, so its distance
is 0 by construction). Outputs `data/derived/twin_gate/31e4942746d268af/` (22 statistics), figures
`data/figures/wp2-twin-gate/31e4942746d268af/`, MLflow run 8241035db4944b68bf4e3714cbd582a8; every other
distance identical to the first run, which stays as it is (`b5a3f3230464a9f9`, superseded). The table
below is the rerun's. Scanner hit fraction and returns per scan are kept although they are constant in
the closed twin rooms (1.0 and 1,651): a real scan can lose returns (open spaces, glass, dark surfaces).

| Sensor | Statistic | Distance | a vs b | b vs repeat | Verdict |
|---|---|---|---|---|---|
| camera | luminance | KS | 0.117 | 0 | no threshold |
| camera | adapted contrast | KS per column, median | 0.31 | 0 | fail (<= 0.1) |
| camera | temporal change | KS | 0.084 | 0 | no threshold |
| camera | spatial power 1/16, 1/8, 1/4, 1/2 cpc | rel | 0.39, 0.34, 0.27, 0.46 | 0 | no threshold |
| camera | band power 0.1-1, 1-5, 5-25 Hz | rel | 0.249, 0.248, 0.486 | 0 | pass, pass, fail (<= 0.25) |
| scanner | range | W1 (m) | 0.536 | 2.9e-6 | no threshold |
| scanner | hit fraction; returns per scan | W1 | 0; 0 | 0 | no threshold |
| scanner | nearest return in the plane | W1 (m) | 0.407 | 0 | no threshold |
| sonar | reading | W1 (m) | 0.362 | 0 | no threshold |
| sonar | echo fraction | W1 | 0.026 | 0 | no threshold |
| odometry | v_x, v_y, omega | W1 | 0.033, 0.012, 0.047 | 0 | no threshold |
| odometry | residual v_x, v_y, omega | W1 | 1.6e-4, 2.4e-4, 5.5e-4 | 0 | no threshold |

Sensor verdicts: camera fail, scanner, sonar and odometry unset. Per episode: 1,322 of 1,442 columns
covered (all-visible masks); every lidar ray returns in the closed 8 x 6 m room (1,651 per scan); sonar
echo on every step in the first scene and on 97.4% of sonar readings in the people episode (5 m range
placeholder).

What the run shows: the code runs end to end on recorded episodes; two different scenes differ, as they
must. **The two renders of the people episode are bit-identical in every camera frame**, so the render-to-
render distance is 0: the repeats docs/04 1.10 asks for do not show the denoiser variation reported on
6.0.1 here (6.1.0, 64 samples per pixel, same seed). Whether repeats must vary a render seed to measure
it is open. The scanner's 2.9e-6 m is the 19 ray-cast ties recorded in wp2-twin-people.md.

## Injection (flybrain/interfaces/injection.py)

- **Latency.** Injected terms are those the lockstep twin does not model: L_cap uniform 10 to 35 ms,
  L_sync 0 to 21 ms, L_ros 0 to 10 ms (docs/05 1.3 and the declared bounds of wp1-time-scaling.md; L_link
  0 in simulation and onboard; L_steer, smoothing, filter, hold and core are simulated). One draw per
  episode; the sum goes to `CommandDelay` in closed loop or, rounded up to whole 20 ms frames (the newest
  frame at least that old), to `delay_frames` on cached currents with the cache's grey_current before the
  first frame (exact, since the front end starts from its grey steady state). 10,000 draws: total 22, 38
  and 54 ms (5th, 50th, 95th percentile); 1, 2, 3 and 4 frames in 2.8, 54.0, 42.5 and 0.7% of episodes.
  Checked on the cached nominal currents of 20261008T180823Z (fp16 kept, shift exact). The measured
  distributions replace the bounds: E1 bench for the twin, WP5 for E7.
- **Camera loss (T4.S).** With probability 0.2 per episode one of rear, left or right is lost, uniform
  among the three (my reading of docs/04 1.7); the lost camera selects the map's W for it
  (`m.sampler(lost)`, cached as its own front-end condition), never a mask on nominal columns. The map
  holds single-camera variants only; T4.2 and T4.3 need two- and three-camera W, which do not exist yet.
- **Frame loss.** Poisson events at 0.1 per second [stand-in, not registered], each 1 to 10 frames (up to
  200 ms); `hold` repeats the last kept frame (49 lost frames in a 60 s draw). On cached columns followed
  by the front end this is docs/05 2.8 exactly; on cached currents it is an approximation.
- **Scans.** `lidar_off` (T4.5; T4.6 adds the cameras' T4.4 condition) blanks the scans the range encoders
  see, never L0's; `hold` serves transient scan loss.

Layout deviation (2026-10-09, for docs/06 2.1): docs/06 places dropout augmentation and latency
injection under `sim/randomisation`; the module is `flybrain/interfaces/injection.py` because the open-loop
pilot needs it and `flybrain` must not import `sim` (docs/06 principle 1). It is not wired anywhere yet:
the twin batch still records `cmd_delay_s: 0.0` (docs/04 1.10 asks the twin to inject the E1 latency),
and the open-loop pilot applies no frame delay or dropout. Both are open items for the next sprint.

## Open for the PI

1. Thresholds for every statistic docs/04 does not cover (all scanner, sonar, odometry and most camera
   rows), and whether these extra statistics gate or stay descriptive.
2. The per-column KS aggregation (median, a high quantile or the share of columns passing) and the bands
   for "band power within ±25%".
3. Render repeats: identical frames on 6.1.0 at 64 spp; vary a seed, or accept zero spread.
4. Frame-loss rate, the camera-loss reading (0.2 per episode for one of three), whether latency jitters
   within an episode, and whether open-loop frame loss holds columns (exact, re-runs the front end) or
   currents (cheap, approximate).
5. Matched gate scenes: the comparison is meaningful only for a real recording against its twin scene;
   the gate kit (docs/02) and the conversion of the real logs to the episode format are needed.
6. Reproducibility of the Wasserstein-1 cells (review, 2026-10-09): scipy's `wasserstein_distance`
   reduces through BLAS, so `gate.csv` of 31e4942746d268af rebuilds with the last digits of
   scanner.range and sonar.reading moved (relative 4e-16 and 2e-16) at another thread count; the key,
   `summary.csv`, the verdicts and the npz files rebuild identical. The manifest now records the CPUs
   visible and `OMP_NUM_THREADS` (`hardware`, from the next gate run on; the stored directory is not
   rewritten). Decide before the D2 gate tables are registered: a deterministic W1 (own CDF integral with
   `np.sum`) or values rounded to a declared precision, either of which changes `gate.csv`.
