# WP1 record: the GPU step's batch-shape spread in the pilot statistic (sprint 21, task 1)

Status: 2026-10-11, runs done (GPU 0 and CPU, every run exit 0). **A smoke under the stand-ins**, not a gate
decision or a registration. It follows the finding in wp3-d2-stats-k5-ego.md ("The GPU step's spread"): the
connectome's I differs between the open-loop pilots `5a875502d72c72ad` (sprint 8, batch 5),
`820e04cfee7f207d` (sprint 14, batch 2) and `96de8aa9cbfbd787` (sprint 20, batch 4) by up to 0.012, about
the size of Delta (0.01). The step is the one in wp1-engine-throughput.md and wp3-openloop-gpu.md: the
compiled sync-free step, captured as a CUDA graph, float32, dt 1 ms, with parity checked at the rate level only.

**Stand-ins in force** (open PI decisions, not pre-empted): ties_fixed; no synapse threshold; histamine
excitatory; N3c as the type-level rung; Poisson background 2 Hz at gain 0.06875 mV; band 0.5 to 5 Hz; g_fe
0.05; s = 1; units off; teacher at 1,024 samples with the 0.9 bar; g_hat zeroed where its out-of-fold R² is
at or below 0; label lag 0; the GPU step with rate-level parity; the 16-room batch 20261009T083448Z with
its renders as the material.

## Result in four lines

1. **The batch shape has no effect that can be told apart from run-to-run variation.** On the GPU, two runs
   at the same shape differ as much as runs at different shapes. The shape F test gives p 0.19 on nominal,
   0.35 on T4.1 and 0.75 on the goal R².
   - **The 8 fresh runs at the pilots' Poisson seed spread by a quarter to half of the pilot gap.** On
     nominal I: SD 0.0019, range 0.0052 (−0.0749 to −0.0697); two runs at one shape differ with SD 0.0014.
   - **The 0.012 gap itself is set by the three stored pilots.** On nominal all three sit outside the fresh
     range (−0.0681, −0.0670, −0.0791). Under one common distribution each would do so with probability
     2/9. The gap is about 6 repeat SDs for a difference of two draws (0.012 / (0.0014 x √2)). On T4.1 one
     pilot of three sits outside the fresh range; on goal R² one of three.
   - Pooled with the pilots (11 realizations) the SDs are 0.0034 nominal, 0.0019 T4.1 and 0.0042 goal R²;
     the fresh runs alone give 0.0019, 0.0018 and 0.0039. Against Delta 0.01.
   - The pilots' DN states look like any other pair of GPU runs (below), so a code difference is not
     indicated, but it is not excluded either (choice 5).
   - The CPU step's I sits inside the spread: 0.0009 from the 11-run mean on nominal, −0.0035 on T4.1.
2. **Where it enters.**
   - Run-to-run: the atomic scatter-add. Under deterministic algorithms, repeats are bit-identical.
   - Shape: not isolated. The F test finds no shape effect in the compiled step. Its deterministic form,
     the only way to see shape apart from run-to-run rounding, is broken at batch > 1 (below). The
     deterministic step without torch.compile is shape-free: the same states at batch 1 and batch 4.
   - Chaotic spiking amplifies both. GPU and CPU part ways after a median of 0.4 s and two GPU runs after
     3 to 9 s. The DN rates still agree to r 0.99998, but the frame features agree only to r 0.992 to 0.995.
   - Ruled out: the Poisson seeding per batch position and the CUDA graph. Capacity doubling is untested
     here (code reading only).
3. **The Poisson seed matters more.** With the kicks and initial state redrawn, one seed moved I by +0.023 on
   both streams and the other moved it by −0.001 and +0.004. That is two draws only, but it may be a bigger
   nuisance than the engine's rounding.
4. **Fixes and their cost.**
   - A batch-shape rule does nothing.
   - The deterministic, uncompiled GPU step is bit-reproducible and shape-free. It costs about 2x at batch 4
     (22 against 11 s per block) and 1.5x at batch 1.
   - The CPU step is reproducible and shape-free but about 8x slower than the GPU per block of 2 streams.
   - Bounding the spread: carry the engine SD in the noise SD, or average R realizations (cost Rx).
   - Do not use torch.compile together with deterministic algorithms: at batch 4 it drops the recurrent
     input (DN pool at the 2 Hz kick rate).

## What changed

| Path | Lines | What |
|---|---|---|
| `scripts/gpu_step_shape_spread.py` (new) | 532 (531 after the quality pass after sprint 21; 651 after sprint 22; 638 after the quality pass after sprint 22) | `states` (arms on one device through the pilot's own `run`, `engine`, seeds, currents and g_fe; only the scored rows nominal and T4.1 kept; the probes first; resume by file; a ledger per states run) and `report` (I and the leak (b) goal R² per arm as the pilot and the leak script compute them, from the stored teacher labels; pairwise DN-state statistics; spreads; the pilots' stored states as three more arms; the pilot-level table; results, manifest, figure; the run card is written by `states`); `--root` (default data/, added in the quality pass) moves the outputs and the figure, so a report reruns into scratch on the stored states. CPU-testable pieces: `engines`, `scored_order`, `first_divergence`, `pair_stats`, `spread`, `pair_group`, `step_variant` (it took in the `deterministic` helper in the quality pass after sprint 22), `run_key` |
| `experiments/E1_engine_gate/gpu_step_spread.yaml` (new) | 66 | material (blocks.yaml, the five streams per block), the three pilots, the instance (identity), shapes b1, b2, b4, b5 as the pilots batched them, 19 arms |
| `tests/unit/test_gpu_step_spread.py` (new) | 172 | 8 tests (7 CPU, 1 GPU): shape plan, first divergence and pair statistics, the spread arithmetic, pair groups, the step variant restoring the deterministic mode and the inductor flags (one test each in sprint 21; the mode test goes through `step_variant` since the quality pass after sprint 22), **the CPU step's rows bit-identical whatever is batched with them and wherever they sit**, and (marked `gpu`, CUDA only) the deterministic uncompiled GPU step bit-identical on a repeat and at batch 1 and batch 3 |

No change to `flybrain/` and none to the pilot script. The key leaves the arms out (`run_key`), so later
runs add arms to the same directory. Each arm directory keeps its definition in `arm.json`, and a changed
definition under the same name is refused. This was changed after the first states run, which had written to
`gpu_step_spread/9b20a5d469b6c7fb`. That directory was moved, whole, to the arm-free key `cfad0be3b0d8417a`:
nothing was deleted or overwritten, and the old key no longer exists.

## Design

- **Instance and material:** the connectome (identity `abdbef8fd7035e0b`) on all 16 scene blocks of the
  pilots. The material config is `blocks.yaml`; its operating point, seed, input map and weights variant
  equal the three pilots' run cards (checked in the script). g_fe is 0.05 from the sprint 20 pilot's
  results, the same in all three. Core seed of block i: 0 + i, as in the pilots.
- **Shapes:** batch 1 (nominal alone, then T4.1 alone) and the pilots' three batches:
  - b2: nominal, T4.1
  - b4: nominal, T4.1, ego/nominal, ego/T4.1
  - b5: nominal, T4.1, T4.7-dim-warm, ego/nominal, ego/T4.1
- **Arms on all 16 blocks:**
  - the CPU step at b2 (the reference; batch-invariant, shown below);
  - the GPU step at b1, b2, b4 and b5, two runs each (r0, r1);
  - the GPU step at b2 with the Poisson seed shifted by 1,000 and by 2,000 (new kicks and a new initial
    state);
  - the pilots' stored states, read against their manifests.
- **Probes on blocks e00 and e01**, each at b1 and b4. Each probe checks one candidate cause:
  - deterministic algorithms with the compiled step, two runs each;
  - inductor's batch-invariant mode;
  - deterministic algorithms with the step not compiled (still captured as a CUDA graph).
- **What the report computes for each full arm:**
  - I on nominal and T4.1: RO-lin, nested CV over the 16 blocks, on e⊥ (`information_retained`, as the
    pilot does);
  - the leak (b) first-round goal R² from the nominal states (`leak_checks.goal_r2`).
- **DN states on the nominal row, compared for every pair of arms:**
  - rate parity as in docs/04, on the 1,316 DN-pool neurons per block over 16 blocks;
  - Pearson r of the frame features;
  - how many blocks are bit-identical;
  - the median first frame that differs (20 ms frames after the 300 ms warm-up).
- **Spreads of I and goal R²:**
  - repeat SD = sqrt(mean d² / 2), from the r1 − r0 difference at each shape;
  - the SD of the four shape means, and a one-way F test of shape variance against repeat variance
    (df 3, 4);
  - SD and range over the 11 GPU realizations that share the pilots' Poisson seed (8 runs plus the 3 pilots:
    "seed0"), and over the 8 fresh runs alone, with which pilots fall outside the fresh range;
  - the other seeds against the seed0 mean, and the CPU against the seed0 mean.

## Results (smoke)

I is the out-of-fold R² on e⊥. Every value is below zero, as in all pilots. Goal R² is leak check (b),
first round.

| Arm | Batch | I nominal | I T4.1 | goal R² |
|---|---|---|---|---|
| CPU step | 2 | −0.0715 | −0.0787 | 0.0099 |
| GPU b1 r0 / r1 | 1 | −0.0745 / −0.0734 | −0.0750 / −0.0788 | 0.0047 / 0.0127 |
| GPU b2 r0 / r1 | 2 | −0.0697 / −0.0725 | −0.0779 / −0.0766 | 0.0119 / 0.0052 |
| GPU b4 r0 / r1 | 4 | −0.0749 / −0.0741 | −0.0747 / −0.0747 | 0.0102 / 0.0157 |
| GPU b5 r0 / r1 | 5 | −0.0706 / −0.0731 | −0.0736 / −0.0758 | 0.0117 / 0.0073 |
| pilot s8 / s14 / s20 (stored) | 5 / 2 / 4 | −0.0681 / −0.0670 / −0.0791 | −0.0721 / −0.0746 / −0.0738 | 0.0127 / 0.0166 / 0.0052 |
| GPU b2, seed + 1,000 / + 2,000 | 2 | −0.0493 / −0.0732 | −0.0525 / −0.0716 | 0.0022 / 0.0005 |

The pilot rows match what the pilots recorded to within 1e-15.

| Spread | I nominal | I T4.1 | goal R² |
|---|---|---|---|
| repeat SD (same shape, 4 pairs) | 0.0014 | 0.0016 | 0.0045 |
| SD of the 4 shape means | 0.0016 | 0.0014 | 0.0021 |
| shape F (3, 4), p | 2.58, 0.19 | 1.47, 0.35 | 0.43, 0.75 |
| fresh SD, range (8 GPU runs, the pilots' seed) | **0.0019, 0.0052** | 0.0018, 0.0052 | 0.0039, 0.0110 |
| pilots outside the fresh range | **3 of 3** | 1 of 3 (s8) | 1 of 3 (s14) |
| seed0 SD, range (11 GPU realizations: the 8 plus the 3 pilots) | **0.0034, 0.0121** | 0.0019, 0.0067 | 0.0042, 0.0119 |
| CPU − seed0 mean (z) | +0.0009 (0.26) | −0.0035 (−1.8) | −0.0004 |
| other seeds − seed0 mean | +0.0232, −0.0008 | +0.0228, +0.0037 | −0.0081, −0.0099 |
| against Delta 0.01 and the pilot gap 0.012 | seed0 range = the gap, set by the pilots; fresh range 0.43 of it; SD 0.19 (fresh) to 0.34 (seed0) of Delta | SD 0.18 to 0.19 of Delta | SD 0.39 to 0.42 of Delta |

### DN-state parity on the nominal row (16 blocks unless noted)

| Pair | r (active) | Within tolerance | Feature r | Blocks identical | First differing frame (median) |
|---|---|---|---|---|---|
| GPU (any shape) against CPU | 0.999984 to 0.999986 | 99.99 to 100% | 0.9923 to 0.9924 | 0 of 16 | 18.5 to 26 (0.4 to 0.5 s) |
| GPU r0 against r1, same shape | 0.999989 to 0.999991 | 99.995 to 100% | 0.9936 to 0.9950 | 0 to 1 of 16 | 158 to 445 (3.2 to 8.9 s) |
| GPU across shapes (fresh runs) | 0.999988 to 0.999991 | 99.99 to 100% | 0.9936 to 0.9951 | 0 of 16 | 154.5 to 478.5 |
| pilot against fresh run | 0.999988 to 0.999991 | 99.99 to 100% | 0.9935 to 0.9949 | 0 to 1 of 16 | 211.5 to 460.5 |
| pilot against pilot | 0.999989 to 0.999990 | 100% | 0.9938 to 0.9943 | 0 of 16 | 211.5 to 410 |
| other Poisson seed | 0.999886 to 0.999894 | 99.97 to 100% | 0.966 | 0 | 0 |
| probe (e00, e01): compiled, deterministic, b1 r0 against r1; b4 r0 against r1 | | | 1.0 | 2 of 2 | none |
| probe: compiled, deterministic, b1 against b4 | | | **0.146** | 0 | 0 |
| probe: inductor batch-invariant against compiled deterministic, same shape | | | 1.0 | 2 of 2 | none |
| probe: uncompiled deterministic, b1 against b4 | | | 1.0 | **2 of 2** | none |
| probe: uncompiled deterministic against CPU | | | 0.994 | 0 | 328 (235 and 421) |
| probe: compiled deterministic b1 against CPU | | | 0.9925 | 0 | 51.5 (37 and 66) |

Every GPU arm passes rate parity against the CPU (docs/04 thresholds r ≥ 0.95, at least 90% within) by a
wide margin. The probe arm that is both compiled and deterministic at batch 4 is the one exception: its DN
pool fires at 1.99 Hz against 9.55 Hz on the CPU, r −0.005 over the two blocks, 84% within (FAIL). The
mean rates are in `results.yaml` (`mean_ref_hz`, `mean_test_hz` per pair).

Figure (light and dark, png and svg; the title carries the smoke status):
`data/figures/E1_engine_gate/gpu-step-spread-cfad0be3b0d8417a/i_spread`. Left: I for each arm. Right: |ΔI|
on nominal for every pair of arms, grouped by what differs (same shape, different shapes, other Poisson
seed, GPU against CPU), with lines at Delta and at the 0.012 gap.

## Where the spread enters (tested, and ruled out)

| Candidate | Test | Verdict |
|---|---|---|
| Poisson stream seeding per batch position | The kicks are drawn on the host once and tiled to every row. Initial state: row 0 of a fixed RNG draw, copied to every row. Unit test: on the CPU step, a stream's features are bit-identical at batch 1 and 3 and at any position. The pilots' stored CPU block e00 is bit-identical across batches 5, 2 and 4, and equals this run's CPU arm | ruled out |
| Capacity doubling (spike and edge slots scale with batch; batch 1 doubles from x1 to x2 on about half the blocks) | not tested: the uncompiled deterministic b1 arm ran at x1 on both probe blocks (no doubling in its log), so its match with b4 says nothing about capacity. By code reading, the overflow check sits in `SyncFreeCSREngine._read_back` (`flybrain/core/torch_csr.py`), independent of `compile_step`, and the capacity changes only the slot counts and, without deterministic algorithms, the atomic contention | untested here; by code reading not a numeric source beyond the atomic contention |
| CUDA-graph capture | the uncompiled deterministic step is still captured, and is reproducible and shape-free | ruled out |
| Float32 atomic scatter-add (`index_add_` in the step, unordered on CUDA) | deterministic algorithms make repeats bit-identical at a fixed shape; without them, repeats part ways after 3 to 9 s | **the run-to-run source** |
| Compiled kernels specialised per shape (`torch.compile`, `dynamic=False`) | with deterministic algorithms, compiled b1 and b4 differ from the first frame, but the b4 arm is the broken one (next row), so the difference is that defect; uncompiled b1 and b4 are identical; inductor's batch-invariant mode changes nothing (bit-identical to the plain deterministic compile); the F test finds no shape effect in the compiled step | shape dependence of the compiled step not isolated (its deterministic form is broken at batch > 1); the uncompiled deterministic step is shape-free |
| Compiled step combined with deterministic algorithms at batch > 1 | DN pool at the kick rate (1.99 Hz), parity FAIL | a defect of that combination; not a fix |
| Amplification | Any rounding difference changes a spike within 0.4 s (GPU against CPU) or 3 to 9 s (GPU against GPU). After that the trains part ways while the rates do not. A new Poisson seed moves the features further (r 0.966) | what turns rounding into a spread of I |

## Pilot-level consequence

These values come from the pilots' own results. They are the stored values, not recomputed.

| Instance | I nominal, max difference over the 3 pilots | I T4.1 | I − I_ego nominal (sprint 8 against sprint 20) | I − I_ego T4.1 |
|---|---|---|---|---|
| connectome | **0.0121** | 0.0025 | **0.0121** | 0.0030 |
| N1-8b236d | 0.0004 | 0.0070 | 0.0003 | 0.0073 |
| N1-af82dc | 0.0067 | 0.0020 | 0.0029 | 0.0007 |
| N3c-8a1dad | 0.0069 | 0.0043 | 0.0051 | 0.0065 |
| N3c-6b2b2c | 0.0069 | 0.0054 | 0.0088 | 0.0033 |
| N5-a9f549, N5-695045 (two pilots) | | | 0.0033, 0.0054 | 0.0014, 0.0022 |

The connectome's 0.012 is the largest gap among the instances the pilots share. The others reach 0.007 on I
and 0.009 on I − I_ego. Those fit the engine SD measured here, 0.0019 (fresh runs) to 0.0034 (with the
pilots) per readout, which grows by √2 for a difference of two pilots and again for a difference of two
readouts (I and I_ego). The connectome's 0.012 does not fit the fresh runs: it is about 6 repeat SDs, or
4.5 fresh SDs, for a difference of two draws. Consequences for the K = 5 pilot (`96de8aa9cbfbd787`):

- Its connectome sits at the low end of the 11 realizations and below all 8 fresh runs: I nominal −0.0791
  against a seed0 mean of −0.0725 and a fresh mean of −0.0729 (fresh lowest −0.0749).
- Its connectome goal R² is near the bottom of the 11 realizations: 0.0052 against a seed0 mean of 0.0104
  and a lowest value of 0.0047.
- The leak (b) first round compares that value with the rung medians, using Delta 0.01. The goal R² SD of
  0.0042 (0.0039 on the fresh runs) is enough to move it by Delta in a rerun.
- The descriptive ranking ("the connectome lowest on T4.1"): the gap to the next instance is 0.010 (0.044
  against 0.054 on I − I_ego). With the T4.1 SD 0.0019 (0.0018 fresh) on a difference of two readouts,
  that is 0.010 / (0.0019 x √2) = 3.7 SDs; only the nominal SD 0.0034 applied to T4.1 would bring it to
  about two. If I and I_ego each carry their own engine noise (I_ego is not recomputed here, choice 2), the
  difference of two instances' I − I_ego has SD 0.0019 x 2 and the gap is 2.6 SDs. The ranking rests on
  single draws per instance and should still not be read as a property of the connectome.
- The leak (b) margin against N3c: connectome 0.0052 against the N3c median −0.0128 exceeds Δ 0.01 by
  0.0052 − (−0.0128) − 0.01 = 0.008, i.e. 0.008 / 0.0042 = 1.9 goal R² SDs (2.1 with the fresh SD 0.0039)
  from the verdict flipping.
- None of the three pilots is wrong as a readout source. Each is one draw.

## Options for the PI (none is taken here)

| Option | Effect | Cost (measured or computed here) |
|---|---|---|
| A. Batch-shape rule in the registration (one shape for all campaign states) | none: repeats at one shape spread as much as shapes do (F p 0.19 to 0.75) | none; no gain |
| B. Deterministic, uncompiled GPU step (`torch.use_deterministic_algorithms`, `compile_step=False`, CUDA graph kept) | bit-reproducible run to run and across batch shapes (two blocks, b1 and b4); still not equal to the CPU (parts ways after 5 to 8 s), so it is tied to the GPU, torch and CUDA versions | per block of 4 streams 22 s against 11 s compiled (about 2x); batch 1: 31 against 20 s; for a K = 5 pilot of 16 instances, about +45 min GPU on the 58 min (computed here from the state stage); a code change in `states.gpu_step` (not made) |
| C. CPU step for registered states | bit-reproducible, batch-invariant, equal across three pilots | 80 s per block of 2 streams on 6 threads (1,288 s for 16 blocks) against 9.5 s on the GPU; a K = 5 pilot at 4 streams about 11 h CPU (154 s per 4-stream block in sprint 20 x 256 blocks; computed here, not run) |
| D. Bound instead of fix: put the engine SD into the noise SD (with the pilots 0.0034 for I nominal, 0.0019 for T4.1, 0.0042 for goal R²; fresh runs alone 0.0019, 0.0018, 0.0039; per instance, per readout), or average R realizations per instance | keeps the fast step; the replay and Delta arithmetic carry the term; averaging divides the SD by √R | free for the bound; R x the states for averaging (16 instances x 16 blocks x b4 about 44 min GPU per realization) |
| E. Name the Poisson seed as a nuisance factor (the kicks are common to all instances by design) | one of two other seeds moved the connectome's I by 0.023 | 2.5 min GPU and 0.25 GB per seed for one instance at b2; at least 5 more seeds to estimate an SD |
| Not recommended | compiled step with deterministic algorithms (wrong at batch > 1), inductor batch-invariant mode (no effect) | |

Read B and D together. B makes a pilot reproducible, but its value is still one draw from the spread
measured here. D says how far that draw can sit from the mean.

## Runs

From the repository root, `export PATH=$HOME/.local/bin:$PATH`:

| Run (tmux) | Command | Wall | Notes |
|---|---|---|---|
| gpu-spread (GPU 0) | `scripts/polite_run.sh -c 6 -m 48G -g 0 -t gpu-spread -- uv run --frozen --extra frontend python -I scripts/gpu_step_shape_spread.py states --device cuda` | 07:20 to 07:55 (35 min) | 13 arms (9 x 16 blocks plus 4 probe arms x 2 blocks), own peak 6.38 GB allocated; cache read 72 s; capacity x1 to x2 on 19 engines, all but one at batch 1 |
| spread-cpu | `scripts/polite_run.sh -c 6 -m 32G -g none -t spread-cpu -- ... states --device cpu` | 07:20 to 07:43 | 16 blocks, 1,288 s state time |
| gpu-spread-probe (GPU 0) | the cuda command again, after the four second-probe arms were added | 07:57 to 08:00 | peak 2.14 GB |
| gpu-spread-seed (GPU 0) | `... states --device cuda --arms cuda-b2-seed2000` | 08:02 to 08:05 | peak 2.52 GB |
| report (CPU) | `scripts/polite_run.sh -c 6 -m 32G -g none -- ... report` (tmux spread-report2; rerun after review as spread-report3, which adds the fresh-run spread and the pair mean rates to `results.yaml` and rewrites `results.yaml`, `manifest.yaml` and the figure in place under the same key) | about 4.5 min | 14 full arms, 3 readouts each |

Each tmux session was killed after its run exited. GPU 0 only, nothing else of ours on any GPU. The GPU was
shared with another user's service (75.6 GB). No MLflow run.

## Outputs

- `data/derived/gpu_step_spread/cfad0be3b0d8417a/` (2.9 GB):
  - `states/<arm>/<block>.npz`: features and DN rates of the nominal and T4.1 rows, plus `arm.json`;
  - three cuda ledgers and one CPU ledger (`states_<device>_<time>.yaml`);
  - `results.yaml`;
  - `run_card.yaml` (git 910a790, dirty);
  - `manifest.yaml`. It hashes the inputs, not module bytes: the material config's sha256, the three
    pilot manifests' sha256 (whose state hashes are checked on reading), the teacher label directories,
    and the config hash `1b95aed1…`. It also lists 217 hashed outputs.
- A stray entry that was under the run directory for an hour: `states/states`, a self-referential symlink
  made at 09:11 by a scratch `ln -s` during the quality pass's re-check. The orchestrator removed the link
  at 09:43 (the link only; the `states` directory and its 19 arms are untouched, 217 outputs as before).
- Figures: `data/figures/E1_engine_gate/gpu-step-spread-cfad0be3b0d8417a/` (348 KB).
- `~/data/flybrain` went from 381 to 384 GiB (du).

## Choices made here (design, for review)

1. **The whole 16-block CV, not two or three blocks:** I only exists over the 16 blocks. The probes, which
   need parity only, run on two blocks.
2. **Only the scored rows are stored.** This keeps the outputs under 3 GB. As a result, I − I_ego is not
   recomputed per arm; the pilot-level table uses the pilots' stored values.
3. **One instance (the connectome).** The other instances' spread comes from the pilots' stored values, at no
   cost. No N1 GPU arm was run.
4. **The second seed arm was added after the first report**, when one seed gave +0.023. Disk allowed only one
   more.
5. **Pilot states used as three more realizations.** They were made by earlier code. `flybrain/core/torch_csr.py`
   is unchanged since the oldest pilot's commit, but the sprint 8 pilot's run card gives git 19ae599, dirty,
   and `flybrain/openloop/states.py` gained its GPU path (`gpu_step`, `g_drive`) only in the next commit
   (abb7c28); the sprint 14 pilot is from 101cb0f, after it. So "the same engine" for the sprint 8 pilot
   rests on an uncommitted tree. Its DN states pair with the fresh runs like any other pair (feature r
   0.994, first differing frame 211 to 460), so no code difference shows, but none is excluded. This
   matters because the pilots set the 0.012 gap (result 1).

## Open for the PI

- Which of B, C or D for registered campaign states, i.e. the D1 engine row: rate-level parity alone does
  not make states reproducible, and the I spread it leaves is a fifth (fresh runs) to a third (with the
  pilots) of Delta per readout.
- Whether the Poisson kick seed is a declared nuisance factor, and whether its variance enters the D2
  noise SD (needs more seeds).
- Whether `96de8aa9cbfbd787` stays the readout source, read as one draw with the SDs above.

## Verification

ruff check and format clean over the repository; `check_disclosure` OK; `verify_hashes` all files match;
full suite (`pytest tests sim analysis flybrain baselines`, CPU) 736 passed, 6 skipped. The new tests and
`tests/unit/test_openloop.py` under `polite_run -g 0`: 19 passed, the GPU test included. After the review
fixes (fresh-run spread and pair mean rates in the script, report rerun on CPU): ruff check and format
clean; full suite (`pytest -q tests/unit tests/invariance tests/golden tests/benchmark sim/tests`, CPU)
736 passed, 6 skipped; the new tests 7 passed, 1 skipped (GPU) on CPU; `check_disclosure` OK;
`verify_hashes` all files match. No GPU rerun.
