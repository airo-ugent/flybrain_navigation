# WP1 record: the Poisson seed as a nuisance factor in the pilot statistic (sprint 22, task 1)

Status: 2026-10-11, runs done (GPU 0 states exit 0, CPU report exit 0 on the second attempt). **A smoke
under the stand-ins**, not a gate decision or a registration. It follows result 3 of wp1-gpu-step-spread.md
(sprint 21): shifting the Poisson seed by 1,000 moved the connectome's I by +0.023 on both streams, a shift
of 2,000 by −0.001 and +0.004, against an engine run-to-run SD of 0.0019 and Delta 0.01. Two draws could
not say how large the seed's spread is, so this record measures it with nine seeds for two networks.

**Stand-ins in force** (open PI decisions, not pre-empted): ties_fixed; no synapse threshold; histamine
excitatory; N3c as the type-level rung; Poisson background 2 Hz at gain 0.06875 mV; band 0.5 to 5 Hz; g_fe
0.05; s = 1; units off; teacher at 1,024 samples with the 0.9 bar; g_hat zeroed where its out-of-fold R² is
at or below 0; label lag 0; the GPU step with rate-level parity; the 16-room batch 20261009T083448Z with its
renders (nominal and ego-motion-only) as the material.

## Result in five lines

1. **The seed spreads I three to four times as much as the engine does.** Over nine seeds, the connectome's
   I has SD 0.0074 on nominal and 0.0068 on T4.1 (ranges 0.019 and 0.018); N1-8b236d has 0.0085 and 0.0053.
   The engine SD of sprint 21 is 0.0019 and 0.0018 (F(8, 7) p ≤ 0.005 for every network and stream).
2. **The registered H1 statistic, I − I_ego, spreads less but still about half of Delta:** SD 0.0043
   (nominal) and 0.0053 (T4.1) for the connectome, 0.0052 and 0.0031 for N1. The ego rows share the kicks of
   their batch, and I and I_ego move together across seeds (r 0.70 to 0.82), so the difference cancels part
   of the seed term. The leak (b) goal R² spreads most: SD 0.0134 (connectome) and 0.0093 (N1).
3. **The seed does not move the two networks together on I − I_ego** (r −0.36 nominal, +0.25 T4.1, p 0.35
   and 0.52). On raw I the correlation is moderate and not significant (r 0.45 and 0.52, p 0.22 and 0.15).
   On goal R² it is strong (r 0.81, p 0.008). With n = 9 only |r| ≥ 0.67 reaches p < 0.05, so "not shared"
   means "no large shared part": a moderate one (r up to 0.8 on I − I_ego T4.1) is not excluded.
4. **For D2:** the connectome's seed SD on I − I_ego T4.1 (0.0053) equals the K = 5 SESOI gap (0.0055) and is
   twice the reliability target (0.0025, a quarter of Delta). A difference of two instances under one seed
   draw (connectome − N1 here) has SD 0.0054 (T4.1) to 0.0079 (nominal). The engine options of sprint 21
   (deterministic step, CPU step) do not touch this term.
5. **One side finding on the engine:** the unshifted arm here (the pilots' seed, batch 4) gives the
   connectome I nominal −0.0666, above all eight fresh runs of sprint 21 (z 3.4 against them). With it, the
   fresh engine SD on nominal is 0.0027, not 0.0019; T4.1 (0.0017) and goal R² (0.0036) do not move. The
   stored sprint 20 pilot, same seed and same batch shape, sits 0.0125 lower (−0.0791).

## What changed

| Path | Lines | What |
|---|---|---|
| `scripts/gpu_step_shape_spread.py` | 651 (531 before; 638 after the quality pass after sprint 22) | An arm may name a network (`network`, default the connectome); the config lists further networks (`networks`, name to instance directory) and the stored feature dtype (`features_dtype`, default float32). These three fields are left out of every dump at their defaults (`LATER`, `drop_later_defaults`), so the sprint 21 config keeps its output key `cfad0be3b0d8417a`, its config hash `1b95aed1…` and its arms' `arm.json` byte for byte (checked). `states` loads one weight matrix per network; `report` adds I − I_ego per arm when `ego/<c>` is scored, restricts the sprint 21 `spread` and the DN-state pairs to one network (the connectome; unchanged for sprint 21), adds `seed_spread` (per network and shape with two or more seed offsets: values, n, mean, SD, range; Pearson r and p between networks over shared offsets) and a second figure `seed_spread`, hashes the instances' manifests and records the config path it ran; `pilot_spread` keeps only the readouts every pilot stored (I_ego has no `ego/<c>`; the report's first attempt failed there, see Runs). `--config` was already there |
| `experiments/E1_engine_gate/gpu_step_seed_spread.yaml` (new) | 60 | material `blocks.yaml`; the sprint 20 pilot only (`s20-b4`); the connectome and N1-8b236d; scored nominal, T4.1, ego/nominal, ego/T4.1; `features_dtype: float16`; shape b4; 18 arms |
| `tests/unit/test_gpu_step_spread.py` | 217 (172 before) | 2 new tests (10 in all, 9 CPU): the later fields leave the sprint 21 dumps unchanged and unknown networks are refused; `seed_spread` groups, statistics and correlation, with repeats, pilots, the CPU and a lone shape kept out |

No change to `flybrain/`, to the pilot script or to the sprint 21 config.

**Sprint 21 outputs reproduced.** The sprint 21 report was rerun into the scratchpad with `--root` on the
stored states (file links made in the scratchpad only, nothing created under `data/`): every key of the
stored `results.yaml` is equal except `report_wall_s`; one key is added (`seed_spread`, connectome at b2 over
offsets 0, 1,000 and 2,000); the manifest's config path and config hash are equal, its sources gain
`instances`; both PNG figures are byte-identical (the SVGs differ only in matplotlib's random element ids); a
`seed_spread` figure is added.

## Design

- **Networks:** the connectome (identity `abdbef8fd7035e0b`) and N1 `8b236d4a81471fd0`, the N1 instance with
  ladder seed 0 (its `manifest.yaml`, read with python -I). Both are in the sprint 20 pilot's instance list
  (checked by the script).
- **Material and operating point:** as sprint 21. The 16 scene blocks of `blocks.yaml`, whose operating
  point, seed, input map and weights variant equal the sprint 20 pilot's run card (checked). g_fe 0.05 from
  that pilot. Core seed of block i: 0 + i + the arm's offset.
- **Step and shape:** the compiled, graph-captured GPU step at the K = 5 pilot's batch, b4 = (nominal, T4.1,
  ego/nominal, ego/T4.1). The kicks of a block are drawn once and tiled to every row of the batch, so the
  four streams of one arm share their kicks.
- **Seeds:** offset 0 (the pilots' seed) and offset = 1,000 x k for k = 3 to 10. This continues sprint 21's
  1,000 and 2,000 (run at b2, not repeated here); every block's core seed stays distinct across offsets.
  One run per arm: the engine SD is known from sprint 21, and each seed arm carries one engine draw too.
- **Stored rows:** all four streams, so I − I_ego is computed per arm as I(c) − I(ego/c) over the 16 blocks
  (the pilot's `ego-src/<c>` minus `ego/<c>`, which here cover the same 16 blocks). Features are stored in
  float16 to stay under 5 GB (4.3 GiB against 8.6 GiB in float32). **Effect of float16 on I**, measured on
  three stored sprint 21 arms (cuda-b2-r0, cuda-b4-r0, cuda-b2-seed1000), each cast to float16: at most
  1.0e-5 on I and 7e-6 on goal R², about 200 times below the engine SD.
- **Report:** per arm and readout as sprint 21 (RO-lin, nested CV over the 16 blocks, on e⊥; the leak (b)
  first-round goal R² on the nominal states). Per network: SD and range over the nine seeds. Across the two
  networks: Pearson r over the nine shared offsets, two-sided p. The sprint 20 pilot's stored connectome
  states join as a tenth arm (offset 0, not part of the seed statistics).

## Results (smoke)

I is the out-of-fold R² on e⊥; raw I is below zero for every arm, as in all pilots. Goal R² is leak check
(b), first round.

### Per seed

| Offset | Connectome I nominal | I T4.1 | I − I_ego nominal | I − I_ego T4.1 | goal R² | N1 I nominal | I T4.1 | I − I_ego nominal | I − I_ego T4.1 | goal R² |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | −0.0666 | −0.0772 | 0.0517 | 0.0396 | 0.0108 | −0.0647 | −0.0580 | 0.0562 | 0.0585 | −0.0676 |
| 3,000 | −0.0766 | −0.0797 | 0.0448 | 0.0408 | 0.0141 | −0.0551 | −0.0572 | 0.0678 | 0.0650 | −0.0779 |
| 4,000 | −0.0628 | −0.0640 | 0.0526 | 0.0470 | −0.0028 | −0.0555 | −0.0532 | 0.0556 | 0.0600 | −0.0813 |
| 5,000 | −0.0706 | −0.0694 | 0.0518 | 0.0514 | 0.0109 | −0.0479 | −0.0487 | 0.0623 | 0.0656 | −0.0683 |
| 6,000 | −0.0588 | −0.0616 | 0.0597 | 0.0527 | 0.0022 | −0.0532 | −0.0518 | 0.0607 | 0.0670 | −0.0796 |
| 7,000 | −0.0772 | −0.0794 | 0.0523 | 0.0497 | 0.0033 | −0.0660 | −0.0606 | 0.0534 | 0.0627 | −0.0679 |
| 8,000 | −0.0744 | −0.0751 | 0.0475 | 0.0489 | −0.0161 | −0.0527 | −0.0521 | 0.0616 | 0.0629 | −0.0936 |
| 9,000 | −0.0739 | −0.0704 | 0.0559 | 0.0536 | 0.0331 | −0.0717 | −0.0644 | 0.0576 | 0.0641 | −0.0637 |
| 10,000 | −0.0584 | −0.0658 | 0.0530 | 0.0416 | 0.0025 | −0.0471 | −0.0494 | 0.0683 | 0.0678 | −0.0742 |
| sprint 20 pilot (stored, offset 0) | −0.0791 | −0.0738 | 0.0465 | 0.0442 | 0.0052 | −0.0613 | −0.0589 | 0.0594 | 0.0597 | |

The pilot row's connectome values are recomputed from its stored states; its N1 values are the pilot's own
results (its N1 goal R² is not in this report).

### Spread over the nine seeds

| Readout | Connectome SD, range (mean) | N1 SD, range (mean) | Engine SD (sprint 21, connectome) | Seed SD / engine SD | r across seeds, p (n = 9) |
|---|---|---|---|---|---|
| I nominal | **0.0074**, 0.0187 (−0.0688) | **0.0085**, 0.0246 (−0.0571) | 0.0019 (0.0027 with this run's offset-0 arm) | 3.9; 4.5 | +0.45, 0.22 |
| I T4.1 | **0.0068**, 0.0180 (−0.0714) | **0.0053**, 0.0156 (−0.0550) | 0.0018 | 3.8; 2.9 | +0.52, 0.15 |
| I − I_ego nominal | **0.0043**, 0.0149 (0.0521) | **0.0052**, 0.0148 (0.0604) | not measured (sprint 21 stored no ego rows) | | −0.36, 0.35 |
| I − I_ego T4.1 | **0.0053**, 0.0139 (0.0473) | **0.0031**, 0.0093 (0.0637) | not measured | | +0.25, 0.52 |
| goal R² | **0.0134**, 0.0492 (0.0065) | **0.0093**, 0.0299 (−0.0749) | 0.0039 | 3.4; 2.4 | **+0.81, 0.008** |
| I ego/nominal, ego/T4.1 | 0.0060, 0.0069 | 0.0062, 0.0050 | | | +0.55, 0.12; +0.51, 0.16 |

Computed here from `results.yaml`:

- **Uncertainty of the SDs:** with n = 9 a sample SD has a 95% interval of about 0.68x to 1.92x its value
  (chi-square, 8 df). For example, 0.0074 gives 0.0050 to 0.0142, and 0.0053 gives 0.0036 to 0.0102.
- **The seed term alone:** each seed arm also carries one engine draw. Removing the engine variance (0.0019,
  0.0018, 0.0039; for N1 the connectome's engine SD is assumed) leaves 0.0072 and 0.0065 for the
  connectome's I nominal and T4.1, and 0.0083 and 0.0050 for N1. The engine part is small.
- **Seed against engine:** F = (seed SD / engine SD)² on (8, 7) df, from the stored engine SDs (0.00186, 0.00178), is
  15.9 and 14.5 (connectome), 21.0 and 8.9 (N1), p 0.0003 to 0.005.
- **Against Delta 0.01 and the 0.012 pilot gap:**
  - On I the seed SD is 0.53 to 0.85 of Delta and the range is 1.6 to 2.5 Delta.
  - On I − I_ego the SD is 0.31 to 0.53 of Delta.
  - The connectome's nominal range (0.019) exceeds the 0.012 pilot gap. That gap, however, lies between
    pilots run at the same seed, so it is not a seed effect (wp1-gpu-step-spread.md).
- **Sprint 21's two shifted seeds** (batch 2, so another engine draw as well): seed 1,000 at −0.0493
  (nominal) and −0.0525 (T4.1) lies 2.6 and 2.8 SDs above this nine-seed mean, outside the nine-seed range.
  Seed 2,000 lies inside it.
- **Connectome against N1, per seed:** I − I_ego on T4.1 differs by −0.0165 on average (SD 0.0054), and on
  nominal by −0.0083 (SD 0.0079). N1 sits above the connectome at 9 of 9 seeds on both streams.
- **Correlation, 95% intervals (Fisher z, n = 9):**
  - I nominal: r 0.45, −0.30 to 0.86;
  - I T4.1: r 0.52, −0.22 to 0.88;
  - I − I_ego nominal: r −0.36, −0.82 to 0.40;
  - I − I_ego T4.1: r 0.25, −0.50 to 0.78;
  - goal R²: r 0.81, 0.32 to 0.96.

**What n = 9 can and cannot show.** It can show a strong shared seed effect: goal R² moves with the seed in
both networks (r 0.81, p 0.008). It can also show that the seed's spread is real against the engine's (F
p ≤ 0.005). It cannot show that the effect on I or I − I_ego is unshared, because the intervals above reach
r 0.78 to 0.88. It cannot pin the seed SD closer than a factor of about 2. And it says nothing about the
other 14 instances, which may respond to the seed differently.

### DN states

Every pair of arms passes rate parity (docs/04: r ≥ 0.95, at least 90% within). The frame features of two
seeds agree to r 0.925 to 0.966; the same-seed pair (this run's offset 0 against the stored sprint 20 pilot)
agrees to 0.994, as sprint 21's same-seed pairs did. Every pair differs from frame 0. That says nothing
here: float16 storage rounds the features, so no two arms are bit-identical.

Figure (light and dark, png and svg; the title carries the smoke status):
`data/figures/E1_engine_gate/gpu-step-spread-c391143f66281030/seed_spread`. Left and middle: I nominal and
T4.1 for each seed offset and network, with each network's seed mean dashed and its SD in the legend. Right:
each network's deviation from its own seed mean, plotted against the other's for each seed, nominal and
T4.1, with r and p. The same directory holds `i_spread`: the sprint 21 view (I for each connectome arm, and
the pairs of arms).

## Consequence for the D2 noise model

The D2 note's K = 5 numbers (wp3-d2-stats-k5-ego.md) are:

- **Statistic:** I − I_ego on T4.1.
- **Rung medians:** N1 0.0662 (best), N5 0.0607, N3c 0.0578. The SESOI gap is 0.0055, so 0.2 x gap is
  0.0011 and the floor Delta 0.01 binds.
- **Reliability target:** the split-half noise SD of paired differences must stay below a quarter of
  max(null SD, Delta), i.e. 0.0025.

Against these:

- **One instance, one seed draw:** SD 0.0031 (N1) to 0.0053 (connectome) on I − I_ego T4.1. That is 0.6 to
  1.0 times the SESOI gap and 1.2 to 2.1 times the reliability target. The connectome enters H1 as a single
  instance, so its seed term is not averaged away: half of Delta.
- **Connectome against one instance (both under the same seed):** SD 0.0054 (T4.1) to 0.0079 (nominal),
  because the seed effect on I − I_ego is not detectably shared. The kicks are common to every instance by
  design, but common kicks do not give a common shift.
- **Rung medians:** if each instance's seed term were independent, a K = 5 median would carry about
  1.2 x 0.004 / √5 ≈ 0.002 (computed here, an assumption, not measured), and a difference of two rung
  medians about 0.003. The SESOI gap 0.0055 would then be about 2 seed SDs. Delta stays at its 0.01 floor
  either way, so the seed does not change Delta. It changes how far one pilot's ranking or one connectome
  value can be read.
- **The split-half SD may already contain part of this term.** The D2 split-half noise SD (halves =
  alternate blocks, each block with its own kick seed) samples kicks and scenes together. The seed SD here
  is the kick part alone, on fixed scenes. Whether adding it to the noise SD double-counts was not tested;
  testing it needs the split-half statistic recomputed on these seed arms.
- **Whether more blocks shrink the seed term was not tested.** Longer replay (more blocks, each with its own
  kick seed) should shrink it if the per-block kick effects are independent: 1/√blocks would take 0.0053 at
  16 blocks to 0.0016 at the 5,400 s cap (180 blocks; computed here).
- **The descriptive ranking of sprint 20** ("connectome lowest on T4.1", gap 0.010 to the next instance,
  0.044 against 0.054) now has a seed SD of 0.0053 on the connectome's side alone. Read as one draw, it is
  about 1.3 SDs of a two-instance difference (0.010 / (0.0053 x √2), computed here, taking the other
  instance's seed SD equal to the connectome's and the two as independent). N1-8b236d stays above the connectome at every one of the nine seeds.
- **The leak (b) first round** compares the connectome's goal R² with the rung medians, using Delta 0.01.
  The goal R² seed SD (0.0134 connectome, 0.0093 N1) exceeds Delta. The shared part (r 0.81) cancels in a
  connectome − N1 difference, but only between instances run under the same seed.

## Options for the PI (none is taken here)

| Option | Effect | Cost (measured here or computed) |
|---|---|---|
| A. **Fix the seed as a registered nuisance factor**: the per-block kick seeds (seed + block index) listed in the registration, the same for every instance and arm | the pilot becomes one realization of a declared factor; reproducible up to the engine SD (0.0019 to 0.0027), or exactly with sprint 21's option B or C; the inference is conditional on that kick draw, and the seed SD measured here (0.003 to 0.005 on I − I_ego) is left out of the test | none at run time; a sentence in the registration |
| B. **Average R seeds per instance**: I (or I − I_ego) as the mean over R kick realizations | divides the seed SD by √R: R = 4 takes the connectome's I − I_ego T4.1 from 0.0053 to 0.0027, R = 5 to 0.0024 (below the 0.0025 target) | R x the state time and disk. Measured here: 157 to 205 s GPU per instance and seed at b4 (median 163 s; 16 blocks, 4 streams), 0.24 GiB per instance and seed with the scored rows in float16. A K = 5 pilot (16 instances) is about 44 min GPU per realization (16 x 163 s, computed; sprint 20 measured 58 min with everything else); R = 4 adds about 3 x 58 min ≈ 2.9 h GPU and about 23 GiB of disk if the states are stored as the pilot stores them (every stream, float32; 7.6 GiB per realization), which does not fit under the 400 GiB line today (388 GiB now); about 11.5 GiB in this run's form (the scored rows in float16, 3 x 16 x 0.24 GiB, computed here), which fits |
| C. **Carry the seed SD in the noise SD**: add the measured seed variance per instance to the replay and Delta arithmetic | keeps one realization; the noise SD of a connectome − instance difference rises to about 0.005 to 0.008, and the reliability rule (0.0025) can then be met only if longer replay shrinks the seed term (untested); may double-count what the split-half SD already holds | free at run time; the seed SD per rung would need measuring on more instances (2.7 min GPU per instance and seed) |

These options act on a different term from sprint 21's engine options. The engine options make one
realization reproducible but do not change its distance from the seed mean. The seed SD is about 3 to 4
times the engine SD, so a fixed engine with a free seed leaves most of the spread. A and B combine with
any engine option.

## Runs

From the repository root, `export PATH=$HOME/.local/bin:$PATH`:

| Run (tmux) | Command | Wall | Notes |
|---|---|---|---|
| seed-spread (GPU 0) | `scripts/polite_run.sh -c 6 -m 48G -g 0 -t seed-spread -- uv run --frozen --extra frontend python -I scripts/gpu_step_shape_spread.py states --device cuda --config experiments/E1_engine_gate/gpu_step_seed_spread.yaml` | 09:50:40 to 10:42:16 (52 min) | 18 arms x 16 blocks; arm wall 157 to 205 s (sum 2,992 s), cache 69 s; own peak 6.01 GB allocated; exit 0. GPU 0 was shared with another user's services (75.6 GB plus 0.7 GB); nothing of ours on GPU 1 |
| seed-report, first attempt (CPU) | `scripts/polite_run.sh -c 6 -m 32G -g none -t seed-report -- uv run --frozen --extra frontend python -I scripts/gpu_step_shape_spread.py report --config experiments/E1_engine_gate/gpu_step_seed_spread.yaml` | 10:42 to 10:52 | exit 1 in `pilot_spread` (KeyError `ego/nominal`: the pilot's I_ego table holds conditions only); nothing written but the log; fixed in the script |
| seed-report (CPU) | the same command | 10:52:30 to 11:02:22 | exit 0; 19 full arms, 7 readouts each, 81 DN-state pairs; report 587 s |
| repro21 (CPU, scratch) | `... gpu_step_shape_spread.py report --root <scratchpad>/repro21` | 09:51 to 09:56 | the sprint 21 report on its stored states, into the scratchpad; exit 0; compared above |
| f16check (CPU, scratch) | a scratch script: I and goal R² of three stored sprint 21 arms in float32 and cast to float16 | 09:51 to 09:54 | exit 0; differences at most 1.0e-5 |

Each tmux session was killed after its run exited. No MLflow run. The `seed_spread` figure was redrawn
after the report from `results.yaml`, with the legends moved below the axes and the scatter given its own
colours (only the four figure files changed; `results.yaml` and `manifest.yaml` as the report wrote them).

## Outputs

- `data/derived/gpu_step_spread/c391143f66281030/` (4.3 GiB):
  - `states/<arm>/<block>.npz` (features float16, DN rates float32, four rows) and `arm.json` for 18 arms;
  - the cuda ledger `states_cuda_20261011T104214.yaml`;
  - `results.yaml`;
  - `run_card.yaml` (git 7dad499, dirty);
  - `manifest.yaml`. It hashes the inputs, not module bytes: the config path and hash (`49deb47c…`), the
    material config's sha256, the sprint 20 pilot's manifest sha256 (its state hashes are checked on
    reading), the teacher label directories, and the two instances' manifest sha256 (connectome
    `36302ee6…`, N1-8b236d `b5e3a864…`). It also lists 309 hashed outputs.
- Figures: `data/figures/E1_engine_gate/gpu-step-spread-c391143f66281030/` (`seed_spread` and `i_spread`,
  light and dark, png and svg; 672 KiB by `du -sh`, 674,511 bytes).
- `~/data/flybrain` went from 384 to 388 GiB (`du -sh`).
- **Stale outputs: none.** The first report attempt wrote nothing under `data/`. The sprint 21 directory
  `cfad0be3b0d8417a` was read only. The scratch reproduction lives in the session scratchpad: its 211 file
  links point into that directory's states, and none was made under `data/`.

## Choices made here (design, for review)

1. **Batch 4, not batch 2.** The K = 5 pilot's shape carries the ego rows, which I − I_ego needs, at no
   extra GPU time. Sprint 21's seed arms ran at b2 and are not pooled with these.
2. **float16 features.** All four rows of 18 arms in float32 would take 8.6 GiB, against the 5 GB budget.
   Its effect on I is measured (at most 1e-5).
3. **One N1 instance**, seed 0 of the ladder, which the pilots all carry. Its engine SD is assumed equal to
   the connectome's.
4. **One run per arm.** Each seed value therefore carries one engine draw; the seed term alone is given
   above with the engine variance removed.
5. **The sprint 20 pilot as the only pilot** of this config (its shape and its streams). It gives g_fe and
   the labels, and its stored connectome states join as a tenth arm.

## Open for the PI

- Whether the Poisson kick seed is a registered nuisance factor (A), averaged over (B, with R), or carried
  in the noise SD (C). This sits beside the sprint 21 engine choice and does not replace it.
- Whether the D2 split-half noise SD already holds the kick term (test: the split-half statistic on these
  seed arms), and whether longer replay shrinks it.
- Whether the seed SD is needed per rung (more instances, about 2.7 min GPU per instance and seed).

## Verification

- ruff check and format clean over the repository.
- Full suite (`pytest tests sim analysis flybrain baselines`, CPU): 738 passed, 6 skipped.
- The spread tests: 9 passed, 1 skipped (GPU) on CPU.
- The sprint 21 key, config hash and 19 `arm.json` files unchanged (checked against the stored files with
  python -I).
- The sprint 21 report rerun into scratch: equal (above).
