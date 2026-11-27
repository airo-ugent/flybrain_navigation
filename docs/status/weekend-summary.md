# Weekend summary for Monday (written 2026-10-10, evening, sprint 15; refreshed sprints 18 to 22, final pass 2026-10-11)

Everything below is a smoke under stand-ins for your open decisions (Poisson background 2 Hz at 0.06875 mV,
band 0.5 to 5 Hz, g_fe 0.05 for a 30 Hz target, ties_fixed, no synapse threshold, histamine excitatory,
s = 1, units off, N3c as the type-level rung, teacher at 1,024 samples with the 0.9 bar, g_hat zeroed where
its out-of-fold R² <= 0, HM-c kappa_c 0.25 m, the linear goal law (lambda 1e-4), 20 ms delay, all-visible
body masks, zero arm pose, the placeholder field set, walking speeds 0.8 to 1.5 m/s, 64 samples per pixel,
the GPU engine step with rate-level parity, flyvis on cuda in the GPU runs, and as references the twin
batch 20261009T083448Z, the bundle 12939da8702f1ac1, the sprint 10 closed-loop runs, the K = 5 pilot
820e04cfee7f207d and its bundle 050635f1c8d62d3b, the K = 5 pilot with ego streams and N5 96de8aa9cbfbd787;
the D1 note's stand-in paragraph is the full list).
Nothing is registered and no number here is a gate decision. Details and run ids are in the D1 note
(docs/decisions/d1-note-draft.md) and the D2 note (docs/decisions/d2-note-draft.md).

## What ran

Sprints 8 to 21 ran unattended from Friday evening (sprint 8 was running when the weekend plan was
committed at 18:34) to Sunday morning, each with a Fable review and a quality pass (in sprint 20 the
review stood in for the pass); sprint 22 ended Sunday 11:02 (its runs; review and fixes committed 11:35, c66f9c3). The board's "Weekend retrospective (2026-10-11)" gives the times, the
costs and what broke. The suite went from 535 to 738 tests (738 passed, 6 skipped at sprint 22's
verification, sim/tests included).

- Sprint 8 (Friday evening, GPU 0): full re-render coverage and render parity; the open-loop pilot on the
  GPU engine step (80 streams in 33 min instead of a day); the FlyWire replication mapping; the 164-row
  Shiu prediction list.
- Sprint 9: the full T4 degradation table, range encoders, the lesion machinery for H3, the benchmark
  scorer on stand-in data.
- Sprint 10: the closed loop in process (the whole chain drives the base in the twin, 12 episodes, six
  movies), closed-loop scoring, the operating point with the front end on.
- Sprint 11: the D2 pilot machinery (leak checks, SESOI, reliability, handicap, the random-instance
  sensitivity run, the preregistration skeleton); the Shiu gate's full run ended (0.878).
- Sprint 12: IL-GRU by DAgger, PPO-GRU in Isaac Lab, the Nav2 configuration, IL-N5 and IL-N6, the H4
  design and power simulation.
- Sprint 13: the first version of this summary and the D1 refresh, flyvis on the GPU in the controller,
  the batched closed loop (16 rooms through one controller), a storage inventory.
- Sprint 14 (Saturday afternoon): the front-end-on regime grid at 19 per rung (60 min GPU;
  wp1-regime-frontend-19.md); the FlyWire ladder at 19 seeds (64 min CPU; wp3-flywire-ladder-19.md); gates
  (b) to (d) at 30 trials through the whole chain (4.6 min, GPU peak 2.0 GB; the connectome meets the (d)
  rotation row at 15, 30 and 60 deg/s, one instance each of N1 and N3c, descriptive only;
  wp1-d1-gates-30.md); the K = 5 closed-loop directional smoke (wp3-closed-loop-k5.md), closed in sprint 17
  and rerun overnight under one steer rule.
- Sprint 15 (CPU): the D1 note and this page refreshed for sprint 14; the time-scaling step responses
  (L_fe + L_core 54.5 ms at the medians, 61.7 ms with the largest values; wp1-time-scaling-measured.md);
  the male-cns side of the replication gate (101 of 164 predictions map through `flywireType`, 86 of them
  "none"; wp1-shiu-malecns-map.md).
- Sprint 16 (CPU): the D2 statistics on the K = 5 pilot, on the uncorrected I (no ego streams;
  wp3-d2-stats-k5.md); the latency's final window fixed and the step responses rerun, every value moving
  by less than a bin width (the s = 3 margin from 0.13 to 0.12 ms); the D2 note refreshed.
- Sprint 17: the K = 5 chain closed on 22 runs; the pose residual found to be a steer-wrap bug, fixed in
  code, the 1e-4 bound kept (wp3-pose-check-bound.md); leak check (a) at K = 5 passes vacuously.
- Sprint 18 and the night: the male-cns structure ladder at 99 per rung (two CPU sessions of about 5 h)
  and the K = 5 chain rerun under the one steer rule (GPU 0, 22:12 to 03:33); the negative K = 5 drops
  explained by the path term after the goal time (`scripts/analyse_closed_loop_drops.py`,
  wp3-closed-loop-drops.md).
- Sprint 19 (CPU): the ladder merged into `ladder_floor/31e074741df015b7` (wp3-ladder-99.md); the one-rule
  K = 5 smoke closed, the drops explanation holding with 0 wraps; the drops script now refuses an existing
  output directory.
- Sprint 20 (GPU 0, 58 min, then CPU): the K = 5 pilot rerun with the ego streams and N5
  (`openloop_pilot/96de8aa9cbfbd787`) and the D2 statistics on I minus I_ego (wp3-d2-stats-k5-ego.md).
- Sprint 21 (GPU 0 35 min, CPU 23 min): the GPU step's batch-shape spread on the connectome over 16 blocks
  (wp1-gpu-step-spread.md, `gpu_step_spread/cfad0be3b0d8417a`, 2.9 GB).
- Sprint 22 (Sunday morning, GPU 0 52 min, CPU 10 min): the Poisson seed as a nuisance factor (eight
  further seeds for the connectome and one N1 instance on the same 16 blocks through the GPU step;
  wp1-poisson-seed-spread.md, `gpu_step_spread/c391143f66281030`, 4.3 GiB), and the weekend
  retrospective on the board. Over nine Poisson kick seeds the connectome's I spreads by
  SD 0.0074 (nominal) and 0.0068 (T4.1), N1-8b236d's by 0.0085 and 0.0053, 3 to 4.5 times the engine SD;
  the H1 statistic I − I_ego by 0.003 to 0.005, about the K = 5 SESOI gap (0.0055) and twice the
  reliability target (0.0025). The two networks do not detectably move together on I − I_ego (n = 9);
  no engine option removes this term.

## Findings that change the plan's expectations

1. **Render cost.** The path-traced eyes set the rate: 40 environment steps/s at 64 spp (0.02 of ledger
   A2), 138 at 16 spp and 64 environments (0.07); the closed loop is 55 to 57 times A1 + A2 with one environment (sprint 10)
   and 10.9 times with flyvis on the GPU and 16 rooms batched (sprint 13; the controller is then 0.031 per
   robot second, render most of the rest); PPO-GRU at
   11.3 steps/s would need about 490 hours per seed for A5's 20 M steps (A5 assumes about 2.8 h).
   Resolution is free, samples per pixel are not, and render noise grows with environments per batch.
2. **Regime with visual input fails.** Drive only, the connectome and 19 of 19 of each rung pass, but the
   drive alone passes too. With the front end on at 19 per rung (sprint 14) the connectome fails (1.64%
   above 100 Hz), N5 passes 15 of 19 against the rule's 18, N1 and N3c 0 of 19, and echo state passes
   nowhere, N5 included. Every N5 pass sits at the one grid point where the drive alone passes, with 91 to
   92% of its neurons at the drive-alone rate, so the count does not separate the network from its input.
3. **Type-level rung.** N3s and N3t sit below the floor; N3c clears it but fails its own 90% change check
   and behaves like the connectome in the regime runs. At docs/04 E2's 99 per rung on male-cns (sprint 19,
   `ladder_floor/31e074741df015b7`, wp3-ladder-99.md) the changed-share medians are N5 2.952, N1 1.894,
   N3c 0.826, each within 0.005 of the 19-seed values; every rung clears the 30% floor on 99 of 99 seeds;
   N1 passes its change check on 99 of 99 (edges changed 0.987), N3c fails it on 99 of 99 (0.676).
   FlyWire at 19 seeds agrees (N3c 0.9495, failing its check on 19 of 19 at 0.656; N5 and N1 clear the
   floor on all 19).
4. **The readout is noise on omega in closed loop.** Every core readout is below zero out of fold on the
   scripted route; in the loop it supplies 0.42 to 0.52 of omega, and N1 does not beat the goal law alone.
   The K = 5 pilot repeats it: all 11 refits are negative out of fold (-0.073 to -0.042) and every one
   sits at lambda 1e4, the top of the grid. The IL-GRUs predict part of omega out of fold from visual
   inputs (R² 0.18 to 0.29), so the label is learnable; the cores need docs/05's per-instance DAgger readout.
5. **Shiu replication fraction 0.878 against 0.85 on all 164** (144 of 164; a pass only under the
   all-164 denominator, which is yours to register). It hinges on the denominator: 107 of 164
   expectations are "no change" (a silent engine scores 0.65); directional rows give 0.807, the 58 rows
   without the Fig. 2 screen 0.759. Both would fail at 0.85.
6. **The pose residual was a steer-wrap bug, and fixing it changes nothing in the K = 5 picture.** A
   continuous steer joint crossing plus or minus 2 pi spun the module and pushed the base off the written
   pose; the fix is in code, the bound stays 1e-4 (wp3-pose-check-bound.md). The one-rule rerun of all 22
   batches: 0 wraps, every batch exit 0, residual 3.8e-5 to 5.5e-5; the same descriptive picture (every
   drop from nominal negative) with the same cause, the path term after the goal time (below;
   wp3-closed-loop-k5.md, wp3-closed-loop-drops.md).
7. **D2 statistics at K = 5, without and with the ego streams.** Without them (sprint 16, on the sprint
   14 pilot, the uncorrected I; wp3-d2-stats-k5.md) every I is below zero: rung medians N1 −0.052, N3c
   −0.063 (N5 borrowed from K = 2); split-half reliability 0.84; N1 needs 3,359 s of replay per held-out
   condition against the planned 1,800 s; leak check (b) finds both rungs goal-confounded, the verdict
   flipping in the role-swap run (subject N1-c11471); forecast modal equivalent (N1) and unresolved (N3c).
   With them (sprint 20, a pilot rerun with the ego streams and N5; wp3-d2-stats-k5-ego.md) the statistic
   is the registered I minus I_ego, on the K = 2 scale: positive for every instance (0.044 to 0.074 on
   T4.1) while I and I_ego are each below zero; rung medians N5 0.061, N1 0.066, N3c 0.058, so the SESOI
   floor of 0.01 binds (gap 0.0055); N1's noise asks for the 5,400 s cap of replay per held-out condition
   and N5 for 3,543 s; split-half reliability 0.46 (I_deg) and 0.79 (I_nom); leak (a) passes vacuously;
   leak (b) finds both rungs goal-confounded, the verdict flipping for the random subject (N5-bc57d5) in
   the role-swap run; both classes unresolved (forecast modal unresolved for N1, equivalent for N3c); the
   handicap calibration is now readable and fails at k = 2 per direction. The connectome's I minus I_ego
   is the lowest of all 16, but recomputing the same instance on the GPU moves it by up to 0.012, as much
   as the SESOI (item 10), and the Poisson seed by a further SD 0.0043 to 0.0053 (item 11).
8. **Time-scaling ceiling** (wp1-time-scaling-measured.md). L_fe + L_core is 54.5 ms at the medians, so
   s = 3 passes the strictest declared row by 0.12 ms and fails it with the largest values, 61.7 ms;
   s = 10 is inadmissible everywhere.
9. **The male-cns replication gate barely maps.** 101 of 164 predictions map through `flywireType`, 86 of
   them "none", so a silent engine scores 0.85 on the mapped subset and at most 0.62 is reachable over all
   164 (wp1-shiu-malecns-map.md).
10. **The GPU step's spread is run-to-run rounding, not batch shape** (sprint 21, wp1-gpu-step-spread.md,
    `gpu_step_spread/cfad0be3b0d8417a`). Two runs at one batch shape differ as much as two shapes (F test
    p 0.19 to 0.75). The source is the float32 atomic scatter-add, amplified by chaotic spiking: spike
    trains part ways after a median 0.4 s (GPU against CPU) while the DN rates agree to r 0.99998. Eight
    fresh runs spread by only a quarter to half of the 0.012 pilot gap (SD 0.0019 on the connectome's I,
    0.0034 with the three pilots pooled in): the gap is set by the stored pilots, which sit outside the
    fresh range (the sprint 8 pilot came from an uncommitted tree). The CPU step is bit-identical at every
    batch and sits inside the spread; the deterministic GPU step without torch.compile is bit-reproducible
    and shape-free at about 2x the state time.
11. **The Poisson kick seed spreads the statistic about as much as the SESOI gap** (sprint 22,
    wp1-poisson-seed-spread.md, `gpu_step_spread/c391143f66281030`). Over nine seeds on the same 16 blocks,
    I spreads by SD 0.0053 to 0.0085 (connectome and N1-8b236d, nominal and T4.1), 3 to 4.5 times the
    engine SD of item 10; the H1 statistic I − I_ego by 0.0031 to 0.0053 (the ego rows share the kicks, so
    part cancels); the leak (b) goal R² by 0.0093 to 0.0134, about Delta or above. The connectome's seed SD
    on I − I_ego T4.1 (0.0053) equals the K = 5 SESOI gap (0.0055) and is twice the reliability target
    (0.0025). The two networks do not detectably move together on I − I_ego, but with n = 9 only
    |r| >= 0.67 reaches p < 0.05, so a moderate shared part is not excluded. No engine option of item 10
    removes this term; fixing, averaging or carrying the seed is decision 6's second half.

## Decisions, in the order they unblock work (the D1 note's order)

The D1 items, numbered as in the D1 note's section 5, with the questions sprints 14 to 22 added:

1. Drive regime and which grid sets the operating point (drive only passes; with the front end on, the
   connectome, N1 and N3c fail and N5's 15 of 19 is a drive-alone pass; sprint 14,
   wp1-regime-frontend-19.md); the echo-state rule (it fails for every network under visual input); and
   whether the Poisson background reaches every neuron (under it GF DNp01 R fires tonically at about
   195 Hz on the connectome, so the gate (c) control half cannot be met at this point; wp1-d1-gates-30.md).
2. Band, and whether Poisson-driven neurons and input-driven VPNs count in it and in the 100 Hz share.
3. g_fe target and its calibration set (at 30 Hz about 7% of VPNs exceed 100 Hz).
4. Synapse threshold, weights variant, histamine and tie rule (they fix the source hash).
5. s and Delta t_fe, and the latency definition with its paired grey control (sprint 15; measured as a
   smoke: L_fe + L_core 54.5 ms at the medians, so s = 3 passes the strictest declared row by 0.12 ms and
   fails it with the largest values, 61.7 ms; s = 10 nowhere; wp1-time-scaling-measured.md).
6. Rate-level parity for the GPU engine row and the dt 1 ms input order, and, for registered campaign
   states, which of the sprint 21 options: the deterministic uncompiled GPU step (about 2x the state
   time), the CPU step (about 11 h per K = 5 pilot), or the engine SD 0.0019 to 0.0034 carried in the
   noise SD (sprints 20 and 21; wp1-gpu-step-spread.md); and, beside it, whether the Poisson kick seed is
   a registered nuisance factor, averaged over R seeds or carried in the noise SD (nine seeds spread the
   connectome's I − I_ego by SD 0.0043 to 0.0053; sprint 22, wp1-poisson-seed-spread.md).
7. Gate (a) reference and the render-parity criterion.
8. Added units and column assignment.
9. LPTC set and lesion form; the receding disc as a (b) control (not energy matched, ratio 1.99, it drives
   LPLC2 R harder than the loom; sprint 14); whether the CPU dry run and the two over-cap GPU attempts
   under `D1_gates_bcd/` may be deleted.
10. Type-level rung: N3c fails its own change check on male-cns at 99 of 99 seeds (sprint 19,
    wp3-ladder-99.md) and on FlyWire at 19 of 19; or N1 alone.
11. Shiu gate denominator and the supplement as a source (all 164 gives 0.878, a pass; the directional
    rows 0.807 and the 58 rows without the screen 0.759 fail at 0.85); the male-cns gate's mapping rule
    (`flywireType` only, 101 of 164, or the identical-name fallback, 158 of 164), side rule, drive form,
    denominator and bar (86 of the 101 mapped predictions are "none", so a silent engine scores 0.85 on
    the mapped subset and at most 0.62 is reachable over all 164; sprint 15, wp1-shiu-malecns-map.md).

Outside D1 but binding: the render setting against A2 and A5, the goal controller
in the loop (MPPI chain or linear law), whether the K = 5 pilot with ego streams 96de8aa9cbfbd787 (sprint
20) replaces 5a875502d72c72ad and 820e04cfee7f207d as the readout source, whether the planned 1,800 s
replay per held-out condition holds when N1 asks for the 5,400 s cap and N5 for 3,543 s
(wp3-d2-stats-k5-ego.md), the pose-check residual (a steer-wrap bug fixed in code, bound
kept at 1e-4; the one-rule chain rerun passed in every batch at 3.8e-5 to 5.5e-5, its x and y excess
unexplained; wp3-pose-check-bound.md), which pSPL is the closed-loop statistic (the drop's sign comes from
the path after the goal time; wp3-closed-loop-drops.md), and the storage deletions below.

In the D2 note's section 4 these are items 3 (render setting, A5), 7 (the readout source, the replay
length, the GPU step's spread and the Poisson seed) and 8 (goal controller, pSPL, pose-check residual);
its items 4 to 6 and 9 to 11 (teacher, g_hat and the second round of leak check (b), the sensitivity
run's form and the closed-loop Delta, H2 encoders, pilot blocks, descoping) are open too.

## Agent hangs and what changed

Two agent hangs are recorded. The second (sprint 11, the D2 statistics task) hung on a sed read of a results file under data/ that waited on a permission prompt; the workflow was stopped, the task rewritten as finish-and-report and resumed, and every prompt since says to read data/ with the Read tool or python -I (source: the orchestrator transcript, board ruling of 2026-10-11 04:50). The first: the first agent on sprint 8's GPU pilot hung on a destructive shell command
and was replaced (board, sprint 8). Separately, the Shiu run (a process, not an agent) hung for 5 hours on a lost worker after 4,319 of
4,320 trials; it now writes every trial and resumes. The task prompts now say: delete nothing (no rm;
stale directories are named, not removed), read files under data/ only with the Read tool or
`python -I`, never with sed, cat or grep, and detach any run over about 10 minutes with
`polite_run -t NAME`, confirm it started and return. Two other incidents had no agent behind them: two
Isaac segmentation faults in 44 twin batches (the overnight chain's one retry per batch caught the
second), and a reviewer's scratch `ln -s` that left a self-referential link inside the stored sprint 21
run directory (the link alone removed, nothing else touched); scratch work now never creates files or
links under data/ (board, quality pass after sprint 21).

## Storage

**388 GiB under ~/data/flybrain** (`du -sh`, Sunday 11:25, after sprint 22's 4.3 GiB; about 417 GB
decimal, computed here from the rounded GiB). The weekend's 400 GB line is read in du's GiB (orchestrator
ruling, board, 04:50), so the tree is 12 GiB under it; read in decimal GB, the inventory's unit, it is
already over. No further twin batch was launched after the ruling. Well under the ~2.5 TB Paper A
budget.

How it grew: 269.6 GB decimal (hard-linked files once) at the sprint 13 inventory
(docs/decisions/storage-inventory-2026-10-10.md: derived 217.2 GB, of which front-end cache 109.7, twin
batches 63.6, ladder 15.8, open-loop pilot 11.6, closed loop 8.5; cache 29.8; raw 20.0); 373 GiB after the
overnight runs; 381 GiB after sprint 20; 384 GiB after sprint 21; 388 GiB after sprint 22. The large additions since the
inventory: the sprint 14 K = 5 pilot (2.8 GB); the K = 5 chain (35.1 GB, 22 batch directories at about
1.6 GB each) and its one-rule rerun (another 35.1 GB); the ladder at 99 per rung (29.3 GiB for 240 new
instances); the sprint 20 pilot (7.6 GB); the sprint 21 spread run (2.9 GB); the sprint 22 seed run
(4.3 GiB).

Superseded directories, left in place for your approval (nothing was deleted):

- In the inventory's three groups (about 21 GB), with `scripts/storage_cleanup.sh`, which deletes nothing
  without `--yes` and a "yes" per group and has not been run: for example
  `E1_engine_gate/stale-predictions-hung_20261009T225458`, `openloop_pilot/stale-a1a1aa2675862a68`
  (4.5 GB), the first `T4.S-flicker` caches (5.0 GB), the closed-loop smoke and first-run directories,
  the first bundle `fa4848d3e398cca7`, the PPO preflight. Held back from the groups because the D1 note
  quotes numbers only they hold: the PPO preflight and the first front-end regime run
  `E1_regime_check/2cbb4846a89d8d9f`.
- From sprint 14, not yet in the groups: `D1_gates_bcd/bf57b5ea9e25dfb6` (CPU dry run),
  `D1_gates_bcd/e7f636a9991e039b` and `a4da1f2f5711d8d6` (over the GPU cap), each with its figures and
  movies; `closed_loop_batch/20261010T130645Z` (the 2 s flag smoke); the K = 5 pilot's figures under
  `data/figures/E3_pilot/e3-openloop-k5-820e04cfee7f207d/`, whose subtitle wrongly reads "K = 2 per rung"
  (the data are right; the figures were not regenerated).
- From sprints 15 to 19: the sprint 15 step run `E1_time_scaling/65908204c8bfaf82` and ceiling directories
  `time_scaling/456a2b52cd1c858b` and `518197fcb09d67f4` (superseded by the sprint 16 rerun);
  `leak_checks/955ef246ff622783` (the (b)-only run, superseded by `5a05f071061b7035`); the empty
  directories `closed_loop_batch/20261010T145054Z` (the lost pre-fix batch) and `20261010T211328Z` (the
  one-rule chain's crashed attempt); the 21-run scores `closed_loop_scores/bc7bbfe186ca1ee7`; the first two
  drops outputs `closed_loop_drops/0aa6271d08a2d4f1` and `42be05fe1c6f6ea0` with their figures
  `data/figures/E3_closedloop/drops-0aa6271d08a2d4f1/` and `drops-42be05fe1c6f6ea0/`.
- From sprints 20 and 21: `leak_checks/9f63eabd52e243c1` (the (b)/(c)-only run, superseded by
  `0d0047fcf8d5f8b3` with equal values; kept as the source both sprint 20 statistics runs hashed); the
  sprint 14 pilot `openloop_pilot/820e04cfee7f207d` (2.8 GB) and its statistics
  `D2_pilot_stats/02dff53bfac7d506` and `bf8ae5f33feda685`, superseded as the K = 5 statistic but still the
  uncorrected column and still read by the K = 5 closed-loop bundle.
- Kept as the pre-fix run, not superseded: `closed_loop_scores/8a93eeb4136554b2` and
  `closed_loop_drops/915cc2e468717660`.

## Running now: nothing

Sprint 22's seed run has ended: its states on GPU 0 at 10:42 (tmux `seed-spread`, exit 0) and its report
on the CPU at 11:02 (`seed-report`, exit 0; wp1-poisson-seed-spread.md, Runs). Nothing of ours runs on the
GPU or the CPU (tmux and nvidia-smi checked at 11:25; the GPU 0 processes are another user's services).

Everything else has ended: the K = 5 chain (tmux `closed-loop-k5`, 15:10 to 20:51 on Saturday, its pilot
included) and the rerun of its lost batch (`k5-rerun`, 20:52 to 21:03); the K = 5 leak check (a)
(`leak-k5`, 18:45 to 21:22, exit 0; `leak_checks/5a05f071061b7035`, MLflow 9b8c7a01; it passes vacuously
as at K = 2, refit R² under T4.4 connectome −0.1235, rung medians N1 −0.1169, N3c −0.1197, and its (b)
numbers equal the (b)-only run `955ef246ff622783` exactly; wp3-d2-stats-k5.md); one verification batch
under the new steer rule (`k5-verify`, `closed_loop_batch/20261010T194326Z`, 21:43 to 21:55, pose check
4.2e-5 with no wrap); the one-rule chain rerun (`closed-loop-k5-rule2`, 22:12 to 03:33, log and score
included, exit 0; outcome below); the ladder at 99 per rung (`ladder-99-a` and `ladder-99-b`, 22:20 to
03:17 and 03:30, both exit 0, merged at 03:35 into `ladder_floor/31e074741df015b7`; wp3-ladder-99.md); the
sprint 20 pilot and statistics (wp3-d2-stats-k5-ego.md) and the sprint 21 spread runs
(wp1-gpu-step-spread.md), and sprint 22's seed run (wp1-poisson-seed-spread.md).

**K = 5 chain outcome, one steer rule** (wp3-closed-loop-k5.md; a smoke under the stand-ins,
descriptive at K = 5; not a gate decision). Pre-fix values in brackets.

- **Runs.** All 22 batches ran under the steer edge rule, each 16 rooms for 30 s: the connectome and 5
  instances each of N1 and N3c, nominal and T4.1, 352 episodes.
  - Every batch exited 0 with every check passing; pose residual 3.8e-5 to 5.5e-5 against 1e-4 (pre-fix
    exit 1, 1.17e-4 to 1.82e-4), 0 steer wraps (pre-fix 575). x and y sit about three times above the
    old no-wrap level, yaw at it; the x and y excess is unexplained [verify].
  - One batch, N1-af82dc T4.1, ended in an Isaac segmentation fault on its first attempt (19.5 min
    lost) and passed on the retry. The crashed attempt left an empty directory,
    `closed_loop_batch/20261010T211328Z` (not deleted).
  - Batches took 11.5 to 22.0 min on the shared card (median 11.9), own GPU peak 9,493 to 9,749 MiB,
    under the 10 GB (10,240 MiB) cap;
    about 5.3 GPU-hours (pre-fix about 5.9 with the pilot and bundle, reused here). 35.1 GB on disk.
- **Scores.** `data/derived/closed_loop_scores/fa7693e98700cc28`, MLflow abc9d6bf. The pre-fix scores
  `8a93eeb4136554b2` (MLflow 28ee62ae) are kept as the pre-fix run; the chain's 21-run
  `bc7bbfe186ca1ee7` stays superseded. Nothing is deleted.
- **The connectome sits below the 80th percentile of both rungs.** Its T4.1 pSPL is 0.495 (0.495),
  against N1 0.513 (0.514) and N3c 0.498 (0.498); `holds` is null below K = 49.
- **Every drop from nominal is negative:** connectome -0.009 (-0.011), N1 mean -0.015 (-0.014), N3c
  mean -0.008 (-0.0075).
  - T4.1 shortens the executed path more than it lowers progress (connectome path 5.36 to 5.14 m,
    progress 4.30 to 4.24 m), so pSPL rises in 12 of 16 rooms.
  - The cause holds without the wraps: the path term after the loop reaches the goal region carries
    the sign (+0.0245 from the after-goal path alone, mean over all 176 pairs with the contact pairs 0
    by the clip; +0.0280 over the 154 arriving pairs, positive in 153 of them); before
    10 s the drop is positive on every arm (wp3-closed-loop-drops.md, `closed_loop_drops/a972dbb2fa99611e`).
- **Episodes.** No episode succeeds. Rooms e01 and e09 end in a people contact in every batch.
- **Outputs.**
  - Figures: `data/figures/E3_closedloop/scores-fa7693e98700cc28/` and `drops-a972dbb2fa99611e/` (light
    and dark); the pre-fix ones under `scores-8a93eeb4136554b2/` and `drops-915cc2e468717660/`.
  - Tile movie (connectome nominal, rooms e00 to e03, 30 s):
    `data/animations/E3-closedloop/20261010T201213Z/tiles.mp4` (log MLflow 07787559). The pre-fix
    movies stay under `20261010T185159Z/` and `20261010T134325Z/`.
- **What it says.** With readouts that carry no held-out information, this says nothing about the
  networks.

## Where to look

- **Dashboards.** The status page (127.0.0.1:5001, started by `scripts/dashboard.sh`; it shows this page)
  and MLflow (127.0.0.1:5000); from the laptop `ssh -N -L 5000:localhost:5000 -L 5001:localhost:5001
  mammoet`.
- **The board**, docs/status/progress.md: the decisions per sprint, the orchestrator rulings, and the
  weekend retrospective at its end.
- **The notes**: docs/decisions/d1-note-draft.md (section 5 is the decisions list above) and
  docs/decisions/d2-note-draft.md (section 4).
- **The records of sprints 14 to 22**, under docs/decisions/:
  - sprint 14: wp1-regime-frontend-19.md, wp3-flywire-ladder-19.md, wp1-d1-gates-30.md,
    wp3-closed-loop-k5.md (closed in sprint 17, one-rule results since sprint 19);
  - sprint 15: wp1-time-scaling-measured.md (rerun in sprint 16), wp1-shiu-malecns-map.md;
  - sprint 16: wp3-d2-stats-k5.md (leak check (a) added in sprint 17);
  - sprint 17: wp3-pose-check-bound.md;
  - sprints 18 and 19: wp3-closed-loop-drops.md, wp3-ladder-99.md;
  - sprint 20: wp3-d2-stats-k5-ego.md;
  - sprint 21: wp1-gpu-step-spread.md;
  - sprint 22: wp1-poisson-seed-spread.md (outputs `gpu_step_spread/c391143f66281030`, figures
    `data/figures/E1_engine_gate/gpu-step-spread-c391143f66281030/`).
- **Storage**: docs/decisions/storage-inventory-2026-10-10.md and `scripts/storage_cleanup.sh` (not run).
- **Movies** under data/animations/, figures under data/figures/.
