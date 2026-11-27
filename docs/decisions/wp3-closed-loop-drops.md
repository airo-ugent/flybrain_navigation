# WP3 record: why the K = 5 drops from nominal are negative (sprint 18, task 2; sprint 19, task 2)

Status: done 2026-10-10 (analysis of stored episodes, CPU, read-only); the one-rule answers added
2026-10-11 (sprint 19, task 2; section "The one-rule answers" below). **A smoke, not a result, and not a
gate decision or a registration.** No criterion is applied and the scorer is unchanged. The sprint 18
numbers come from the 22 pre-fix K = 5 batches of wp3-closed-loop-k5.md (scores `8a93eeb4136554b2`), which
carry the steer-wrap artefact of the old steer rule from t = 11.6 s on (wp3-pose-check-bound.md). The
sprint 19 numbers come from the 22 one-rule batches (scores `fa7693e98700cc28`), which carry no wrap.

## Stand-ins in force (open PI decisions, not pre-empted)

Poisson background 2 Hz at gain 0.06875 mV, band 0.5 to 5 Hz, g_fe 0.05, ties_fixed, no synapse
threshold, histamine excitatory, s = 1, units off, N3c as the type-level rung, the GPU engine step with
rate-level parity. Also every closed-loop stand-in of wp3-closed-loop-k5.md: the teacher at 1,024 samples,
g_hat zeroed, HM-c kappa_c 0.25 m, the linear law as u_goal (lambda 1e-4), 20 ms delay, all-visible masks,
zero arm pose, the placeholder field set, walking speeds 0.8 to 1.5 m/s, 64 spp, flyvis on cuda, twin batch
20261009T083448Z, bundle 050635f1c8d62d3b, no rate limit, the route as the global path, whole-episode pSPL.

## What exists

| Path | Lines | What |
|---|---|---|
| `scripts/analyse_closed_loop_drops.py` (new; sprint 19: overwrite guard; simplified in the quality pass after sprint 19) | 511 | argument: a `closed_loop_scores/<hash>` directory; `--root` (default `data/`) moves the outputs and figures (added in the quality pass after sprint 18; a rerun into scratch reproduced the four tables of `915cc2e468717660` byte for byte, and `results.yaml` up to the script hash, which the output key no longer carries). It reads `episodes.csv` and the scores manifest, then every episode's `manifest.yaml` and `streams.npz` named there. Each streams file is hashed against the scores manifest. Outputs: `data/derived/closed_loop_drops/<hash>/` (`episodes.csv`, `pairs.csv`, `arms.csv`, `rooms.csv`, `results.yaml`, `manifest.yaml`) and the figure `data/figures/E3_closedloop/drops-<hash>/drops{,.dark}.{png,svg}`. The hash covers the scores files and the four parameters (cut, large-omega threshold, large module step, wrap jump); the manifest's git SHA and dirty flag carry the script's version, per the board's provenance ruling. `915cc2e468717660` was keyed under the pre-ruling form, which also hashed the script's own bytes; it is not re-keyed, and the one-rule scores get the new form. Sprint 19: the key is computed by `output_key(scores)`, and the script refuses (exit 2, "refusing to write: ... exists; nothing written" on stderr) when the output directory or the figure directory for that key already exists, before it reads a stream or writes a file (only the four scores files are hashed first, for the key), as `scripts/run_d1_gates.py` refuses an existing output directory; the output directory is created with `mkdir`'s default, which refuses an existing directory |
| `tests/unit/test_closed_loop_drops.py` (new) | 182 | 5 tests (sprint 19 adds the refusal: an existing output directory, then an existing figure directory, each with a planted file; the script exits 2 and the tree is unchanged). Synthetic streams: the 10 s cut, a planted wrap, large omega steps, the after-goal slice. The pSPL split sums exactly, including the clipped case. A synthetic 4-room, 5-arm episodes table: pairs, arms, rooms and the five answers. The figure in both themes |

## Method

- **Pairs.** Each arm and room pairs nominal with T4.1 (any other H1 condition is handled the same way),
  giving 176 pairs. The drop has the scorer's sign: nominal minus T4.1.
- **pSPL split.** pSPL = pi x min(1, progress / path), with pi = min(1, progress / route). The change
  T4.1 minus nominal splits exactly into two terms:
  - a **progress term**: progress changed with the path held, averaged over the path held at either value;
  - a **path term**: the same with the roles swapped.
  The two terms sum to the change, the clipping included.
- **Stream measures** per episode:
  - the omega command `cmd_sat[:, 1]` (the controller's saturated output): its variance, its mean |omega|,
    and the steps with |omega| >= 0.8 rad/s (half the 1.6 rad/s cap);
  - the omega variance of the readout term and of the u_goal term;
  - steps where a steer module moves more than 0.53 rad;
  - module steer wraps, where the reading jumps by more than 2 pi.
- **Cut at 10 s.** Progress, path, pSPL, the omega measures and the readout share are also computed over
  t < 10 s. The old rule's first wrap is at 11.64 s in these streams, so this window is free of the
  artefact.
- **After the goal time.** Path, progress and large omega steps are also computed after the scorer's goal
  time (within 0.5 m of the route's end, past half the route). 308 of 352 episodes reach it, at a median
  of 11.9 s. The 44 that do not are the contact episodes in e01 and e09.
- **Wrap strata.** Pairs with no contact in either episode are split into pairs where neither episode
  wraps and pairs where at least one does.
- **Room descriptors** come from the episode manifests (layout, number of people, clutter count) and the
  scores (route length, people contact, median minimum static and people clearance), plus wraps per
  episode.
- **Connectome against the rungs.** For each quantity, the connectome's value (mean over rooms) is set
  beside each rung's median and range over its 5 instances.

## Run

`scripts/polite_run.sh -c 6 -m 32G -g none -- uv run --frozen --extra frontend python -I
scripts/analyse_closed_loop_drops.py data/derived/closed_loop_scores/8a93eeb4136554b2`

- CPU only, `CUDA_VISIBLE_DEVICES` empty; 8 s; exit 0.
- 352 streams hashed: none differs from the scores manifest, and every episode is matched.
- Output `data/derived/closed_loop_drops/915cc2e468717660/`. Figures
  `data/figures/E3_closedloop/drops-915cc2e468717660/drops{,.dark}.{png,svg}`.
- The manifest records git d275c733ddf0 as dirty, because the new script and test were uncommitted.
- Wraps counted here: 575 module wraps (292 nominal, 283 T4.1). This equals the 550 + 25 of the K = 5 record.

## The five answers (T4.1 against nominal; all descriptive)

### 1. Path, progress and which term moves pSPL

- **Overall.** T4.1 is higher in 109 of 176 pairs and lower in 62. The mean pSPL change is +0.0108.
  - The path term is +0.024 and the progress term is -0.013.
  - The path term is the larger of the two in 107 of 176 pairs.
- **By arm group**, change in path and progress (m) and the two terms:

  | Group | Path change (m) | Progress change (m) | Path term | Progress term |
  |---|---|---|---|---|
  | connectome | -0.250 | -0.054 | +0.024 | -0.012 |
  | N1 | -0.287 | -0.058 | +0.028 | -0.014 |
  | N3c | -0.217 | -0.057 | +0.020 | -0.013 |

- **By room** (mean over the 11 arms):
  - The path term is positive in every room except e01 and e09, where it is 0.0000: pSPL's path factor
    min(1, progress / path) is clipped at 1 in nominal and T4.1 alike (the episode ends at the contact),
    so the path change (e01 -0.008 m, e09 0.000 m) does not enter pSPL.
  - The progress term is negative in every room except e07 (+0.010, progress +0.042 m).
  - The largest rises are e02, e07, e14 and e00:
    - e02: +0.041, path -0.60 m;
    - e07: +0.039, path -0.31 m;
    - e14: +0.030, path -0.46 m;
    - e00: +0.026, path -0.51 m.
- **So the path term moves pSPL.** T4.1 drives 0.22 to 0.29 m less path per episode and loses about
  0.055 m of progress.

### 2. The rooms where T4.1 is lower (e01, e09, e11, e12)

| Room | Layout | People | Clutter | Static clearance min (m) | People contact | pSPL change | Path / progress change (m) | Arms with T4.1 higher |
|---|---|---|---|---|---|---|---|---|
| e01 | box 11 x 7 | 4 | 12 | 0.635 | 22 of 22 | -0.005 | -0.008 / -0.031 | 0 of 11 |
| e09 | corridor 10 x 4.5 | 3 | 9 | 0.592 | 22 of 22 | -0.002 | 0.000 / -0.017 | 0 of 11 |
| e11 | box 11 x 7 | 2 | 7 | 0.635 | none | -0.006 | -0.141 / -0.079 | 2 of 11 |
| e12 | box 10 x 6 | 2 | 6 | 0.635 | none | -0.002 | -0.284 / -0.128 | 2 of 11 |

- **e01 and e09 differ in a stated way: people contact.**
  - These are the only rooms with contact. They end at control step 225 to 254, about 4.5 to 5 s.
  - So their whole episode lies in the window before 10 s, where T4.1 is lower almost everywhere
    (answer 4).
  - Their path term is zero (progress / path is at or above 1 in both arms, the clip), so only the
    progress loss shows.
- **e11 and e12 differ in no stated descriptor.**
  - They are boxes with 2 people and the lowest clutter (7 and 6), and the static clearance never drops
    below 0.635 m.
  - But e13 (box 11 x 7, clutter 6, clearance 0.635 m) and e02 (box 11 x 7, clutter 7) are among the rooms
    where T4.1 is higher.
  - They wrap often: 2.7 and 2.1 wraps per episode, against 1.8 on average over the higher rooms. But e06,
    e13 and e14 wrap as often (2.7 to 3.5) and are higher.
  - Arrival time does not separate them either: e11 reaches the goal region before 10 s in every
    episode (median 9.6 s), as do the higher rooms e06, e13 and e14; e12 arrives late (median 13.4 s).
  - What separates e11 and e12 is in the outcome: their progress loss (-0.079 and -0.128 m) is large
    relative to their path change. The descriptors do not explain it.
- **Averages over the groups.** The 4 lower rooms average 2.75 people, 8.5 clutter, a 7.24 m route and
  a 0.635 m median minimum static clearance. The 12 higher rooms average 2.5 people, 9.9 clutter, a
  7.03 m route and 0.499 m.
  - Layouts: 3 box and 1 corridor among the lower rooms; 6 box, 5 corridor and 1 stub among the higher.
  - Corridor layout does not separate the two groups.

### 3. Readout share and steering amplitude

Values are nominal to T4.1, means over the rooms.

| Group | Omega var, whole | Omega var, t < 10 s | Steps with abs(omega) >= 0.8 | u_goal omega var | Readout omega var | Readout share omega, whole | Readout share omega, t < 10 s | Wraps per episode |
|---|---|---|---|---|---|---|---|---|
| connectome | 0.107 to 0.087 | 0.051 to 0.054 | 72.9 to 39.1 | 0.074 to 0.048 | 0.046 to 0.046 | 0.431 to 0.444 | 0.636 to 0.586 | 1.75 to 1.38 |
| N1 | 0.103 to 0.081 | 0.053 to 0.057 | 64.3 to 31.6 | 0.076 to 0.049 | 0.051 to 0.054 | 0.444 to 0.468 | 0.652 to 0.597 | 1.80 to 1.52 |
| N3c | 0.106 to 0.089 | 0.055 to 0.058 | 68.6 to 42.0 | 0.076 to 0.050 | 0.049 to 0.050 | 0.440 to 0.447 | 0.656 to 0.589 | 1.50 to 1.74 |

- **Over the whole episode, the omega command's variance falls under T4.1.**
  - It falls in 148 of 176 pairs (connectome 14 of 16, N1 69 of 80, N3c 65 of 80).
  - Steps with large omega halve.
- **Before 10 s it rises** on average, and falls in only 44 of 176 pairs. There are almost no large
  steps before 10 s (0.25 to 0.73 per episode).
- **The fall comes from the u_goal term, not the readout.** u_goal's omega variance falls by about a
  third, while the readout's is unchanged (+0.000 to +0.003).
  - The whole-episode readout share on omega therefore rises slightly, since u_goal's part shrinks.
  - Before 10 s the readout share falls (0.64 to 0.59).
- **The large steering happens after arrival in the goal region.** 66.7 of the 67.0 large-omega steps of a
  nominal episode come after the goal time, against 36.4 under T4.1.
  - Path after the goal time is 1.88 m (nominal) and 1.63 m (T4.1), a mean change of -0.255 m. That
    matches the whole-episode path change.
  - Progress after the goal time changes by -0.035 m.
- **Wraps do not track the condition.**
  - Wraps per episode fall under T4.1 for the connectome and N1, and rise for N3c (1.50 to 1.74).
  - Yet T4.1 is higher for every arm.
  - Steps with a module moving more than 0.53 rad equal the wrap count to within 0.05 per episode: under
    the old rule only the wraps move a module that far.

### 4. Before t = 10 s, and the artefact

- **The T4.1 advantage is absent before 10 s, and is reversed.** Cut at 10 s, the drop is positive (T4.1
  lower) for all 11 arms:
  - connectome +0.0063;
  - N1 +0.0057 to +0.0084;
  - N3c +0.0061 to +0.0087.
  - T4.1 is lower in 162 of 176 pairs and higher in 3.
  - Before 10 s, T4.1 loses 0.051 m of progress for 0.025 m less path. The progress term (-0.0075)
    dominates and the path term is +0.0003.
- **The whole sign change arises after 10 s.** Of the -0.25 m path change, -0.227 m comes after 10 s,
  where progress changes by only -0.006 m.
  - The loop reaches the goal region at a median of 11.9 s, where progress stalls.
  - It then keeps turning near the route's end until 30 s: path accrues and progress does not.
  - T4.1 turns hard there about half as often, so it adds less path.
- **The artefact is ruled out as the cause of the sign, not as a contributor.** Among the pairs without
  a contact:
  - In the 23 pairs where neither episode wraps, T4.1 is higher in 16. The mean change is +0.0137, with a
    path change of -0.318 m.
  - In the 131 pairs where either episode wraps, T4.1 is higher in 93. The mean change is +0.0127, with a
    path change of -0.282 m.
  - Across all pairs, the change in pSPL correlates with the change in wrap count at r = 0.06 (computed
    here from `pairs.csv`).
  - The 10 s window is free of wraps, and in most episodes it lies before the goal phase: 95 of the 308
    arriving episodes (all 22 of e06, e11, e13 and e14, and 7 of e03) arrive before 10 s, the earliest
    at 8.9 s. The artefact and the post-arrival turning overlap in time (the first wrap is at 11.64 s). Only the wrap strata separate
    them, and the no-wrap stratum is 23 pairs from rooms that wrap less.

### 5. The connectome against the rung medians

The connectome's value (mean over rooms) against each rung's median, with the range over its 5 instances.

| Quantity | Connectome | N1 median (range) | N3c median (range) |
|---|---|---|---|
| Drop, whole | -0.0115 | -0.0143 (-0.0187 to -0.0085) | -0.0082 (-0.0113 to -0.0025) |
| Drop, t < 10 s | +0.0063 | +0.0074 (+0.0057 to +0.0084) | +0.0069 (+0.0061 to +0.0087) |
| Path change (m) | -0.250 | -0.280 (-0.332 to -0.239) | -0.215 (-0.262 to -0.143) |
| Progress change (m) | -0.054 | -0.060 (-0.069 to -0.041) | -0.056 (-0.073 to -0.048) |
| Path term | +0.0236 | +0.0271 (+0.0229 to +0.0327) | +0.0198 (+0.0131 to +0.0247) |
| Progress term | -0.0121 | -0.0140 (-0.0165 to -0.0099) | -0.0129 (-0.0162 to -0.0106) |
| Omega var change, whole | -0.0193 | -0.0230 (-0.0247 to -0.0178) | -0.0181 (-0.0208 to -0.0121) |
| Omega var change, t < 10 s | +0.0030 | +0.0041 (+0.0003 to +0.0066) | +0.0036 (+0.0008 to +0.0049) |
| Large-omega steps change | -33.8 | -32.5 (-38.8 to -27.9) | -29.1 (-31.6 to -20.8) |
| Readout share omega change | +0.013 | +0.023 (+0.016 to +0.028) | +0.006 (-0.0001 to +0.014) |
| Wraps per episode change | -0.38 | -0.31 (-0.81 to +0.44) | +0.06 (-0.13 to +1.0) |

- On every quantity the connectome lies inside both rung ranges, or next to them, and between the two
  medians on most.
- The drop's sign and its mechanism are shared by all 11 arms. Nothing here separates the connectome from
  the rungs. At K = 5 this is descriptive only.

## Reading (descriptive, not a gate decision)

- **Before arrival (t < 10 s),** T4.1 makes the drive slightly worse on every arm: less progress, a
  little more omega variance.
- **After arrival,** the loop turns near the route's end for the rest of the 30 s. Most of the episode's
  hard steering comes from u_goal there, and T4.1 halves it, so T4.1 accrues less path.
- **Whole-episode pSPL** weighs that post-arrival path heavily. The whole-episode drop is therefore
  negative.
- **Two existing open points bear on this:**
  - which pSPL is the statistic (whole episode, to the first failure, or a cut at arrival);
  - whether the episode should end at the goal region.
  Both are already open for the PI (wp3-closed-loop-scoring.md, wp3-closed-loop-k5.md). Nothing here
  decides them.
- **Not identified [verify]:** why losing camera W reduces u_goal's post-arrival turning when the readout
  term's variance is unchanged. A candidate is the different heading in which T4.1 arrives (the goal
  features drive u_goal), not checked here.

## What the one-rule rerun will test (written in sprint 18; answered in the next section)

The overnight chain (tmux `closed-loop-k5-rule2`) scores the same 22 arm-condition batches under the new
steer rule. The script runs on it unchanged:

`scripts/analyse_closed_loop_drops.py data/derived/closed_loop_scores/<new hash>`

It will show:

- **Wraps.** The wrap count should be 0 in every episode. The 0.53 rad step count should then show the
  edge half-turns, about 62 steps over 13 of 16 environments in the verify batch.
- **The sign.** Whether the whole-episode drop stays negative without the artefact. Answer 4 predicts it
  does: the post-arrival path is the cause, not the wraps.
- **Before 10 s.** Whether the 10 s drops stay positive on all arms. The window is identical in rule, so
  these should match within the GPU's run-to-run noise.
- **Rooms.** Whether e11 and e12 stay among the lower rooms. If they do not, the artefact touched them.
  They wrap 2.7 and 2.1 times per episode under the old rule.
- **The connectome against the rungs.** Whether it still sits inside both rung ranges on every quantity.

## The one-rule answers (sprint 19, task 2; 2026-10-11)

**A smoke under the stand-ins above, not a result, a gate decision or a registration.** The same
analysis on the one-rule scores, beside the sprint 18 (pre-fix) answers.

### Run

`scripts/polite_run.sh -c 6 -m 32G -g none -- uv run --frozen --extra frontend python -I
scripts/analyse_closed_loop_drops.py data/derived/closed_loop_scores/fa7693e98700cc28`

- CPU only, `CUDA_VISIBLE_DEVICES` empty; 8 s; exit 0.
- 352 streams hashed against the scores manifest: no mismatch, every episode matched.
- Output `data/derived/closed_loop_drops/a972dbb2fa99611e/`. Figures
  `data/figures/E3_closedloop/drops-a972dbb2fa99611e/drops{,.dark}.{png,svg}`.
- The manifest records git d7278c030719 as dirty: the overwrite guard and its test were uncommitted. The
  guard changes no number.
- The guard checked first: the same command on the sprint 17 scores `8a93eeb4136554b2` keys to
  `0aa6271d08a2d4f1`, finds it, prints "refusing to write: ... exists; nothing written" and exits 2.
  That stale directory is unchanged.
- The before-goal and after-goal split of the path term below, and the counts of 0.53 rad module steps
  per room, are computed here from `pairs.csv` and `episodes.csv` of both outputs. They are not in
  `results.yaml`.

### The five answers, one rule beside pre-fix (T4.1 against nominal)

| Quantity | Pre-fix (`915cc2e468717660`) | One rule (`a972dbb2fa99611e`) |
|---|---|---|
| Module steer wraps, all 352 episodes | 575 | **0** |
| Steps with a module moving more than 0.53 rad | 564 (195 episodes; the wraps) | 1,976 (282 episodes, 14 rooms; the edge half-turns), 861 nominal, 1,115 T4.1 |
| Pairs T4.1 higher / lower (of 176) | 109 / 62 | 109 / 62 |
| Mean pSPL change | +0.0108 | +0.0111 |
| Path term / progress term | +0.024 / -0.013 | +0.024 / -0.013 |
| Pairs where the path term is larger | 107 | 105 |
| Rooms where T4.1 is lower | e01, e09, e11, e12 | e01, e09, e11, e12 |
| Arms with a negative whole-episode drop | 11 of 11 | 11 of 11 |
| Arms with a negative drop before 10 s | 0 of 11 | 0 of 11 |
| Pairs T4.1 higher / lower before 10 s | 3 / 162 | 2 / 163 |
| Path change after 10 s / progress change after 10 s (m) | -0.227 / -0.006 | -0.227 / -0.007 |
| Path change after the goal time (m), mean of pairs | -0.255 | -0.255 |
| Path after the goal time, nominal to T4.1 (m) | 1.88 to 1.63 | 1.88 to 1.62 |
| Large-omega steps after the goal time, nominal to T4.1 | 66.7 to 36.4 | 66.8 to 36.3 |
| Path term from the after-goal path change alone (computed here) | +0.0244, mean over all 176 pairs (contact pairs 0 by the clip; +0.0279 over the 154 arriving pairs), positive in 151 of 154 arriving pairs | **+0.0245, mean over all 176 pairs (contact pairs 0 by the clip; +0.0280 over the 154 arriving pairs), positive in 153 of 154 arriving pairs** |
| Path term from the before-goal path change alone (computed here), mean over all 176 pairs | -0.0003 | -0.0003 |
| Episodes reaching the goal region | 308, median 11.9 s, 95 before 10 s | 308, median 11.9 s, 92 before 10 s (earliest 8.9 s) |
| Pairs without a contact: no wrap / any wrap | 23 / 131 | 154 / 0 |

1. **Path, progress and which term moves pSPL.** Unchanged. The path term moves pSPL (+0.024 against
   -0.013). By group, the path change is connectome -0.227 m (pre-fix -0.250), N1 -0.289 (-0.287),
   N3c -0.217 (-0.217); progress -0.057 m in each group. By room the largest rises are again e07
   (+0.044), e02 (+0.041), e14 (+0.038) and e00 (+0.021). The path term is 0.0000 in e01 and e09 (the
   clip, as before) and positive in every other room; the progress term is negative in every room except
   e07 (+0.014, progress +0.061 m).
2. **The rooms where T4.1 is lower** are the same four: e01 (-0.005), e09 (-0.002), e11 (-0.005), e12
   (-0.002), with 0, 0, 0 and 2 of 11 arms higher. e11 and e12 wrapped 2.7 and 2.1 times per episode
   under the old rule and wrap 0 times now, and they stay lower: **the artefact did not make them
   lower.** Their progress loss (-0.079 and -0.110 m) is again large relative to the path change (-0.149
   and -0.245 m); the descriptors still do not explain it. The lower and higher groups have the same
   descriptors as before (2.75 against 2.5 people, 8.5 against 9.9 clutter, static clearance median
   0.635 against 0.509 m).
3. **Readout share and steering amplitude.** Unchanged in direction. Whole-episode omega variance falls
   under T4.1 (connectome 0.106 to 0.087, N1 0.102 to 0.080, N3c 0.106 to 0.090; in 150 of 176 pairs:
   14, 68, 68); before 10 s it rises (falls in 42 of 176 pairs). u_goal's omega variance falls by about
   a third (connectome 0.074 to 0.048); the readout's is unchanged (0.045 to 0.045). Large-omega steps
   roughly halve (connectome 73.9 to 39.0). Wraps per episode are 0 in every group and condition.
   Module steps over 0.53 rad no longer equal the wrap count: they are now the edge rule's half-turns,
   3.5 to 5.5 per episode for the connectome and 4.2 to 6.6 for the rungs, more often under T4.1 (1,115
   against 861), and in 14 of 16 rooms (never in e01 and e09, as the wraps). Their pair change does not
   track the pSPL change (r = -0.09, computed here).
4. **Before 10 s, and the artefact.** **The wrap count is 0 and the explanation holds: the path term
   after the goal time carries the sign again.** Cut at 10 s the drop is positive for all 11 arms
   (connectome +0.0056, pre-fix +0.0063; N1 +0.0062 to +0.0086; N3c +0.0062 to +0.0078), close to the
   pre-fix values as the identical window predicts (the run-to-run GPU noise of the loop is not
   measured). Of the -0.251 m whole-episode path change, -0.255 m falls after the goal time; the
   after-goal path change alone gives a path term of +0.0245, mean over all 176 pairs (contact pairs 0 by
   the clip; +0.0280 over the 154 arriving pairs), positive in 153 of the 154 pairs that arrive, against
   -0.0003 (same 176-pair mean) from the path before the goal time. All 154 contact-free pairs now fall in the
   no-wrap stratum: T4.1 is higher in 109 and lower in 45, mean +0.0131, path -0.286 m (the pre-fix
   no-wrap stratum of 23 pairs gave +0.0137 and -0.318 m).
5. **The connectome against the rung medians.**

   | Quantity | Connectome | N1 median (range) | N3c median (range) |
   |---|---|---|---|
   | Drop, whole | -0.0086 | -0.0154 (-0.0216 to -0.0072) | -0.0072 (-0.0109 to -0.0048) |
   | Drop, t < 10 s | +0.0056 | +0.0067 (+0.0062 to +0.0086) | +0.0066 (+0.0062 to +0.0078) |
   | Path change (m) | -0.227 | -0.287 (-0.357 to -0.230) | -0.215 (-0.253 to -0.189) |
   | Progress change (m) | -0.057 | -0.060 (-0.064 to -0.042) | -0.057 (-0.063 to -0.052) |
   | Path term | +0.0213 | +0.0282 (+0.0221 to +0.0356) | +0.0199 (+0.0176 to +0.0237) |
   | Progress term | -0.0127 | -0.0140 (-0.0151 to -0.0103) | -0.0127 (-0.0141 to -0.0116) |
   | Omega var change, whole | -0.0197 | -0.0219 (-0.0263 to -0.0175) | -0.0168 (-0.0179 to -0.0150) |
   | Omega var change, t < 10 s | +0.0021 | +0.0041 (+0.0027 to +0.0064) | +0.0039 (+0.0028 to +0.0045) |
   | Large-omega steps change | -34.9 | -31.2 (-39.5 to -24.9) | -26.5 (-32.4 to -25.9) |
   | Readout share omega change | +0.010 | +0.019 (+0.016 to +0.029) | +0.009 (+0.002 to +0.011) |
   | Wraps per episode change | 0 | 0 (0 to 0) | 0 (0 to 0) |

   The connectome lies inside at least one rung's range on every quantity except the two before-10 s
   ones, where it sits just below both ranges (drop +0.0056 against a lowest instance of +0.0062; omega
   variance change +0.0021 against +0.0027). The pre-fix run put it inside both ranges or next to them.
   Nothing separates it from the rungs; at K = 5 this is descriptive only.

### Reading

- **The pre-fix reading stands under one rule.** The wraps are gone and the sign, its size and its
  mechanism are unchanged: T4.1 is slightly worse before arrival on every arm, and it halves u_goal's
  hard turning after arrival, so it adds less path, which whole-episode pSPL rewards.
- **The open points are unchanged:** which pSPL is the statistic, whether the episode ends at the goal
  region, and why losing camera W reduces u_goal's post-arrival turning [verify] (wp3-closed-loop-k5.md).
- **The edge rule's half-turns** (0.53 rad steps, about 5.6 per episode) are the new rule doing its job,
  not a wrap; they do not track the condition's pSPL change.

## Stale outputs (none deleted)

- `data/derived/closed_loop_drops/0aa6271d08a2d4f1/` and `42be05fe1c6f6ea0/`, with their figures under
  `data/figures/E3_closedloop/drops-0aa6271d08a2d4f1/` and `drops-42be05fe1c6f6ea0/`. They are this
  task's first two runs, before the after-goal measures and the wrap strata; they are told apart from
  `915cc2e468717660` by the git SHA in their manifests and by their content, not by a script hash. They
  are superseded by `915cc2e468717660`. The numbers they share are equal, except
  that the after-goal large-omega count of `42be05fe1c6f6ea0` included one final step in the 44 episodes
  that never reach the goal region.
- Key collision under the new form: with the script hash out of the key, the sprint 18 scores
  `8a93eeb4136554b2` key to `0aa6271d08a2d4f1` again (same scores files, same four parameters as that
  first run; a scratch rerun gave that key, its four tables byte-identical to `915cc2e468717660` and its
  `results.yaml` equal up to the dropped script hash). A rerun on those scores with the default root
  would have overwritten the stale directory; since sprint 19 the script refuses it (checked on these
  scores: exit 2, nothing written). The one-rule scores have other files and get their own key,
  `a972dbb2fa99611e`.
- The K = 5 record's line "[verify: whether the omega command's variance falls under T4.1; not in the
  scores]" is answered by answer 3 above: it falls over the whole episode and rises before 10 s. The
  quality pass after sprint 18 replaced that bracket in the K = 5 record with a pointer here.
