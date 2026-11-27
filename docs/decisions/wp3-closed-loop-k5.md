# WP3 record: a first closed-loop directional smoke at K = 5 (sprint 14, task 4)

Status: **done under one steer rule, 2026-10-11 03:33** (overnight chain, tmux `closed-loop-k5-rule2`,
22:12 to 03:33; recorded in sprint 19, task 2). All 22 batches ran under the steer edge rule of
wp3-pose-check-bound.md and pass every check, the pose check included; the one-rule scores are
**`closed_loop_scores/fa7693e98700cc28`** (MLflow E3-closedloop `abc9d6bfd8f54b14a4da5874cdb24b66`), section
"One-rule results" below. Nothing of this record runs any more.

Earlier, the **pre-fix run** (sprint 14, closed in sprint 17, 2026-10-10 21:06): the chain ran 15:10 to
20:51 (tmux `closed-loop-k5`); 21 of its 22 batches wrote a run, and the lost one (N1-af82dc nominal, an
Isaac segmentation fault at 16:59) was rerun alone 20:52 to 21:03 (tmux `k5-rerun`). Its scores,
`closed_loop_scores/8a93eeb4136554b2` (MLflow 28ee62ae), are kept as **the pre-fix run**: every episode
there carries the steer-wrap artefact of the old rule after t = 11.6 s. They are not deleted and are
described under "Pre-fix results" below. The chain's 21-run scores, `closed_loop_scores/bc7bbfe186ca1ee7`
(MLflow 52dfd845e6314b4b813bb333a2f9a6be), are **superseded** but left in place.

**A smoke, not a result.** The batched loop (wp3-closed-loop-batched.md) over the 16 rooms of twin batch
20261009T083448Z, 30 s, for the connectome and 5 ties_fixed instances each of N1 and N3c, nominal and
T4.1 (the lost-camera W), one batch per arm and condition (22 batches). Scored with the sprint 10
machinery (wp3-closed-loop-scoring.md); the directional criterion at K = 5 is **descriptive** (it holds
or fails only at K = 49). Authorities: docs/04 E3 (closed-loop criterion), 1.2 (reliability rule), 1.8
(metrics); docs/06 3.1 mode 2. Every open PI decision is replaced by the stand-ins listed below.

## 2026-10-10: these episodes carry the steer-wrap artefact (after sprint 17, task 2)

Every batch here ran under the old steer rule. From a module's first steer wrap on (t of 11.6 s or later),
its episode carries the write-path bug found in sprint 17, task 2 (wp3-pose-check-bound.md): 550 module
wraps in the 21 chain batches, 25 in the rerun 185159Z. The pose-check failures (1.17e-4 to 1.82e-4)
are that bug. One verification batch under the new rule (`closed_loop_batch/20261010T194326Z`,
connectome nominal, tmux `k5-verify`, 21:43 to 21:55) passed the pose check at 4.2e-5 with no wrap. The
board ruled at 21:54 that the chain is rerun under the new rule. That rerun ran overnight and its scores,
`fa7693e98700cc28`, are the record's numbers now (next section); the pre-fix scores stay in place and are
named as such. A smoke, not a gate decision.

## One-rule results (overnight 2026-10-10 to 11; recorded in sprint 19, task 2)

**A smoke under the stand-ins (section "Stand-ins in force"), descriptive at K = 5; not a result, a gate
decision or a registration.** The same 11 arms, 2 conditions, 16 rooms, 30 s, bundle `050635f1c8d62d3b`
and pilot `820e04cfee7f207d` as the pre-fix run (both reused, not rerun); only the steer rule differs.

**Driver.** `scripts/polite_run.sh -c 6 -m 48G -g 0 -n 10 -- bash closed_loop_k5_rule2.sh` (a driver in a
session scratchpad, tmux `closed-loop-k5-rule2`): for each arm and condition, the batch command of "The
chain" step 3 below under `timeout 2400`, with one retry when no `run.yaml` is written; then the log and
score steps (steps 4 and 5) on the 22 runs. Logs: `~/data/flybrain/logs/closed-loop-k5-rule2.log` (driver)
and `~/data/flybrain/logs/closed-loop-k5-rule2/` (one log per attempt, `log.log`, `score.log`, and
`runs.txt` with the 22 runs). The driver logged git 7578671 with a clean tree at 22:12:13. The commits
made while it ran (0d09f44 and ea487ee) touched only `flybrain/ladder/run.py`, the new drops script and
documents, none of which the batch imports, so all 22 batches ran one tree. The run cards (`run.yaml`)
carry no git field; the driver log is the source for this.

**Batches.** 22 runs under `data/derived/closed_loop_batch/`, 20261010T201213Z (connectome nominal) to
20261011T012028Z (N3c-3dc1cb T4.1), 352 episodes. Every batch exits 0 with every check passing:
`every_episode_ran`, `base_pose_follows_writes` and `gpu_memory_under_24GB`.

**Segmentation fault and retry.** N1-af82dc T4.1, attempt 1, started 23:13:27, loaded the controller
(18.3 s) and ended in an Isaac segmentation fault at 23:32:54, after about 19.5 min and before any
episode output (exit 139; crash report in
`~/data/flybrain/logs/closed-loop-k5-rule2/N1-af82dc-T4.1-1.log`). It left an empty run directory,
`closed_loop_batch/20261010T211328Z` (no `result.json`, no `run.yaml`; not deleted). Attempt 2 ran 23:32:57
to 23:46:10 and passed (`20261010T213257Z`). This is the second segmentation fault across the two K = 5
chains (the first was N1-af82dc nominal in the pre-fix chain, after 8.1 min); cause not identified.

**Pose check, per axis** (`base_pose_follows_writes` and `pose_err_xy_yaw` from the 22 `result.json`
files; maximum over the batch's environments and steps):

| | Residual (bound 1e-4) | x (m) | y (m) | yaw (rad) |
|---|---|---|---|---|
| Range over 22 batches | 3.8e-5 to 5.5e-5 | 3.7e-5 to 5.5e-5 | 3.5e-5 to 4.9e-5 | 1.4e-5 to 1.6e-5 |
| Verify batch 20261010T194326Z | 4.2e-5 | 4.1e-5 | 4.2e-5 | 1.5e-5 |
| Pre-fix, batches with wraps | 1.17e-4 to 1.82e-4 | | | |

Every batch is under the bound by a factor of about 2. Yaw sits at the no-wrap level of the old rule
(1.3e-5 to 1.5e-5); x and y sit about three times above it, as in the verify batch. That x and y excess
is still unexplained [verify] (wp3-pose-check-bound.md). The highest, 5.5e-5, is N3c-3dc1cb nominal (x).

**Log step** (`closed_loop_batch log`, CPU, 03:31:56 to 03:32:53, exit 0): MLflow E3-closedloop run
`07787559674e4dbcb0bceaaf2271012f` (run card for the 22 batches, exits, throughput; `match.yaml` in
`20261010T201213Z`). Figures `data/figures/E3_closedloop/20261010T201213Z/{closed_loop_batch,rooms}{,.dark}.{png,svg}`.
Tile movie `data/animations/E3-closedloop/20261010T201213Z/tiles.mp4` (connectome nominal, rooms e00 to
e03, four eyes each; 60 MB). "0 of 0 environments match": no one-environment references, no rate match.

**Scores** (`scripts/score_closed_loop.py` on the 22 runs, CPU, 03:32:53 to 03:33:08, exit 0):
`data/derived/closed_loop_scores/fa7693e98700cc28/` (`criterion.csv`, `results.yaml`, `episodes.csv`,
`manifest.yaml`), MLflow E3-closedloop run `abc9d6bfd8f54b14a4da5874cdb24b66`. 352 episodes; no streams
hash or metric mismatch. The manifest records git ea487eecc26a with a clean tree (the scoring logic is the
pre-fix run's). Figures (light and dark):
`data/figures/E3_closedloop/scores-fa7693e98700cc28/{outcomes,criterion}{,.dark}.{png,svg}`.

### The criterion at K = 5, one rule (descriptive; it holds or fails only at K = 49)

The statistic is the mean pSPL over the H1 conditions (T4.1 only), episodes pooled over the 16 rooms. The
drop is nominal minus T4.1; a negative drop means T4.1 scores higher. Pre-fix values in brackets.

| Arm | Rung | Nominal pSPL | T4.1 pSPL (statistic) | Drop from nominal |
|---|---|---|---|---|
| connectome | | 0.487 (0.484) | **0.495** (0.495) | -0.009 (-0.011) |
| N1-8b236d | N1 | 0.488 (0.487) | 0.502 (0.502) | -0.014 (-0.016) |
| N1-95ca00 | N1 | 0.495 (0.491) | 0.511 (0.504) | -0.015 (-0.013) |
| N1-af82dc | N1 | 0.497 (0.495) | 0.504 (0.504) | -0.007 (-0.008) |
| N1-c11471 | N1 | 0.497 (0.499) | 0.513 (0.513) | -0.016 (-0.014) |
| N1-e9af50 | N1 | 0.495 (0.497) | 0.517 (0.516) | -0.022 (-0.019) |
| N3c-02df61 | N3c | 0.487 (0.485) | 0.495 (0.494) | -0.007 (-0.009) |
| N3c-3dc1cb | N3c | 0.490 (0.490) | 0.495 (0.492) | -0.005 (-0.002) |
| N3c-6b2b2c | N3c | 0.491 (0.491) | 0.497 (0.497) | -0.006 (-0.007) |
| N3c-8a1dad | N3c | 0.485 (0.487) | 0.496 (0.496) | -0.011 (-0.008) |
| N3c-f8fe9c | N3c | 0.489 (0.488) | 0.499 (0.499) | -0.010 (-0.011) |

| Rung | K | Rung 80th percentile | Connectome above it | holds |
|---|---|---|---|---|
| N1 | 5 | 0.513 (0.514) | no (0.495) | null (K < 49) |
| N3c | 5 | 0.498 (0.498) | no (0.495) | null (K < 49) |

- **The picture is the pre-fix one.** The connectome's statistic (0.4954) is above 2 of the 5 N3c
  instances (02df61 0.4945, 3dc1cb 0.4950) and below all 5 N1 instances. Its nominal pSPL, 0.487, is
  now second lowest (N3c-8a1dad 0.485).
- **Drops from nominal by rung** (mean, min to max), all negative as before:
  - connectome -0.0086 (pre-fix -0.011);
  - N1 -0.0148 (-0.0216 to -0.0072) (pre-fix -0.014, -0.019 to -0.008);
  - N3c -0.0078 (-0.0108 to -0.0048) (pre-fix -0.0075, -0.011 to -0.002).
- **Reliability (smoke)**, halves of alternate rooms, paired connectome-minus-instance T4.1 differences:
  N1 noise SD 0.0095, null SD 0.0061; N3c noise SD 0.0015, null SD 0.0019; both rungs stay at 30
  episodes per condition at the illustrative Delta 0.05 (rooms are not exchangeable episodes; smoke
  figures).
- No goal arm, so the closed-loop floor (D2) is not tested (`floor_beats_goal: no goal arm`).
- **Why the drops are negative** is answered in wp3-closed-loop-drops.md, rerun on these scores
  (`closed_loop_drops/a972dbb2fa99611e`): with 0 wraps, the path term after the goal time still carries
  the sign (+0.0245 from the after-goal path alone, mean over all 176 pairs with the contact pairs 0 by
  the clip; +0.0280 over the 154 arriving pairs, positive in 153 of them), and before
  10 s the drop is positive on all 11 arms. The pre-fix explanation holds.

### Drops by room and the connectome's rooms (one rule; computed here from `episodes.csv`)

- **Means over the 16 rooms, nominal to T4.1:** connectome progress 4.30 to 4.24 m, path 5.36 to 5.14
  m; N1 4.31 to 4.25 m, 5.30 to 5.02 m; N3c 4.31 to 4.25 m, 5.36 to 5.14 m.
- **Per room**, mean over the 11 arms: T4.1 is higher in 12 of 16 rooms; the largest rises are e07
  (+0.044), e02 (+0.041), e14 (+0.038) and e00 (+0.021); T4.1 is lower in e01 (-0.005), e09 (-0.002),
  e11 (-0.005) and e12 (-0.002), the same four rooms as pre-fix.
- **The connectome's own rooms:** T4.1 is higher in 8 of 16 (pre-fix 10); the largest rises are e07
  (0.515 to 0.562), e13 (0.506 to 0.548, path 5.08 to 4.56 m) and e02 (0.509 to 0.543); it is lower in
  e01, e03, e04, e10, e11, e12 and e15 (by 0.0003 to 0.012) and equal in e09 to four decimals.
- **Over all 176 arm-room pairs:** T4.1 is higher in 109, lower in 62 and equal in 5, as pre-fix.
- **Episode by episode** the one-rule pSPL differs from the pre-fix pSPL by 0.005 on average (largest
  0.081). In the 44 contact episodes (e01, e09), which end before 5.1 s and never wrapped, it differs by
  at most 0.0027: a first look at the loop's run-to-run variation on the GPU, not a measured noise level.

### Per-episode outcomes, one rule (352 episodes)

- **pSPL and success:** pSPL 0.21 to 0.60 (median 0.53); pSPL to the first failure median 0.096
  (nominal) and 0.098 (T4.1). No episode succeeds.
- **Contacts:** 14 rooms run the full 30 s in every batch. e01 and e09 end in a people contact in all 22
  batches, at control step 225 to 231 (e01) and 248 to 254 (e09); they hold all 44 contact episodes.
- **Path:** progress 1.64 to 5.77 m, path 1.46 to 6.94 m.
- **Clearances:** minimum static clearance 0.12 to 0.64 m; minimum people clearance 0 to 0.77 m (the
  zeros are the contacts), median 0.23 m nominal and 0.33 m T4.1.
- **Events:** protective events 1 to 16 onsets per episode (median 5), median 972 per km nominal and 949
  per km T4.1.
- **Readout share:** 0.36 to 0.81 on omega, 0.06 to 0.16 on v_x.
- **Steer:** 0 module wraps in all 352 episodes; the edge rule's half-turns (a module step over 0.53
  rad) number 1,976 over 282 episodes in 14 rooms (wp3-closed-loop-drops.md).

### Cost, one rule

Walls from the driver log `~/data/flybrain/logs/closed-loop-k5-rule2.log` and the `result.json` files;
the card is shared (GPU 0; the polite_run check saw 20,903 MiB free at the start).

- **Wall:** 22:12:13 to 03:33:08, 5 h 21 min for the whole chain, log and score included.
- **Per batch** (`wall_s` of `result.json`): 11.5 to 22.0 min, median 11.9 min, 1.33 to 2.64 wall s per
  robot s, 10.6 to 21.1 times A1 + A2. The slow ones are N1-c11471 T4.1 (22.0 min), N3c-8a1dad T4.1
  (20.7), N1-95ca00 T4.1 (19.3), N1-e9af50 nominal and T4.1 (15.7, 15.5) and N1-af82dc nominal (14.6);
  as pre-fix, these follow the card's other load, not the arm. From 01:58 on every batch took 11.5 to
  12.0 min.
- **The crash:** 19.5 min lost to the failed attempt 1 of N1-af82dc T4.1.
- **GPU:** own peak 9,493 to 9,749 MiB per batch, under the 10 GB cap; torch allocates 1.13 GB. About 5.0
  GPU-hours for the 22 batches plus 0.3 for the crashed attempt: **about 5.3 GPU-hours** (computed here;
  the pilot and bundle were reused, not rerun).
- **Log and score:** 57 s and 15 s on CPU.
- **Disk:** 35.1 GB for the 22 batch directories (1.6 GB each; camera frames for 4 of 16 environments),
  as pre-fix. The board read the data tree at 373 GB after the run (not re-measured here).

## What exists

| Path | What |
|---|---|
| `experiments/E3_closedloop/pilot_k5.yaml` (new) | `blocks.yaml` (the sprint 8 GPU pilot) with the identity and seeds 0 to 4 of N1 and N3c (ladder/0.3, ties_fixed), nominal and T4.1 streams only (`shifted: []`, `ego: []`). Needed because the stored pilot states covered only seeds 0 and 1 of each rung; seeds 2 to 4 had none. Output `data/derived/openloop_pilot/820e04cfee7f207d` |
| `experiments/E3_closedloop/closed_loop_k5.yaml` (new) | `closed_loop.yaml` with that pilot and 11 arms (connectome, `N1-<id6>` x 5, `N3c-<id6>` x 5), each its instance's core and its own RO-lin refit from the pilot's stored nominal states; the same linear law (lambda 1e-4) and operating point. No `goal` arm |
| `experiments/E3_closedloop/directional_k5.yaml` (new) | the run: bundle config, twin batch, the 16 rooms, the arm and condition lists, 30 s, flyvis on `cuda:0`, `cams: 4` |
| `sim/tasks/closed_loop_batch.py` | `--config` (default `batch.yaml`, unchanged meaning), `--arm`, `--condition`, `--bundle` override the config's; config field `cams` (camera frames saved for the first `cams` environments only; absent = all, as before). Scoring reads only the streams; the tile movie needs the first four |
| `scripts/score_closed_loop.py` | rung arms grouped by name (`N1-8b236d` -> N1; a plain `N1` stays K = 1, so the sprint 10 scoring is unchanged): the criterion per rung over its K instances; null SD per rung = the SD of its instances' statistics (0 at K = 1) in the episode count; drop from nominal per arm and per rung (mean, min, max beside the connectome's); the "type-level not run" entry only when no N3c arm exists; `criterion.csv` (the K = 5 table); a criterion figure; the outcomes figure now dots per room with the mean (it indexed one marker per room, 8 at most); run sources named by their parent directory |

## The chain

`scripts/polite_run.sh -c 6 -m 48G -g 0 -t closed-loop-k5 -- bash closed_loop_k5.sh` (a driver in the
session's scratchpad; logs `~/data/flybrain/logs/closed-loop-k5.log` and `~/data/flybrain/logs/closed-loop-k5/`).
In order, each step as below from the repository root:

1. `uv run --frozen --extra frontend python -I scripts/run_openloop_pilot.py --config experiments/E3_closedloop/pilot_k5.yaml`
2. `uv run --frozen --extra frontend python -m sim.tasks.controller experiments/E3_closedloop/closed_loop_k5.yaml` (the bundle)
3. for each arm of `directional_k5.yaml` and condition in (nominal, T4.1):
   `env OMNI_KIT_ACCEPT_EULA=YES ~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python sim/tasks/closed_loop_batch.py --envs 0 ... 15 --config experiments/E3_closedloop/directional_k5.yaml --arm A --condition C --bundle <bundle>`
   (exit 1 from the known pose-check bound does not stop the chain)
4. `uv run --frozen --extra frontend python -m sim.tasks.closed_loop_batch log <the 22 runs>` (MLflow E3-closedloop: run card for all batches, throughput, the rooms figure, the tile movie of the first batch)
5. `uv run --frozen --extra frontend python -I scripts/score_closed_loop.py <the 22 runs>` (MLflow E3-closedloop: scores, the K = 5 table, figures)

## Checks before the run

- ruff check and format clean on both changed files.
- `tests/unit/test_navigation.py`, `test_analysis_directional.py`: pass. `sim/tests/test_closed_loop_batch.py`:
  5 pass with CUDA hidden; with a GPU visible, `test_batched_front_end_matches_one_environment` fails on a
  device mismatch (flyvis on the CPU, the operator on cuda:0) in the test's own setup, untouched here.
- The scoring on the sprint 10 episodes (K = 1) gives the recorded criterion (N1 0.437, connectome 0.439,
  above_p80 true, descriptive). On a synthetic 16-room, 11-arm table the K = 5 path, the table and both
  figures (light and dark) were checked by eye.
- The flag path on GPU 0: `--envs 0 1 --seconds 2 --arm connectome --condition T4.1` with `batch.yaml`
  and its bundle: exit 0, own GPU peak 7,111 MiB (run `closed_loop_batch/20261010T130645Z`, a smoke).
- The pilot's output hash was computed before the run (820e04cfee7f207d) and matched.

## Pre-fix results (sprint 14, closed in sprint 17; old steer rule, the artefact after t = 11.6 s)

Everything in this section is the pre-fix run. Its pilot and bundle are reused by the one-rule run; its
batches, log and scores (`8a93eeb4136554b2`) are kept, superseded by the one-rule section above.

**Pilot** `e3-openloop-k5-820e04cfee7f207d`, `data/derived/openloop_pilot/820e04cfee7f207d/`, MLflow E3-pilot
run `51eb637e285b44e48d465a0c9ad6f8ec`; exit 0, 15:10 to 15:42 (32 min). Teacher labels reused (noise
ceiling 0.983 and 0.978). g_fe 0.05 (VPN rate 24.3 Hz), as the sprint 8 pilot. Device parity (connectome,
block e00, 2 streams): r 0.99998, 2,582 of 2,583 active DN neurons within tolerance; passes. States 137
to 165 s per instance (16 blocks, 2 streams; one capacity doubling, N3c-02df61). Readouts 137 s, N6 16 s.
Out-of-fold RO-lin I is negative for every instance (nominal -0.073 to -0.042, connectome -0.067; N6
0.120): as in sprint 8, the readout carries no held-out information at this operating point.

**Bundle** `data/derived/closed_loop_bundle/050635f1c8d62d3b/` (58 s): 11 core weight sets, 11 RO-lin
refits, every one at lambda 1e4, the top of the grid (|W| 0.74 to 0.76 on v_x, 5.33 to 5.61 on omega),
the same law and g_fe.

**Batches.** 22 runs under `data/derived/closed_loop_batch/`, one per arm and condition, 16 rooms each:
352 episodes. The list is `~/data/flybrain/logs/closed-loop-k5/runs22.txt`: the chain's 21 runs
(`runs.txt`) plus the rerun `20261010T185159Z`. Every batch exits 1, and only on the pose-check bound
(`base_pose_follows_writes` 1.17e-4 to 1.82e-4 against 1e-4; the rerun 1.28e-4). No other check fails.
Own GPU peak is 9,465 to 9,749 MiB, under the 10 GB cap; torch allocates 1.13 GB.

**Log step** (`closed_loop_batch log`, CPU). Run on the 22 runs with the rerun first, which puts its
outputs in new paths. The step writes `match.yaml` into the run it draws from, the batch with the most
environments and the first on a tie. Listing the rerun first made that batch the rerun, so nothing the
21-run log wrote was overwritten. Exit 1 because every batch's own checks failed on the pose check, as
expected. MLflow E3-closedloop run `7e26e70735b84842bc57145bb4a41f4a` holds the run card for the 22
batches, their exit codes and their throughput. Its figures are
`data/figures/E3_closedloop/20261010T185159Z/{closed_loop_batch,rooms}{,.dark}.{png,svg}`. "0 of 0
environments match": no one-environment references were given, so no rate match was run. The tile movie
is `data/animations/E3-closedloop/20261010T185159Z/tiles.mp4`: rooms e00 to e03 of N1-af82dc nominal,
four eyes each, 30 s at 25 fps (750 frames, 62 MB). The chain's own 21-run log, MLflow
`304f3ca865c249c981dcdf097d436f13`, drew the connectome-nominal movie
`data/animations/E3-closedloop/20261010T134325Z/tiles.mp4` (also 30 s). That movie and its figures under
`data/figures/E3_closedloop/20261010T134325Z/` stay in place and remain valid as pictures of that batch.

**Scores** (`scripts/score_closed_loop.py` on the 22 runs, CPU, exit 0):
- Output `data/derived/closed_loop_scores/8a93eeb4136554b2/` (`criterion.csv`, `results.yaml`,
  `episodes.csv`, `manifest.yaml`), MLflow E3-closedloop run `28ee62ae180a4a2686ad1608314ba5cf`.
- 352 episodes; no streams hash or metric mismatch.
- The manifest says `git_dirty: true` at 390871099de9. The working tree then held sprint 17 task 2's
  edits: docstrings only in `scripts/score_closed_loop.py`, and in `sim/tasks/closed_loop_batch.py` only
  the batch path (a pose-error metric), not the `log` path. The scoring logic matches HEAD.
- Figures (light and dark): `data/figures/E3_closedloop/scores-8a93eeb4136554b2/{outcomes,criterion}{,.dark}.{png,svg}`.
- Step logs: `~/data/flybrain/logs/closed-loop-k5/log22.log` and `score22.log`.

### The criterion at K = 5, pre-fix (descriptive; it holds or fails only at K = 49)

The statistic is the mean pSPL over the H1 conditions (T4.1 only here), with episodes pooled over the 16
rooms. The drop is nominal minus T4.1, so a negative drop means T4.1 scores higher.

| Arm | Rung | Nominal pSPL | T4.1 pSPL (statistic) | Drop from nominal |
|---|---|---|---|---|
| connectome | | 0.484 | **0.495** | -0.011 |
| N1-8b236d | N1 | 0.487 | 0.502 | -0.016 |
| N1-95ca00 | N1 | 0.491 | 0.504 | -0.013 |
| N1-af82dc | N1 | 0.495 | 0.504 | -0.008 |
| N1-c11471 | N1 | 0.499 | 0.513 | -0.014 |
| N1-e9af50 | N1 | 0.497 | 0.516 | -0.019 |
| N3c-02df61 | N3c | 0.485 | 0.494 | -0.009 |
| N3c-3dc1cb | N3c | 0.490 | 0.492 | -0.002 |
| N3c-6b2b2c | N3c | 0.491 | 0.497 | -0.007 |
| N3c-8a1dad | N3c | 0.487 | 0.496 | -0.008 |
| N3c-f8fe9c | N3c | 0.488 | 0.499 | -0.011 |

| Rung | K | Rung 80th percentile | Connectome above it | holds |
|---|---|---|---|---|
| N1 | 5 | 0.514 | no (0.495) | null (K < 49) |
| N3c | 5 | 0.498 | no (0.495) | null (K < 49) |

- **The connectome sits below the 80th percentile of both rungs.** Its statistic is above 2 of the 5 N3c
  instances and below all 5 N1 instances. Its nominal pSPL (0.484) is the lowest of the 11 arms.
- **Drop from nominal by rung** (mean, min to max):
  - connectome -0.011.
  - N1 -0.014 (-0.019 to -0.008).
  - N3c -0.0075 (-0.011 to -0.002).
  - With all 22 batches the N1 mean is defined; the 21-run scores left it NaN, with N1-af82dc's nominal
    and drop missing. The T4.1 columns, the criterion and the reliability numbers are unchanged from the
    21-run scores, because they read the T4.1 batches only.
- **Reliability (smoke).** Halves are alternate rooms, 8 per half. Paired connectome-minus-instance T4.1
  differences give:
  - N1: noise SD 0.0082, null SD 0.0062.
  - N3c: noise SD 0.0013, null SD 0.0028.
  - At the illustrative Delta 0.05 both rungs stay at the planned 30 episodes per condition. Rooms are not
    exchangeable episodes and Delta is not fixed, so these are smoke figures.
- No goal arm, so the closed-loop floor (D2) is not tested (`floor_beats_goal: no goal arm`).

### Why every drop is negative (pre-fix)

pSPL = pi x min(1, progress / path), with pi = progress / route. Under T4.1 the executed path is shorter
for almost the same progress, so pSPL rises.

- **Means over the 16 rooms, nominal to T4.1:**

  | Arms | Progress (m) | Path (m) |
  |---|---|---|
  | connectome | 4.29 to 4.24 (-1%) | 5.38 to 5.13 (-5%) |
  | N1 | 4.31 to 4.25 | 5.31 to 5.03 |
  | N3c | 4.30 to 4.25 | 5.35 to 5.14 |

- **Per room**, mean over the 11 arms (computed here from `episodes.csv`):
  - T4.1 pSPL is above nominal in 12 of 16 rooms.
  - The largest rises are e02 (+0.041), e07 (+0.039), e14 (+0.030) and e00 (+0.026). In those rooms the
    path shrinks by 0.31 to 0.60 m while progress changes by -0.10 to +0.04 m.
  - T4.1 is lower in e01 and e09, the two people-contact rooms (-0.005 and -0.002, about 5 s of driving),
    and in e11 (-0.006) and e12 (-0.002). pSPL scales as progress squared over path (once progress is
    below the route and the path is longer than the progress). In e11 and e12 progress falls by 0.08 and
    0.13 m (2%), which outweighs the 0.14 and 0.28 m (3 to 4%) shorter path.
- **The connectome's own rooms:** T4.1 is higher in 10 of 16. The largest rise is e13 (0.499 to 0.558,
  path 5.20 to 4.44 m); T4.1 is lower in e01, e04, e08, e09, e10 and e12 (by 0.001 to 0.006).
- **Over all 176 arm-room pairs:** T4.1 is higher in 109, lower in 62 and equal in 5.
- **The cause is not identified** (sprint 18: the path term after the goal time, wp3-closed-loop-drops.md). Losing the camera W input makes the drive weave less here, but it does
  not lower the goal progress. Readout share on omega rises slightly under T4.1 (connectome 0.431 to
  0.444), and the RO-lin readouts carry no held-out information (above). So the closed-loop "drop" at this
  operating point measures a change in path shape, not lost navigation skill. As a smoke it says nothing
  about the networks. Whether the omega command's variance falls under T4.1 is answered in
  wp3-closed-loop-drops.md: it falls over the whole episode and rises before 10 s.

### Per-episode outcomes, pre-fix (352 episodes)

- **pSPL and success:** pSPL 0.21 to 0.60 (median 0.53); pSPL to the first failure median 0.095 (nominal)
  and 0.097 (T4.1). No episode succeeds.
- **Contacts:** 14 rooms run the full 30 s in every batch. e01 and e09 end in a people contact in all 22
  batches, at control step 225 to 232 (e01) and 248 to 254 (e09). These two rooms hold all 44 contact
  episodes.
- **Path:** progress 1.64 to 5.77 m, path 1.46 to 6.92 m.
- **Clearances:** minimum static clearance 0.11 to 0.64 m. Minimum people clearance is 0 to 0.78 m, the
  zeros being the contacts; its median is 0.23 m nominal and 0.34 m T4.1.
- **Events:** protective events 1 to 11 onsets per episode (median 5), median 948 per km nominal and 907
  per km T4.1.
- **Readout share:** 0.37 to 0.78 on omega, 0.07 to 0.16 on v_x.
- The outcomes figure plots these per arm: one dot per room, a tick for the mean.

## Cost, pre-fix

All walls are measured on a shared card (GPU 0; another user's vLLM held about 75 GB) and come from the
driver logs `~/data/flybrain/logs/closed-loop-k5.log` and `k5-rerun.log`.

- **Pilot and bundle:** pilot 32.0 min, bundle 58 s.
- **The 21 chain batches** ran 15:43:24 to 20:50:06.
  - Each took **11.4 to 26.1 min** (median 12.3 min) at 1.32 to 3.14 wall s per robot s, 10.5 to 25.1
    times A1 + A2 (`match.yaml` of the rerun, all 22 batches).
  - The slow ones are connectome T4.1 (23.1 min, 2.78 wall s per robot s), N3c-3dc1cb T4.1 (26.1 min,
    3.14) and N1-af82dc T4.1 (17.3 min). Two more ran over 16 min: N1-8b236d nominal (16.4) and
    N1-95ca00 T4.1 (16.8). These walls follow the card's other load, not the arm.
  - The range of 14 to 23 min per batch, quoted from the first batches while the chain ran, held for the
    first third of the chain only. From 17:30 most batches took 11.4 to 12.9 min.
- **Lost batch:** N1-af82dc nominal ended in an Isaac segmentation fault at 16:59:00, after 8.1 min. It
  exited 139 and wrote an empty run directory, `20261010T145054Z` (no result.json); the crash output is in
  `~/data/flybrain/logs/closed-loop-k5/N1-af82dc-nominal.log`. The chain went on.
- **Rerun:** the chain's own command, `--arm N1-af82dc --condition nominal`, ran 20:51:59 to 21:03:35
  (11.6 min) and exited 1 (pose check only). Own GPU peak 9,493 MiB, 1.34 wall s per robot s.
- **GPU total:** 310 min for the 22 batches, plus 8 min lost to the crash, the 32 min pilot and the 1 min
  bundle: about 5.9 GPU-hours on the shared card (computed here).
- **Log and score:** CPU, `polite_run -c 6 -m 32G -g none`. In the chain they took 61 s and 17 s on 21
  runs. On the 22 runs they took about 76 s and 26 s.
- **Disk:** 35.1 GB for the 22 batch directories (1.59 GB each, camera frames for 4 of 16 environments).

## Stand-ins in force (open PI decisions, not pre-empted)

Poisson background 2 Hz at gain 0.06875 mV, band 0.5 to 5 Hz, g_fe 0.05 (30 Hz target), ties_fixed, no
synapse threshold, histamine excitatory, s = 1, units off, N3c as the type-level rung, teacher at 1,024
samples with the 0.9 bar, g_hat zeroed where its out-of-fold R² is at or below zero, HM-c kappa_c 0.25 m,
the linear law as u_goal (lambda 1e-4), 20 ms delay, all-visible body masks, zero arm pose, the
placeholder field set, walking speeds 0.8 to 1.5 m/s, 64 samples per pixel, the GPU engine step with
rate-level parity, flyvis on cuda in the batched loop, batch 20261009T083448Z. The bundle is not
12939da8702f1ac1 but its K = 5 counterpart (same config apart from the pilot and the arms; same labels,
law and g_fe); the connectome's readout is refit on the new pilot's states (GPU, not bit-reproducible run
to run). Delta 0.05 illustrative. No rate limit (a_max, alpha_max unregistered). Everything is a smoke.

## Choices made here (design, for review)

1. **A new pilot run for the states.** The stored pilot (5a875502d72c72ad) holds seeds 0 and 1 only.
   The new pilot keeps blocks.yaml's seeds and operating point; per-block rows share initial state and
   events, so dropping the shifted and ego streams leaves the nominal streams' design unchanged.
2. **All 11 readouts from the one new pilot**, the connectome's included, so every arm's readout comes
   from the same run.
3. **No goal arm**: the D2 floor is not part of this task; it would add two batches.
4. **Rooms as the split-half unit** (alternate rooms, 8 per half), as in sprint 10; rooms are not
   exchangeable episodes, so the noise SD is a smoke figure.
5. **Camera frames for 4 of 16 environments** per batch (about 1.5 GB per batch instead of 6 GB).

## Open for the PI

- Everything that sprint 10 and 13 left open (which pSPL, the global path, Delta, the render setting).
  The pose-check bound is no longer open: the failures are the steer-wrap bug (2026-10-10 section above).
- The readout: every RO-lin refit sits at lambda 1e4 (the grid's top) with negative held-out I, so
  whatever separates the arms in closed loop is not information the readout was shown to carry; the directional
  comparison at this operating point says little about the networks.
- Whether the K = 5 pilot (`openloop_pilot/820e04cfee7f207d`) should replace 5a875502d72c72ad as the
  readout source.
- The sign of the drop. T4.1 raises pSPL for all 11 arms because it shortens the executed path more than
  it lowers progress. As defined, the H1 drop rewards a condition that makes the drive weave less. The
  questions are whether pSPL (or `pspl_to_failure`) is the statistic for the closed-loop drop at this
  operating point, and whether the next closed-loop smoke needs a goal arm, so that the floor and a
  u_goal-alone drop exist beside the rung arms. The one-rule run leaves this unchanged: the sign comes
  from the path after the goal time, not from the steer wraps (wp3-closed-loop-drops.md).
- The pose residual under the new rule (3.8e-5 to 5.5e-5, x and y about three times the old no-wrap
  level, yaw at it) passes the bound; its x and y excess is not explained [verify].

## Stale or smoke outputs (none deleted)

- **The pre-fix run, kept:** `data/derived/closed_loop_scores/8a93eeb4136554b2/` (MLflow
  28ee62ae180a4a2686ad1608314ba5cf), its 22 batches (the chain's 21 and `20261010T185159Z`), its log
  (MLflow 7e26e70735b84842bc57145bb4a41f4a) and figures `data/figures/E3_closedloop/scores-8a93eeb4136554b2/`.
  Superseded by the one-rule scores `fa7693e98700cc28`; its episodes carry the steer-wrap artefact.
- **Empty, from the one-rule chain:** `data/derived/closed_loop_batch/20261010T211328Z`, the crashed
  attempt 1 of N1-af82dc T4.1 (no `result.json`); its retry is `20261010T213257Z`.
- **The verify batch:** `data/derived/closed_loop_batch/20261010T194326Z` (connectome nominal, new rule,
  16 rooms, 21:43 to 21:55). Valid, but not part of the one-rule scores, which use `20261010T201213Z`.
- **Superseded:** `data/derived/closed_loop_scores/bc7bbfe186ca1ee7/` (the chain's 21-run scores, MLflow
  E3-closedloop 52dfd845e6314b4b813bb333a2f9a6be), with its figures under
  `data/figures/E3_closedloop/scores-bc7bbfe186ca1ee7/`. It lacks N1-af82dc nominal, and its N1 drop mean
  is NaN. It was superseded by `8a93eeb4136554b2`, now itself the pre-fix run; the current scores are
  `closed_loop_scores/fa7693e98700cc28`.
- **Still valid, partial:** the chain's 21-run log, MLflow 304f3ca865c249c981dcdf097d436f13 with
  `closed_loop_batch/20261010T134325Z/match.yaml` (21 exits and throughputs). Its connectome-nominal
  figures and movie stay valid as pictures of that batch. The 22-run log is MLflow
  7e26e70735b84842bc57145bb4a41f4a.
- `data/derived/closed_loop_batch/20261010T130645Z`: the 2-environment, 2 s flag smoke.
- `data/derived/closed_loop_batch/20261010T145054Z`: empty, the lost N1-af82dc nominal batch (no
  result.json); its rerun is `20261010T185159Z`.
- The K = 5 pilot's figures (`data/figures/E3_pilot/e3-openloop-k5-820e04cfee7f207d/`, also in MLflow)
  carry a stale subtitle "K = 2 per rung" (hard-coded then); the run has 5 instances per rung. The script now
  derives K from the instance list; the figures were not regenerated (no pilot rerun).
