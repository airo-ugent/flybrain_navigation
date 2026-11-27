# WP3 record: replay per rung in the open-loop pilot (sprint 25, task 2; PI decision 5)

Status: 2026-10-12. **Code and unit tests only; no pilot run, no statistics run, no GPU.** This implements
PI decision 5 of 2026-10-12 (docs/decisions/pi-decisions-2026-10-12.md): replay per rung by the
reliability rule with the 5,400 s cap. That is a decision, not yet the OSF registration: **every number
here and every number a pilot makes with this field stays a smoke until the registration note is filed**.
The pilot figures and the statistics status say so when the field is set. Authorities: docs/04 section 1.2
("Reliability rule"), section 1.4 ("Seeds and scene blocks"), E3 "Pilot (D2)", section 3.1 A3; docs/06
section 6 (run cards, hashed configs) and principle 6.

## Decision

Each rung's pilot instances run as many scene blocks as that rung's replay needs, set per rung in the
pilot config, instead of every instance running every listed block. The connectome is paired with every
rung, so it runs the most blocks of any rung. It is compared with each rung on that rung's own blocks.
The statistics compute the reliability rule's recommendation for each rung. They report it beside the
configured replay and the replay the noise was measured on. The pilot does not change its own replay
during a run: the rule's output goes into the next pilot's config.

## The rule (docs/04 1.2; analysis/reliability.py, unchanged)

For each rung, the paired connectome-minus-instance difference of I_deg = I − I_ego is measured on two
halves (alternate blocks). Its split-half noise SD at the measured replay `m` gives the replay needed:

    replay = m x (noise SD / (0.25 x max(null SD, Delta)))^2, at least 1,800 s, at most 3 x 1,800 = 5,400 s

At Delta 0.01 the target SD is 0.0025, so on the 480 s of the 16-block material this is
480 s x (noise SD / 0.0025)^2. Sprint 20 (wp3-d2-stats-k5-ego.md, K = 5, smoke) gave N5 3,543 s
(119 blocks), N1 5,400 s (at the cap; 180 blocks) and N3c 1,800 s (60 blocks). Classes 1 to 4 take
precedence over the cap. A rung at the cap that fits none of them is unresolved.

## What counts as replay: distinct scene blocks, not repeats

docs/04 section 1.4: "a scene block is one episode in simulation". An episode seed fixes the layout,
textures, lighting, agent paths, start and goal. A core seed fixes the initial core state and the
background noise. Folds and bootstraps resample whole blocks. A3 counts H1 replay in hours of these blocks
(0.5 h per held-out condition = 60 blocks of 30 s). The real arm asks for "at least 20 independent scene
blocks" per condition.

The other option was to rerun the same 16 rooms with new Poisson kick seeds. Each rerun would have the
same episode seed, so it would be the same scene block:

- Counted as separate blocks, a repeated room would sit in both the training and the test folds of the
  nested CV, which the block rule exists to prevent.
- Grouped with its room, it adds no new scenes. The scene part of the paired noise would then not fall
  as 1/√replay, and the rule's scaling assumes that it does.
- Repeats only average the kick term. PI decision 3 made that term a registered nuisance factor (one
  seed per run); it is not a replay length.

**So the plan requires distinct scenes, and only distinct scenes are implemented.** The field takes
blocks in list order from the config's `episodes`. That list can span several twin batches, so a second
batch's episodes (with their ego renders under `ego`) are simply listed after the first. A replay longer
than the listed blocks is refused with "list another twin batch's episodes". It is never filled with
repeats.

## What the field does

`scripts/run_openloop_pilot.py`, `PilotConfig.replay_s`: a map from rung name (`N5`, `N1`, `N3c`, ...) or
`default` to seconds of replay per held-out condition (every block holds every stream, so a block of
30 s is 30 s of each condition).

| Item | Behaviour |
|---|---|
| Unset (`None`, the default) | Every listed block for every instance, as before. Left out of the config dump, so existing pilot configs keep their hash and keys (checked below). |
| Blocks per role | `replay_blocks`: the shortest prefix of the listed blocks whose summed length reaches the rung's value (its own entry, else `default`; within half a frame). An identity instance that is not the subject joins the subject's rung and takes that rung's count. |
| The connectome role | The most blocks of any rung. Blocks past every role's count are dropped, along with their labels, caches and states. |
| Refusals | An empty map or a value at or below 0 (config validation); a key that is not a rung of the instances nor `default`; a rung with no entry and no `default`; a replay longer than the listed blocks. |
| States | Each role's states on its own blocks (`states/<role>/<block>.npz`; reuse by path in the run's own directory, unchanged). Kick seed of block i is seed + i, so a shorter rung's blocks are a prefix of the connectome's: same blocks, same kicks (common random numbers). |
| Readouts | Every instance is scored by nested CV over its own blocks. The connectome is also scored on each shorter rung's blocks (`connectome_on_rung_blocks` in results.yaml, I and I − I_ego). The descriptive rank test of a rung uses the connectome on that rung's blocks. N6 and the baselines use every block. |
| Run card and results | The configured map is in the run card's config (and so in the output hash). results.yaml gains `replay`: the configured map, blocks per role, seconds per role, and the rule in words (also written when the field is unset, with every role on every block). |
| Figures | When set, every pilot figure title carries the blocks per rung and "PI decision 5, not registered; every number a smoke". |

`scripts/run_d2_pilot_stats.py` reads the pilot's run card (`replay_s`) and the blocks per role in its
results:

- `replay_plan`: a rung's roles use the fewest blocks any of them stored. Under a role swap, an identity
  with more blocks is cut to the rung's count. The connectome is rescored on each shorter rung's blocks
  (`connectome@<rung>`). A subject with fewer blocks than a rung is refused.
- On each rung's blocks: the halves, the paired noise, the descriptive class and its block bootstrap.
  Each rung instance's handicap curve and calibration use its own blocks.
- Reliability per rung: `replay_s_per_condition`, `replay_blocks` and `at_cap` are, as before, the rule's
  recommendation. `configured_replay_s`, `measured_s` and `measured_blocks` now sit beside it when the
  pilot set the field.
- Recomputed I is checked against the pilot's wherever the pilot scored the same blocks, including the
  connectome on each rung's blocks.
- When the field is set, the status adds "replay per rung (PI decision 5, not yet registered)".

A pilot without the field gives the same per-rung blocks for every role. The statistics then take the
same path as before.

**Not changed (named for the next sprint):** `scripts/run_leak_checks.py` still reads every role on every
listed block, so it cannot yet run on a per-rung pilot (it would miss the shorter rungs' state files).
The leak checks are E3 pilot items, so sprint 27 needs it on the rung blocks first, or a rule that the
leak checks run on the shortest rung's blocks for every role.

## Checks run (CPU)

| Check | Outcome |
|---|---|
| Hashes of the four existing pilot configs (`E3_closedloop/pilot_k5.yaml`, `E3_openloop/blocks.yaml`, `pilot_k5_ego.yaml`, `sensitivity.yaml`) before and after, `python -I` | identical config sha256 and key lists (`pilot_k5_ego.yaml` 54e56990…, pinned in a test) |
| New and HEAD (e96f82c) statistics functions on synthetic sums and on a synthetic pilot directory without the field (scratchpad, `python -I`) | `reliability`, `pilot_classes` and `instance_sums` (sums, curves, scales, checks) equal |
| `tests/unit/test_replay_per_rung.py` (new, 10 tests, about 3 s) | pass: the dump and hash; blocks per rung (119 for 3,543 s, 180 for 5,400 s, the connectome on the most); the refusals; the rank test on a rung's blocks; the statistics on a synthetic per-rung pilot (I reproduced on each role's blocks and the connectome's on the shorter rung's; recommendation equals `rl.replay_length` at the measured replay; the class D from the connectome on the rung's blocks; the role-swap cut and refusal) |
| `ruff check`, `ruff format --check` | clean |
| Full suite (`tests/`, then `sim/tests`) under `polite_run.sh -c 6 -m 32G -g none` | 683 passed, 7 skipped; 107 passed (the sim count includes tests other agents are adding this sprint) |

## Cost of a 5,400 s N1 replay on the deterministic step (computed here)

From wp1-deterministic-step.md: at batch 4 (nominal, T4.1 and their ego streams) the deterministic step
takes 35.1 s per 30 s block (an upper bound, measured on a shared card) or 22 s (sprint 21). That is
1.17 or 0.73 GPU-s per replay second per instance. State stage only; the g_fe calibration and the CPU
parity block are extra.

| Replay | Per instance | K = 19 |
|---|---|---|
| N1 at the 5,400 s cap (180 blocks) | 1.76 h (1.10 h) | 33.3 h (20.9 h) for the 19 N1 instances, plus 1.76 h for the connectome |
| Per rung at the sprint 20 recommendations (N5 3,570 s, N1 5,400 s, N3c 1,800 s; connectome 5,400 s) | | **68 h (43 h)** |
| Every instance at the cap (58 x 5,400 s) | | 102 h (64 h) |
| Every instance at the planned 1,800 s | | 34 h (21 h) |
| Every instance on the 16 blocks that exist (480 s) | | 9.0 h (5.7 h) |

These figures assume four streams per block. More held-out conditions add streams, and so time per block.

**Material and disk (computed here).** 5,400 s of distinct blocks is 180 episodes, that is 12 twin batches
of 16 rooms plus their ego re-renders. At 711 s and 979 s per batch (wp2-twin-campaign.md,
wp2-render-parity.md) that is about 5.6 h on the GPU and about 175 GB of episodes (6.3 + 8.3 GB per pair).
The front-end cache needs four cached streams per block at about 0.3 GB each (storage-inventory-2026-10-10.md),
about 215 GB for 180 blocks. Pilot states take about 0.03 GB per instance-block (7.6 GB for 16 x 16 in
sprint 20). That is about 210 GB at the sprint 20 per-rung lengths and K = 19 (7,001 instance-blocks),
against 28 GB on the 16 blocks.

## What sprint 27 will run

The K = 19 rehearsal (PI decision 4) runs the open-loop pilot with the ego streams at the registered
point, on the deterministic step, with this field:

1. **Only 16 distinct nominal blocks exist** (batch 20261009T083448Z with its ego renders
   20261009T131417Z; the other 16-room batches are degraded renders of the same rooms). The field refuses
   more. Unless a twin campaign adds batches before sprint 27, the rehearsal runs `replay_s:
   {default: 480}`: every rung on the 16 blocks, about 9 GPU-hours at most. The statistics then report
   each rung's recommendation from the K = 19 null SDs and paired noise, beside the 480 s configured and
   measured.
2. Those recommendations go into the next pilot's `replay_s` (K = 99 or a second rehearsal), after the twin
   batches that hold them exist and are listed (12 batches with ego renders at the cap).
3. The leak checks need the per-rung change above before they can run on a pilot with unequal blocks.
   On the 480 s rehearsal every role has every block, so they run unchanged.

Ruled and decided since: decision 15 (17:40) sets the rehearsal at 1,800 s of replay for every rung, the
per-rung rule from K = 99; the 17:50 ruling has sprint 26 render three more 16-room twin batches with
their ego renders (60 distinct blocks); decision 17 (18:45) postpones those batches and the K = 19 pilot
to sprint 28, after the data disk. The rehearsal therefore sets `replay_s: {default: 1800}`, not 480.

Open for the PI (raised in sprint 23 and not yet answered): does the rehearsal itself run at the
recommended per-rung lengths? That needs the twin material first (about 5.6 GPU-hours, 175 GB of episodes
and 215 GB of cache at the cap) and up to 68 GPU-hours of states. The other option is 480 s at K = 19,
with the per-rung lengths applied from K = 99.
Decided 17:40 (decision 15): 1,800 s for every rung at K = 19, the per-rung lengths from K = 99; the
rehearsal is sprint 28 (decision 17), after the three twin batches of the 17:50 ruling.

## Files

| Path | Lines | What |
|---|---|---|
| `scripts/run_openloop_pilot.py` | 726 (+122, −26 at the record's writing; 713 then) | `replay_s` field, its validation and dump; `replay_blocks`; states, readouts, rank tests and results per role's blocks; figure titles |
| `scripts/run_d2_pilot_stats.py` | 588 (+113, −45) | `stored_blocks`, `upto`, `replay_plan`; sums, reliability, classes and handicap on each rung's blocks; the configured and measured replay beside the recommendation |
| `tests/unit/test_replay_per_rung.py` (new) | 204 | the tests above |
| `docs/decisions/d2-note-draft.md` | | replay row of section 1 and item 7 of section 4 |

Nothing under `data/` was written or deleted; no output directory is stale from this task.
