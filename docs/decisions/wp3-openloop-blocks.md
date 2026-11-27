# WP3 record: the open-loop pilot over scene blocks (sprint 7, task 3)

Status: code done, run `openloop-blocks` started 2026-10-09 (in progress at the time of writing; results
go in "Run" below). **A smoke of the E3 shape, not a result**: 16 rooms of 30 s, two pilot instances per
rung, stand-in operating point. Follows docs/decisions/wp3-openloop-pilot.md (sprint 6). Authorities:
docs/04 E3, sections 1.4 (scene blocks), 1.7 (T4), 1.9 item 7c (ego-motion correction), 3.1 (A1, A2);
docs/05 2.5, 2.8, 6; docs/06 2.1, 3.1 mode 1.

## What changed

| Path | Change |
|---|---|
| `scripts/run_openloop_pilot.py` | takes a list of nominal episodes (scene blocks), shifted renders and ego-motion-only renders; labels through the teacher store; cache per episode and condition; one engine batch per block; scene-block folds; I_ego and I - I_ego; ledger against A1 and A2 |
| `flybrain/openloop/blocks.py` (new) | `partner` (a render paired with its nominal episode by room and people seeds, poses within 1 mm), `episode_blocks` (`segment_blocks`, unused, was removed in the sprint-8 quality pass) |
| `flybrain/openloop/cache.py` | the module-bytes hash leaves the cache sources; the manifest records the run card's git SHA and dirty flag (`git`) |
| `flybrain/openloop/figures.py` | `information` takes a y label (used for I - I_ego) |
| `flybrain/teacher/run_labels.py` | `stored(episode, seed)`: an existing data/derived/teacher_labels/<hash>/ with the same streams SHA-256, seed and teacher parameters, else labelled now; `read(dir)` checks the labels hash; the CLI uses both |
| `experiments/E3_openloop/blocks.yaml` (new) | the run config; `pilot.yaml` removed (the sprint 6 config stays in its run's run_card.yaml and in git) |
| `tests/unit/test_openloop.py` | 3 new tests: pairing by seeds and pose, block ids, labels stored once and the tampered labels file refused |

Provenance (orchestrator ruling 2026-10-09): the pilot manifest hashes the config, the inputs (every
episode file, input map, instance edges, teacher parameters) and, at the end, every output file
(`outputs`), and records `git` from the run card; no module or script bytes. The sprint 6 ids
(c72bfc882fb4fcfb, fcc45f8d1ec152b8 and the 20261008T180823Z caches) stay on disk as they are. The new
caches have no `code_sha256`. Consequence: two runs with equal config and inputs share a directory and
reuse its states whatever the code; the git SHA in the manifest is the only record of the code.

## Chain

1. **Blocks and streams.** 16 nominal episodes of batch 20261009T083448Z are the scene blocks. Per block:
   nominal and T4.1 (C01 lost) on the nominal render; T4.7-dim-warm on its render for e00 to e03 (batch
   20261009T084719Z, poses within 4e-5 m of the nominal ones); ego/nominal and ego/T4.1 on the
   ego-motion-only render for e00 and e01 (batch 20261009T085231Z). 40 streams of 1,500 frames.
2. **Labels**: seeds 0 and 1 per nominal episode through `run_labels.stored`, read back with the hash
   check; the renders share their partner's labels (the target does not change with the input condition).
   Noise ceiling pooled over the blocks (bar 0.9 per output) and per episode.
3. **Cache** per stream under data/derived/frontend_cache/68d9cf1e77830221/<episode>/<condition>/.
4. **g_fe** with central-to-VPN edges cut, on the first block's nominal currents [stand-in].
5. **States**: one engine batch per block with every stream of that block, core seed = seed + block
   index, shared by all instances (common random numbers); per instance and block in
   `states/<instance>/<episode>.npz`.
6. **g_hat** cross-fitted over the 16 episode blocks; the sprint 6 rule (g_hat = 0 for an output whose
   out-of-fold R² is <= 0).
7. **Readouts** (RO-lin nested CV, 5 outer by block, 4 inner):
   - `nominal`, `T4.1`: all 16 blocks, refit per condition. N6 and ESN too.
   - `lit/nominal`, `lit/T4.7-dim-warm`: the 4 blocks with the shifted render (leave one block out).
   - `ego-src/<c>` and `ego/<c>`: the 2 ego episodes, each cut into 5 segments of 6 s (two blocks cannot
     fill the folds; inner CV needs at least two training blocks). I - I_ego = ego-src - ego per instance
     and condition.
8. **Rank test** (descriptive, K = 2) per rung on nominal, T4.1, the lighting pair and I - I_ego.
9. **Ledger**: core CPU-s per model s per stream against A1; the twin batches' own GPU-s per robot s and
   the front end's CPU-s per robot s against A2; labels CPU-s per robot s per seed.

## Choices made here (design, for review)

1. Shifted and ego renders are paired by (room_seed, people_seed) and must follow the nominal poses
   within 1 mm; they use the nominal labels.
2. The shifted condition is compared with nominal on the same 4 blocks, not with the 16-block nominal I.
3. I_ego on two episodes uses 6 s segments as blocks for both sides of the difference; with whole
   episodes as blocks it needs at least 3 ego episodes (better 5 or more).
4. Core seed per block (seed + i); within a block every stream starts from the same state and gets the
   same background events.
5. NG-RC left out of this run for wall time (36 of 59 min on 3,000 samples in sprint 6; 24,000 here).
6. g_fe on the first block only.

## Stand-ins used (open PI decisions, not pre-empted)

Poisson background 2 Hz at gain 0.06875 mV, band 0.5 to 5 Hz, g_fe target 30 Hz, ties_fixed, no synapse
threshold, histamine excitatory, s = 1, units off, N3c as the type-level rung (change share 0.82 beside
it), teacher at 1,024 samples with the 0.9 noise-ceiling bar, g_hat zeroed where its out-of-fold R² <= 0,
HM-c coupling-preserving saturation, all-visible body masks, zero arm pose, the placeholder field set,
walking speeds 0.8 to 1.5 m/s, label lag 0.

## Run

`polite_run -c 8 -m 48G -t openloop-blocks`, CPU only. Run `e3-openloop-blocks-361533f973205254`,
`data/derived/openloop_pilot/361533f973205254/`, MLflow "E3-pilot" run
`60b24a9b7cc94765a092c90da0be5b3a`; figures under `data/figures/E3_pilot/e3-openloop-blocks-361533f973205254/`
(information_retained, information_lighting, ego_corrected, prediction).

So far (11:41): labels 908 s for 16 episodes x 2 seeds (0.95 CPU-s per robot s per seed; 32 new label
directories under data/derived/teacher_labels/). Noise ceiling R² of e pooled over the blocks **0.983
(v_x), 0.978 (omega)**: passes the 0.9 bar; the lowest single episode is -2.0 (v_x) and 0.77 (omega), so
some rooms fail the bar on their own (likely little e variance in v_x there; per-episode values in
results.yaml). Caches build at about 16 s per stream (300 MB each, about 12 GB for the 40 streams);
manifests carry `git` and no code hash. Remaining results: pending.

## Open for the PI

- More ego-motion re-renders (at least 5 episodes) so I - I_ego uses episode blocks, as docs/04 asks.
- The shifted condition on all 16 rooms, so T4.7 can be refit over the same 16 blocks as nominal.
- Whether a stale-code reuse risk is acceptable under the git-SHA provenance (same config and inputs
  reuse states written by older code).
- NG-RC at campaign sample counts (fewer features or a stronger lambda grid).
- The scripted 30 s route is the same in every room (jittered v_x only): teacher-driven episodes are
  still needed before I means anything.
