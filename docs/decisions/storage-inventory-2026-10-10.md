# Storage and stale-directory inventory (2026-10-10, sprint 13)

Status: measured 2026-10-10 on the workstation, nothing deleted. Every number is from
`scripts/storage_report.py` (standard library, CPU, 3 s; reads sizes, names, the decision records and the
MLflow database read-only). Deletion is `scripts/storage_cleanup.sh`, written for the PI and not run.
Stand-ins for the open decisions are untouched; everything on disk is a smoke or pilot output. GB below are
decimal (the cleanup script prints `du` units, GiB). No MLflow run: the inventory is a measurement, not a
run. Re-run: `scripts/polite_run.sh -c 6 -m 48G -- uv run --frozen --extra frontend python -I scripts/storage_report.py`.

## 1. Size against the lean budget

The lean budget (docs/decisions/wp0-workstation-record.md) is about 2.5 TB for Paper A. Used now:
**269.6 GB** with hard-linked files counted once (the Isaac Lab venv and the uv cache share files; the
rows add up to 299.3 GB), 10.8 % of the Paper A budget, under the 500 GB rule for the NVMe before the
bulk disk is mounted. The volume has 989 GB free (73 % used by everything on it). The budget is not the
reason to delete anything now; the cleanup below frees about 21 GB.

| Top-level directory | Size |
|---|---|
| derived | 217.2 GB |
| sim (Isaac Lab clone and venv 29 GB apparent, USD, spike results) | 30.9 GB |
| cache (uv) | 29.8 GB |
| raw (connectome, flyvis, eye map, model sources) | 20.0 GB |
| mlruns | 0.67 GB |
| animations / figures / frontend_cache (flyvis cache) / logs | 0.33 / 0.27 / 0.11 / 0.03 GB |
| recordings, states, descriptors, ladder, benchmark_staging | 0 |

| Budget line (Paper A) | Budget | Used | Directories counted (the inventory's mapping) |
|---|---|---|---|
| Connectome data, flyvis, eye map | 100 GB | 20.4 GB | raw, derived: flyvis, input_map, vpn_interface(_flywire), malecns_neuropil_counts, ol_units(_edges), eye_sampler, descriptors |
| Graphs (ladder instances) | 50 GB | 15.8 GB | derived/ladder, ladder_floor |
| Front-end cache | 600 GB | 109.8 GB | derived/frontend_cache, frontend_cache, t4_conditions, range_encoders |
| DN-pool and RO-all states | 400 GB | 15.9 GB | openloop_pilot, leak_checks, D2_pilot_stats, E1_engine_gate, E1_regime_check, E5_lesions |
| Simulated streams, labels | 300 GB | 75.2 GB | twin_batches, twin_episodes, twin_gate, twin_textures, render_parity, closed_loop(_bundle, _scores), teacher_labels, il_gru, ppo_gru, E7_il, D1_gates(_bcd), time_scaling |
| Real recordings, Paper A | 400 GB | 0 | recordings |
| Benchmark, tracker, software, logs | 800 GB | 32.5 GB | benchmark_reference, benchmark_standin, sim, logs, mlruns, figures, animations, cache |
| Total | 2,500 GB | 269.6 GB | |

The record's lean table is the source of the budget column; it does not say which directory belongs to
which line, so the mapping is this inventory's (assumption, change it in `BUDGET` in the script). The
DN-pool/RO-all line is read as 0.2 + 0.2 TB.

Per experiment (derived; figures and animations are 0.27 and 0.33 GB in all, no experiment above 0.15 GB):

| Directory | Size | Runs | | Directory | Size | Runs |
|---|---|---|---|---|---|---|
| frontend_cache | 109.7 GB | 2 | | leak_checks | 1.8 GB | 1 |
| twin_batches | 63.6 GB | 31 | | twin_episodes | 1.6 GB | 4 |
| ladder | 15.8 GB | 11 | | closed_loop_bundle | 0.7 GB | 2 |
| openloop_pilot | 11.6 GB | 6 | | twin_gate | 0.6 GB | 2 |
| closed_loop | 8.5 GB | 10 | | ppo_gru, E1_regime_check | 0.2 GB each | 2, 8 |
| E1_engine_gate | 2.4 GB | 8 | | all other families together | about 0.6 GB | |

Hard links: `openloop_pilot/4d90dae746794547` (the sensitivity run) links its states to
`5a875502d72c72ad`; each shows 4.2 to 4.5 GB, together 4.5 GB on disk. Deleting `5a875502d72c72ad` would
free almost nothing and is not proposed.

## 2. Front-end cache split

`derived/frontend_cache` (109.7 GB: `68d9cf1e77830221/` 89.8 GB, the ego renders of batch
20261009T131417Z 20.0 GB) plus `frontend_cache/flyvis` (0.1 GB, the pinned flyvis cache, no streams):

| Streams | activity | columns | currents | other (grey current, manifests, flyvis cache) | Total |
|---|---|---|---|---|---|
| nominal | 10.7 GB | 0.16 GB | 1.0 GB | 1.4 MB | 11.8 GB |
| degraded (every condition but `nominal`, ego caches included) | 88.3 GB | 1.4 GB | 8.2 GB | 11.9 MB | 97.9 GB |
| flyvis cache | | | | 105 MB | 0.1 GB |
| all | 99.0 GB | 1.5 GB | 9.2 GB | 118 MB | 109.8 GB |

Activity is 90 % of the cache (a stream's 269 MB `activity.npy` against 25 MB currents and 4 MB columns);
degraded streams are 89 %. By episode batch: 20261009T083448Z (the 16 reference rooms with their 10
condition streams) 76.1 GB; 20261009T125456Z, 212840Z, 215242Z, 220502Z, 221600Z, 222653Z 5.0 GB each; the
sprint 6 and 7 caches 20261008T154509Z, 20261008T180823Z, 20261009T084719Z 1.2 GB each. Against the
lean line (0.6 TB, "keep only the streams of the current experiment") the cache is at 18 %. Of the 98 GB of
degraded streams, 5.0 GB are the first `T4.S-flicker` caches the records call stale (group 1 below).

## 3. Deletion candidates

Sources used: names starting with `stale-` or `zz-` (6 directories, all listed); run directories without a
results file where the family keeps one (none besides the stale ones; families without the convention, such
as ladder, teacher_labels and the caches, are not judged); the decision records (sentences with
"superseded", "stale", "left in place", "stay on disk" naming a directory); the manifests' `supersedes`
field (no manifest or run card on disk has one: 0 of 856); the MLflow `superseded` tag (11 runs, none has
data left); and, outside the records, ladder instances of an older version than their rung's newest
(`manifest.yaml`). A later run that replaced an earlier one without the records saying so cannot be found
from the manifests, so the list is only what the records name. `/D1_gates/zz-recheck-sampler`, offered as a
working directory, does not exist on disk. Age is days since last modification (all data is from 7 to 10
October). Pointers are decision-record files naming the id and MLflow runs whose name, tags, params or
artifact path name it; deleting data leaves the MLflow runs and their logged figures in place.

### Group 1: stale names, partial, unloadable (9.5 GB, 24 directories)

| Path | Size | Age | Why, and what replaces it | Records | MLflow |
|---|---|---|---|---|---|
| derived/openloop_pilot/stale-a1a1aa2675862a68 | 4.5 GB | 0.6 | partial: manifest, run card, states, no results.yaml; sprint 8 GPU pilot `5a875502d72c72ad` | wp3-openloop-gpu (asks the PI whether it may be deleted), wp3-sensitivity-run, d2-note-draft | 2 |
| derived/frontend_cache/68d9cf1e77830221/\<16 episodes\>/T4.S-flicker | 5.0 GB | 0.4 | first stream of the flicker condition, replaced by `T4.S-flicker.2` (covered columns only); `flybrain/openloop/conditions.py` `STREAM_DIR` already maps to `.2` | wp3-degradations ("stale, left in place, about 5 GB"), d2-note-draft | none by id |
| derived/range_encoders/17739e456a60dfab, figures/E6_encoders/17739e456a60dfab | 3.0 + 3.2 MB | 0.5 | schema 0.1, signal names as object arrays that need pickle to load (project rule: no pickle); replaced by `8744f094359ab8d9`, then the current `d463f43cb07cb3fe` | wp3-range-encoders, d2-note-draft | 1 |
| derived/benchmark_standin/stale-a8e5df2d68836609 | 2.8 MB | 0.5 | streams and recordings only, no index or manifest; same-id directory `a8e5df2d68836609` is the stand-in | none names the stale one | none (the 2 hits are the current id) |
| derived/E1_engine_gate/stale-predictions-hung_20261009T225458 | 8 KB | 0.5 | run card only, the run hung on one trial; replaced by `e1-shiu-v783-brian2-predictions-full_20261010T040449` | wp1-shiu-predictions | none |
| derived/D1_gates/zz-recheck-lattice; figures/D1_gates/zz-recheck-lattice, zz-recheck2-lattice | 0.1 + 3.3 + 3.3 MB | 1.8, 1.8, 0.5 | rechecks of the lattice stimuli | none | none |

### Group 2: superseded runs, figures and movies the records name (7.6 GB, 36 directories)

| Path | Size | Age | Superseded by | Records | MLflow |
|---|---|---|---|---|---|
| derived/openloop_pilot/361533f973205254 (sprint 7 CPU) | 2.2 GB | 0.8 | sprint 8 GPU pilot `5a875502d72c72ad`; comments in experiments/E3_openloop/{blocks,sensitivity}.yaml quote its numbers | 4 | 1 |
| derived/openloop_pilot/c72bfc882fb4fcfb, fcc45f8d1ec152b8 (sprint 6) | 222 MB each | 1.6 | the pilot above, then `5a875502d72c72ad` | 4, 5 | 1 each |
| derived/closed_loop/20261010T004241Z, 20261010T010342Z (first runs; people and batch rooms) | 1.8, 2.3 GB | 0.3 | reruns on bundle `12939da8702f1ac1`: `20261010T015917Z`, `20261010T022023Z` | wp3-closed-loop-first (asks the PI), d2-note-draft | 1 each |
| derived/closed_loop/20261010T003813Z, 003930Z, 004120Z (2 to 6 s smokes) | 23, 53, 66 MB | 0.3 | the runs above | same | 0 |
| derived/closed_loop_bundle/fa4848d3e398cca7 (first bundle, readout fitted on e = y - y_free) | 331 MB | 0.3 | `12939da8702f1ac1` | 2 | 0 |
| derived/closed_loop_scores/9baedac3e7de53f4; figures E3_closedloop/{20261010T004241Z, 20261010T010342Z, scores-9baedac3e7de53f4}; animations E3-closedloop/{20261010T004241Z, 20261010T010342Z} | 0.1 GB in all | 0.3 | scores `d0803a34ede7f01f` and the rerun figures and movies | 2 | 1 each |
| derived/twin_gate/b5a3f3230464a9f9; figures/wp2-twin-gate/b5a3f3230464a9f9 | 316 MB + 1.9 MB | 1.0 | rerun `31e4942746d268af` after the sprint 7 review | wp2-twin-gate | 1 |
| derived/t4_conditions/3f42dd5faca50c5e, 95f64bc03f82c478; figures E3_pilot/e3-t4-conditions-{those two} | 0.3 + 15 MB | 0.4 | the review pass `8847925508ab54e5` | wp3-degradations, d2-note-draft | 2 each |
| derived/range_encoders/8744f094359ab8d9; figures/E6_encoders/8744f094359ab8d9 | 3.0 + 3.5 MB | 0.5 | `d463f43cb07cb3fe` | d2-note-draft | 1 |
| derived/render_parity/{95e42e4866c75d26, 08d924f4017a6a2b, 7317296469ccda48}; figures/wp2-twin/render-parity-{the same} | 0.2 + 1.6 MB | 0.7 | `02b5a704137e517c`, `d8bff5d76ff91b53`, `9d8878c1fecd7ce9` | wp2-render-parity | 1 each (2 soft-deleted) |
| derived/E7_il/132e562cf8f33897, 71f8f0b40a551b19; figures E7_il/{e7-il-132e562cf8f33897, e7-il-71f8f0b40a551b19, e7-il-71f8f0b40a551b19-figures-v2} | 0.2 + 1.5 MB | 0.1 | `ffaf51829bb8f21b` and the `-figures-v3` drawing | wp6-h4-design | 1 each |
| figures/D2_pilot/d2-leak-checks-d6c34e5e924d6a4e (first drawing) | 0.6 MB | 0.2 | the `-redrawn` copy | wp3-leak-checks, d2-note-draft | 1 |
| figures/E5_lesions/e5-lesions-smoke-restat-3d87046bc3a4f709 | 0.1 MB | 0.4 | `-r2` | wp3-lesions-smoke | 1 |

The records leave these in place on purpose (provenance of the numbers in earlier sections); the board's
sprint 9 to 12 tables quote some of them. Deleting a group-2 run makes the record's path dangle. Two runs
the records call superseded are held back (see "Found and not proposed"): the D1 note quotes numbers that
only they hold.

### Group 3: ladder/0.2 instances (3.65 GB, 33 directories)

32 instances of `ladder/0.2` (10 of N1 at 132 MB, 10 of N3s at 82 MB, 10 of N5 at 134 MB, 2 identity at 44 MB)
and its floor table `derived/ladder_floor/3341ad2a07c8f00a`. The ids, under `derived/ladder/<rung>/`
(each manifest says `ladder/0.2`; every rung also holds 0.3 instances, which stay):

- N1: 102e05085ae88f74, 183f6366d0d6f03e, 343bd3a11f0325e9, 3de0cddfc44acded, 4e4247393fe59fde,
  aebeb1b3a085d087, b0ab8dfb3ac70f85, b1bb2a48bc2ce75f, d232eb6dde04efba, e613b8a0fd4d6ee9
- N3s: 00dd7af150a8e0ca, 406524b99d98649a, 419b76e7caadded3, 63a9a8e05cb55080, 9480a5b17557ad24,
  a5834ff081b6fa18, ca9dff9521757536, cff714990e3ea123, e7c585dac7a78ed7, edef4e34b0de05c3
- N5: 2593c8223331147f, 651e7ad9760742c4, 6bdc853bfd551634, 9ee2d8d8162b0db3, c2861b9a56602a89,
  cf2d904bacc154ae, d3f17ea92a91ad96, dbe6e226a62bebdf, dd499ef7c12fabb7, f5b8ae142e8bf987
- identity: 61c4e792b439bfd0, 8304afb0eed7ca9e
 Age 2.7 to 2.8 days. Superseded by ladder/0.3
(swap budget corrected); wp1-ladder-pilot: "its instances and table stay on disk and are not used". None
of the 32 ids appears in any decision record, experiment or analysis file, run card, derived manifest, or
MLflow param or tag. The floor table is named by the record and by MLflow run `682e10d1...`.

### Found and not proposed

| Path | Size | Why it stays |
|---|---|---|
| derived/E1_regime_check/2cbb4846a89d8d9f; figures E1_regime/e1-regime-frontend-frontend-2cbb4846a89d8d9f | 32 + 11 MB | Superseded by the rerun `60a911ad6cece36f`, but wp1-operating-point-frontend.md says "the tables above are from the first run and stand" and the D1 note's regime row cites them. Held until the record and the note cite the rerun alone. |
| derived/ppo_gru/20261010T064800Z (Isaac preflight); figures/E7_rl/ and animations/E7-rl/ of it | 9 + 0.3 + 0.6 MB | The D1 note's 11.3 environment steps/s and 490 h per seed come from it; no MLflow run keeps them (scratch store only) and there is no rerun. Held; wp6-ppo-smoke asks the PI. |
| derived/ladder/N9 (3 instances of ladder/0.3, superseded by 0.4) and derived/ladder_floor/b4fde512b2193a38 | 178 MB | wp3-ladder-rungs says they "stay on disk unchanged"; the old N9 floor table is named three times. PI decision. |
| derived/twin_episodes/20261008T180823Z, derived/frontend_cache/68d9cf1e77830221/20261008T154509Z and 20261008T180823Z, their figures and movies | 0.7 + 2.4 GB | Inputs of the sprint 6 pilots (group 2) but also of the twin gate and the teacher labels; wp3-openloop-blocks keeps them. |
| derived/twin_batches probes: 133057Z 1.5, 133554Z 1.6, 133916Z 5.6, 162446Z 1.4, 155229Z to 160518Z 1.3 (4 dirs), 084719Z 1.3, 085231Z 0.6 GB; the 13 dry-run and still-probe batches under 130 KB | 13 GB | Render-parity and campaign evidence (MLflow runs cite them); no record calls them superseded. |
| derived/il_gru/1d65478f9aead648, 95578aedac51035f; the DAgger run directories | 46 MB + 150 MB | wp6-il-gru-smoke: not loadable by the current code (`KeyError: 'kind'`), left in place for a new round 0. |
| derived/frontend_cache/68d9cf1e77830221 (root), derived/input_map/68d9cf1e77830221, derived/leak_checks/d6c34e5e924d6a4e, `-redrawn` and `-figures-v3` figure directories, `-r2` | | Flagged by the script's sentence matching (a shared id or a sentence that also names the replacement); they are current. |
| cache/uv (29.8 GB) | | Hard-linked into the Isaac Lab venv: deleting it frees almost nothing. Regenerable. |
| MLflow: 11 runs tagged `superseded`, 11 soft-deleted | | No data directory carries their ids; nothing to delete. |

## 4. Cleanup

`scripts/storage_cleanup.sh` lists the three groups above with sizes and deletes nothing. With `--yes` it
asks once per group and deletes the group's directories on "yes" (`rm -rf` of directories under the data
root, symlinks skipped, missing paths reported). Not run here; every path in it was checked to exist
(24, 36 and 33 entries, none missing). After a deletion, tag the MLflow runs that point to the removed
directories (not done by the script) and drop the lines of the board that quote them if wanted.

## Open for the PI

- Which groups to run. Group 1 is stale by name or by schema (the pickle-only encoder run) and the 5 GB
  flicker caches that the code no longer reads; group 2 is the records' own "may be removed" questions
  (a1a1 in group 1, the closed-loop smokes and first bundle) plus the rest of the superseded runs;
  group 3 has no pointers at all. The PPO preflight and the first front-end regime run are held back
  because the D1 note quotes numbers only they hold.
- Whether the old N9 (ladder/0.3) instances and floor table, the sprint 6 caches and the render-parity
  probe batches (about 16 GB together) stay.
- The budget mapping in the report's `BUDGET` and the DN-pool/RO-all split are the inventory's reading.
