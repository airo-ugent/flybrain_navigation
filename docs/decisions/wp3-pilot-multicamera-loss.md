# WP3 record: the open-loop pilot scores the multi-camera losses (sprint 30d)

Status: 2026-10-16, CPU only, nothing launched. **No result and nothing registered**: every number below is
a smoke or a dry read until the registration note is filed. Authorities: docs/04 1.7 (T4.1 front camera
lost, T4.2 front and left lost, T4.3 three lost with the rear kept, all H1) and 1.9 item 7c (I − I_ego under
the same degradation); docs/05 2.3 and 2.8 (a lost camera's columns pass to the neighbouring fisheyes up to
88° off their boresights; only uncovered columns take grey); PI decisions 20, 23 and 53. The change was
named in wp3-degradations.md ("switching its `front_end` to `conditions.build` reuses every cache built
here") and scoped by the prep notes of 16 October (t4prep, read-only).

## What changed

| Path | Lines before → after | What |
|---|---|---|
| `scripts/run_openloop_pilot.py` | 733 → 762 | `front_end` builds every stream through `flybrain.openloop.conditions.build` (t4_run's path), so a condition may lose several cameras. The `conditions` schema admits a camera id, a list or null, checked against the T4 registry. `plan()` rows are (key, episode, condition) and keep one stream per key and block. The local `cache_root` is gone (`conditions.root_for` is the same rule) |
| `flybrain/openloop/conditions.py` | 95 → 99 | `lost_camera(lost)`: the manifests' and configs' form of a camera set (None, one id, a list), used by `build` and the config validator |
| `experiments/E3_openloop/pilot_t1_k5_ego.yaml` (new) | 110 | the T1 K = 5 pilot from the prep template, conditions nominal, T4.1, T4.2, T4.3, with `<BATCH>` and `<EGO>` left as placeholders; the kick seed is decision 3's, not yet registered |
| `tests/unit/test_pilot_multicamera.py` (new) | 259 | 19 tests on synthetic inputs |
| `scripts/run_leak_checks.py` | 337 → 343 | read the cache root from `flybrain.openloop.conditions` (the pilot's `CACHE_ROOT` is gone) through `cache_dir(map_id, episode, condition)`; the rule and every path are unchanged |
| `scripts/gpu_step_shape_spread.py`, `scripts/det_step_parity.py` | 657, 206 (unchanged) | pass the pilot config's seed to `front_end(m, rows, git, seed, timing)`; the seed only feeds column-condition patterns, which the validator refuses, so their caches and sources do not move |
| `tests/unit/test_leak_checks.py` | 70 → 77 | the leak checks' cache path is the pilot's rule |

### The conditions schema

- A key must be a registry id whose only stage is the sampler (nominal, T4.1 to T4.4, T4.S-lost-C02/C03/C04).
- Its value must be the registry's camera set, in any order. A string is a one-camera list.
- The stored value takes the manifests' form: null, `C01`, or `[C01, C03]` in registry order. So a one-item
  list equals its string, and the stored configs dump as before.
- **Refused, with a message:**
  - the column conditions (T4.S-frames, T4.S-flicker), which would have cached nominal columns under their
    names in the old front end;
  - the read-time conditions (T4.S-latency on the currents; T4.S-scans, T4.5 and T4.6 on the scans);
  - the render conditions (T4.7, T4.8; a render goes under `shifted`);
  - an unknown id;
  - a camera set that differs from the registry's.
- No `degrade` field was added: no config uses one (suckless). The column conditions stay out of the pilot
  until one is wanted.

### One stream per key and block

- `plan()` refuses a second render paired with a block when it brings a key the block already has
  (`SystemExit`: "… already come from <first render>; one render per block and key").
- Before, a second ego render of a block (for example a lit ego listed under `ego`) appended a second
  `ego/<c>`, and `readouts` silently kept the last one.
- The same rule covers two renders of one shifted condition on a block.
- With conditions nominal, T4.1, T4.2 and T4.3, a block with its ego render carries eight streams:
  `nominal, T4.1, T4.2, T4.3, ego/nominal, ego/T4.1, ego/T4.2, ego/T4.3`.
- `designs` and `readouts` then score `ego-src/<c>` against `ego/<c>` per condition. `I − I_ego` per
  condition follows unchanged.

## Checks run

**Unit tests (synthetic inputs, run twice, both 87 passed and 2 skipped (CUDA only); 88 passed and 2 skipped after the review fixes added test_leak_check_cache_dir_is_the_pilot_rule).** The run covered the
new file plus test_openloop, test_d2_stats, test_replay_per_rung, test_degradations, test_sensitivity,
test_registered_point_configs, test_deterministic_step and test_leak*. The new tests:

- A T4.2 loss goes through `front_end` with a stand-in sampler and a stand-in flyvis:
  - the sampler is requested for (C01, C03);
  - the manifest records `lost_camera: [C01, C03]`;
  - every array is bit for bit what `conditions.build` writes into another root;
  - swapping the C01 and C03 frames leaves the T4.2 columns unchanged while the nominal ones change.
- For nominal and T4.1, the pilot's old call (`cache.build(..., lost, cache_root(d))` with `m.sampler(lost)`)
  returns the same directories, and its source check passes.
- A string condition equals the one-item list; the config hash is equal too.
- The four stored pilot configs (blocks, pilot_k5_ego, pilot_k19_ego, sensitivity) keep their config hashes,
  recorded before the change. Their output directories therefore do not move.
- Eleven refusals.
- The ego keys per condition, in `plan()` and `designs`.
- The refusal of a second ego render, and of a second lit render, of one block.
- `readouts` scores each condition's own ego stream: it equals `nested_cv` on that stream.
- The T1 config validates once filled with dummy ids.

**Dry read (CPU, scratchpad sprint30d/dry_check_t4.py, log dry_check_t4.log).** This is the prep's
dry_check extended to T4.2 and T4.3.

- **A: the committed config, filled with dummy ids.**
  - 16 episodes, 16 ego, 16 instances.
  - Conditions `{nominal: null, T4.1: C01, T4.2: [C01, C03], T4.3: [C01, C03, C04]}`.
  - g_fe grid [0.05], 1 Hz at 0.06875 mV, s = 1, deterministic step, seed 0, teacher seeds [0, 1].
- **B: the stand-ins.** These are the stale two-room T1 smoke batch 20261013T111719Z and its ego
  20261013T115701Z. They are left in place, and the pilot does not use them.
  - Roles, episode SHA-256, episode_seed 1,000,000 and 1,000,001, and the ego render's condition (nominal)
    were all read.
  - Block e00 got the eight streams above, and e01 the four nominal-episode ones.
  - The scored sets hold `ego-src/<c>` and `ego/<c>` for all four conditions.
  - The ledger's `env_steps_per_s` was read (3.963 and 3.714). The near-mask share is 1.0. No labels are
    stored yet.
  - The call `conditions.build` hands to `cache.build` was recorded for every stream, and nothing was built.
    For nominal and T4.1, on the episodes and on the ego render, the directory, `lost_camera`, W hash (nominal
    `19b5bb8a96d4d504`, T4.1 `2c391f4efd613dd4`) and degradation are **the same as the old call's**. T4.2
    (`cd1de256313a6bc0`) and T4.3 (`a47a22e5a5c2371a`) go to `frontend_cache/<map>/<episode>/T4.2` and `T4.3`.
  - The real map's W:

    | W | Nonzeros C01 / C02 / C03 / C04 | Covered share |
    |---|---|---|
    | nominal | – | 0.917 |
    | T4.1 | – | 0.897 |
    | T4.2 | 0 / 42,293 / 0 / 118,455 | 0.563 |
    | T4.3 | 0 / 74,626 / 0 / 0 | 0.227 |
- **C: live reuse.** On the loop-room K = 5 ego pilot's block 20261009T083448Z-e00, the new `front_end` read
  nominal, T4.1, T4.2 and T4.3 (built by t4_run) and the ego render's nominal and T4.1 from their existing
  directories.
  - Every source check passed, so nothing was built.
  - Held currents were (6, 1500, 8726).
  - Mean |I − I_nominal| / mean |I_nominal| was 0.010 for T4.1, 0.021 for T4.2 and 0.029 for T4.3, a smoke on
    one block.
- **Nothing was written under data/.** The eye_sampler entries were the same four before and after, since
  the T4.2 and T4.3 W were already cached, and no front-end cache directory was created.

**Lint and suite.** Ruff check and format pass on the touched files. The full suite (unit, invariance,
golden, benchmark, sim/tests; CPU through polite_run) gave 932 passed and 7 skipped (CUDA only) in 399 s; after
the review fixes (leak checks' cache root, the two `front_end` callers' seed), 933 passed and 7 skipped in 410 s.
`check_disclosure.py` is OK and `verify_hashes.py` matches every source.

## Proposed definition for the PI

> In the open-loop pilot, a held-out camera-loss condition (T4.1 front; T4.2 front and left; T4.3 front,
> left and right, rear kept) is the recorded nominal frames, and the ego-motion-only re-render's frames,
> sampled through the frozen map's W built without those cameras (a lost camera's columns pass to the
> remaining fisheyes up to 88° off their boresights; columns none reaches take grey). Its I − I_ego pairs
> the condition on the nominal episode with the same condition on that episode's ego render, one ego
> stream per condition and scene block.

## Cost of the four conditions (the prep's estimates, scaled)

Eight streams per block instead of four double the stream count. All of the following scale with total
frames, which are still unknown.

| Item | Prep estimate (4 streams per block) | Now (8 streams per block) |
|---|---|---|
| GPU time, deterministic step | 3.8 to 7.5 GPU-h | about 7.6 to 15 GPU-h, if the step's cost per stream holds at batch 8 (unmeasured) |
| States | 19 to 24 GB | about 38 to 48 GB |
| Front-end cache (128 streams) | – | about 96 to 120 GB on the drive. The first 64 streams are the same set t4cache would build |
| RAM peak (states held until the readouts, plus held currents of about 20 GB) | – | about 60 to 70 GB, **over the 64G in the prep's launch_pilot.sh**. The workstation has 251 GB; `-m 96G` would hold |

## Left alone

- **The D2 statistics** (`scripts/run_d2_pilot_stats.py` STREAMS, `run_leak_checks.py` CONDS) still read
  T4.1 only. Scoring T4.2 and T4.3 under decision 23's condition-entry rule is a separate change.
- **The read-time and column conditions in the pilot.** No config asks for them.
- **T4.7 and T4.8.** They need renders and a pose-replay question first (prep notes).
- **The prep's launch scripts.** They are in the scratchpad, outside the repository.
- **The stale smoke batches and every data directory.**
- **The frozen plan, the teacher, the people rule and labels.PARAMS.**

## Open questions

1. **Memory and GPU time.** Run all four conditions at K = 5 (about 2× the prep's GPU time and RAM; the
   launch needs `-m 96G`), or nominal and T4.1 first, as the loop-room pilot did?
2. **D2 statistics.** Extend them to T4.2 and T4.3 (I − I_ego per condition, decision 23) before the K = 5
   table?
3. **The template comments.** Filling `<BATCH>`/`<EGO>` with sed also rewrites the placeholder names in the
   comments. This is harmless, but the orchestrator may prefer to fill only the path lines.
