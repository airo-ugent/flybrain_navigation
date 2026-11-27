# WP1 record: the deterministic uncompiled GPU step as the engine option (sprint 23, task 1)

Status: 2026-10-12. **Decision taken by the PI (decision 3 of 2026-10-12, docs/decisions/pi-decisions-2026-10-12.md) and
implemented here. It is not yet the OSF registration.** Every number below is a smoke until the
registration note is filed. The record follows wp1-gpu-step-spread.md (sprint 21), option B. The second
half of decision 3, one registered Poisson kick seed per run and its SD from a 9-seed sweep, is sprint 24
and is not done here.

**Operating point of the runs here** (sprint 21's stand-ins; the registered point comes from sprint 24):
Poisson background 2 Hz at gain 0.06875 mV, g_fe 0.05, s = 1, ties_fixed, no synapse threshold, histamine
excitatory, units off, dt 1 ms, float32. The material is the 16-room batch 20261009T083448Z, blocks e00 and
e01 (30 s each, 1,500 frames).

## Result in four lines

1. **The option exists and is chosen from the config.** `step: deterministic` runs the graph-captured
   sync-free step without torch.compile, under `torch.use_deterministic_algorithms(True)`, on the paths
   that build their GPU engine through `states.gpu_step`: the open-loop pilot (and, through the pilot config
   it loads, the leak checks), the D1 gates, the regime check's front-end grid and the closed loop (list in
   Implementation). The regime check's constant-current and fallback grids, its qRTF and its throughput
   options refuse it; the other configs do not use it (below). `step: compiled` (the default) is the step
   used so far. The CPU step is the same for both.
2. **Bit-identical across repeats and batch shapes** (the connectome, 2 blocks, batch 1 and batch 4, two
   runs each). All four runs give the same nominal DN features on both blocks, and the two batch-4 runs
   agree on all four rows. The states also equal, bit for bit, the sprint 21 probe arms `cuda-eager-det-b1`
   and `cuda-eager-det-b4` (stored in `gpu_step_spread/cfad0be3b0d8417a`, made a day earlier through
   `step_variant`). The compiled step gave four different results in four runs.
3. **Rate parity against the CPU step passes** (DN pool, docs/04 thresholds): r 0.999995, 100% within
   tolerance, mean 9.5601 against 9.5554 Hz. The trains part from the CPU after frames 235 and 421 (4.7
   and 8.4 s), the same frames as in the sprint 21 probe. The deterministic step is reproducible, but it
   is not equal to the CPU step.
4. **Cost: 2.0x (sprint 21) to 2.9x (sprint 23) the state time at batch 4** (35.1 against 12.1 s per
   4-stream block today; 22 against 11 s in sprint 21). The 2.9x is an upper bound: this sprint's own
   gates run shared the card with the deterministic batch-4 arms but not with the compiled ones (see
   the timing section). 2.0x is the cleaner figure. At batch 1 the deterministic step is
   faster per block than the compiled one when the compiled one overflows its capacity and reruns (24.7
   against 15.1 to 28.7 s). The deterministic step never overflowed at x1 here.
   - A K = 5 pilot's states: about 2.5 h GPU against 52 min.
   - A K = 19 pilot's states on the 16-block material: about 9.0 h against 3.1 h.
   - Both scale linearly with the replay length (below).

## Implementation

| Path | Lines (diff) | What |
|---|---|---|
| `flybrain/config.py` | +15 / −1 | `Step = Literal["compiled", "deterministic"]`; `RunConfig.step` (default `"compiled"`). A wrap serializer leaves the default out of `model_dump`, so every existing config keeps its config hash and its output keys (checked: the minimal config's hash is unchanged against HEAD). `step: deterministic` enters the dump and the hash, so it gives new output directories |
| `flybrain/core/torch_csr.py` | +19 | `SyncFreeCSREngine(deterministic=...)`. `_advance` runs the steps, including the CUDA-graph capture, under deterministic algorithms and restores the caller's mode (and its warn-only flag) after. `compile_step` together with `deterministic` is refused (ValueError): that combination drops the recurrent input at batch > 1 (sprint 21) |
| `flybrain/openloop/states.py` | +14 / −6 | `gpu_step(batch, dt_ms, cap=1, step="compiled")`. `"deterministic"` gives `compile_step=False, deterministic=True` and is otherwise the same (CUDA graph, one 20-step chunk per frame, the same capacities). An unknown step raises |
| `scripts/run_openloop_pilot.py` | +4 / −2 | `engine` passes `cfg.step`. The stand-in line now reads "compiled unless the config sets step: deterministic (PI decision 3, not yet registered)". The ledger records `gpu_step` |
| `scripts/run_d1_gates.py`, `scripts/run_regime_check.py` (front-end grid, `gpu_point`), `sim/tasks/controller.py` (closed-loop `Core`) | 1 call each, docstrings | pass `cfg.step` to `gpu_step`. The leak-check script steps through `run_openloop_pilot.collect` with the pilot config it loads, so it takes that config's `step` |
| `scripts/gpu_step_shape_spread.py` | 1 | `step: compiled` added to `LATER`, the defaults its own serializer drops (it replaces the base one), so the sprint 21 and 22 keys are unchanged (its test `test_later_fields_leave_the_sprint_21_dumps_unchanged` caught this) |
| `tests/unit/test_deterministic_step.py` (new) | 151 | 7 tests (the seventh, the refusal above, added in the sprint 23 review): the config option, its hash and its refusal of an unknown step; the `gpu_step` keywords; compiled plus deterministic refused; on the CPU the deterministic mode is on only while the engine steps, is restored after, and gives the plain step's features bit for bit; the pilot's `engine` hands `cfg.step` through; (marked `gpu`) bit-identity on a repeat and at batch 1 and 3 on a small graph |
| `sim/tests/test_closed_loop_batch.py` | +4 / −2 | its CPU stand-in for `gpu_step` takes the new argument |
| `scripts/run_regime_check.py` (`GridConfig` and its subclasses, `QrtfConfig`, `ThroughputConfig`) | +11 | a validator refuses `step: deterministic`: these paths build the engine with `driven_engine` (the default torch CSR step) or from their throughput options and would write the field into the run card and ignore it. Test `test_regime_paths_that_ignore_the_step_refuse_it` |
| `scripts/det_step_parity.py` (new, sprint 23 review) | 206 | the parity and timing measurement below, moved from the session scratchpad into the repository; reads only, writes `results.yaml` and a manifest that hashes its inputs under `data/derived/det_step_parity/<key>/`, refuses an existing directory |

**Which configs honour `step`.** Honoured (the engine comes from `states.gpu_step(..., cfg.step)`):
`PilotConfig` (`scripts/run_openloop_pilot.py`, `engine`), `GatesConfig` (`scripts/run_d1_gates.py`),
`FrontendGridConfig` (`scripts/run_regime_check.py`, `gpu_point`) and `ClosedLoopConfig`
(`sim/tasks/controller.py`, `Core`). The leak checks (`scripts/run_leak_checks.py`) take the step of the
pilot config they load, not of their own `LeakConfig`. Refused (validator): `GridConfig`,
`RegimeCheckConfig`, `FallbackConfig`, `InstanceGridConfig`, `QrtfConfig`, `ThroughputConfig`. Not used and
not refused: `E1ShiuConfig`, `T4Config`, `LeakConfig`, `E5Config`, `DescriptorsConfig` and `SpreadConfig`
(whose arms choose their own step); a config at the registered point sets `step: deterministic` only on the
four honouring paths.

No YAML config was changed. The existing configs are the records of past runs, and setting
`step: deterministic` in them would re-key their outputs. The configs at the registered point (sprints 24
and 25) set it. The throughput option table (`ThroughputConfig` options in `run_regime_check.py qrtf`) has
no deterministic row. The measurement here goes through the pilot's own path instead.

## Parity and timing (smoke; GPU 0, shared card)

All runs went through `run_openloop_pilot.run`: a fresh engine per block, capacities doubled on overflow,
and the wall time of the block including compile, capture and any rerun. The connectome
(`ladder/identity/abdbef8fd7035e0b`) and core seed 0 + block index were used, as in the pilots. Batch 1 is
the nominal stream alone. Batch 4 is nominal, T4.1, ego/nominal and ego/T4.1. The comparisons use the
nominal row.

| Pair (nominal row, blocks e00 and e01) | Blocks bit-identical | First differing frame | Feature r | Rate parity r (active) | Within tolerance |
|---|---|---|---|---|---|
| deterministic b1, r0 against r1 | **2 of 2** | none | 1 | 1 | 100% |
| deterministic b4, r0 against r1 (all 4 rows) | **2 of 2** | none | 1 | 1 | 100% |
| deterministic b1 against b4 (r0; r1) | **2 of 2; 2 of 2** | none | 1 | 1 | 100% |
| deterministic (b1 and b4) against CPU b1 | 0 | 235, 421 | 0.99397 | 0.999995 | 100% |
| compiled b1, r0 against r1 | 0 | 185, 558 | 0.99421 | 0.999996 | 100% |
| compiled b4, r0 against r1 | 0 | 161, 25 | 0.99268 | 0.999993 | 100% |
| compiled b1 against b4 (r0) | 0 | 448, 25 | 0.99349 | 0.999995 | 100% |
| compiled b1 / b4 against CPU b1 | 0 | 37, 94 / 37, 25 | 0.99259 / 0.99240 | 0.999993 / 0.999991 | 100% |

DN-pool mean rate (two blocks): CPU 9.5554 Hz, deterministic 9.5601 Hz in all four runs, compiled 9.5530 to
9.5548 Hz. The CPU states equal the sprint 21 `cpu-b2` arm bit for bit, as expected of the CPU step.

| Arm | Wall per block, e00 / e01 (s) | Mean | Notes |
|---|---|---|---|
| deterministic b1 r0 / r1 | 24.2 / 23.3; 27.9 / 23.4 | 24.7 | no overflow at x1 |
| deterministic b4 r0 / r1 | 33.8 / 34.7; 35.2 / 36.6 | **35.1** | 8.8 s per stream |
| compiled b1 r0 / r1 | 15.1 / 26.8; 28.7 / 23.7 | 23.6 | 3 of 4 overflowed at x1 and reran at x2; 15.1 s is the one clean block |
| compiled b4 r0 / r1 | 11.9 / 12.5; 12.3 / 11.7 | **12.1** | |
| CPU b1 (6 threads, in the same job) | 41.5 / 47.7 | 44.6 | |

The ratio at batch 4 is 35.1 / 12.1 = **2.9x**. Sprint 21 measured 22 / 11 = 2.0x at batch 4, and 31
against 20 s (1.5x) at batch 1. Both runs were on the shared card: at the start of this one, GPU 0 showed
76 GB in use and 73% utilisation by another user. This sprint's own gates run
(d1-gates-bcd-30-0ab525d54ba5f3d9, GPU 0, 11:06:36 to 11:11:52; logs `det-step.log` and
`d1-loom-controls.log`) also shared the card. Its g_fe grid and core phase (11:08:21 to 11:10:51, own peak
2.02 GB) covered the deterministic batch-4 arms (11:07:39 to 11:09:59) completely. The compiled batch-4
arms (11:11:34 to 11:12:22) ran after that phase, while only ffmpeg movies were written. The comparison
is therefore biased against the deterministic arm: 2.9x is an upper bound from a confounded measurement,
and sprint 21's 2.0x is the cleaner figure. The record gives the cost as a range from 2.0x to 2.9x. A
clean retiming needs an idle-card window (not run). A larger batch was not timed. With the step now shape-free, batching more streams per
engine changes no state.

## Cost per pilot (computed here from the table, state stage only)

| Pilot | Instances x blocks (b4, 30 s, 4 streams) | Compiled (12.1 s) | Deterministic, today (35.1 s, upper bound) | Deterministic, sprint 21 (22 s) |
|---|---|---|---|---|
| K = 5 (1 + 3 rungs x 5) | 16 x 16 = 256 | 52 min | **2.5 h** (+1.6 h) | 1.6 h (+0.7 h) |
| K = 19 (1 + 3 rungs x 19) | 58 x 16 = 928 | 3.1 h | **9.0 h** (+5.9 h) | 5.7 h (+2.6 h) |

- **Scaling with replay length.** The deterministic step costs at most about 1.17 GPU-s per replay second
  per instance at 4 streams (35.1 s per 30 s block, the upper bound above; about 0.73 at sprint 21's 22 s).
  - Decision 5 sets the replay per rung by the reliability rule, with a cap of 5,400 s.
  - At K = 19, a 1,800 s replay for every instance would take 58 x 60 x 35.1 s = 34 h (11.7 h compiled).
  - At the 5,400 s cap it would take 102 h (35 h compiled).
  - The rehearsal's per-rung lengths set where it falls between these bounds.
- **What is not counted.** The g_fe calibration and the CPU parity block of the pilot are unchanged by the
  option and are not in these figures.

## What the registration note will say (draft wording)

> Campaign states are made on one GPU with the torch CSR model's graph-captured sync-free step. The step is
> not compiled and runs with deterministic algorithms on (`step: deterministic`; float32, dt 1 ms, one
> 20-step chunk per 20 ms frame). On a fixed GPU model, driver, CUDA and torch version (pinned in uv.lock and
> recorded in each run card and ledger), a run's states are bit-identical on a repeat and at any batch
> shape. They are not bit-equal to the CPU step: they meet the docs/04 rate-level parity against it (r ≥
> 0.95, at least 90% of active neurons within tolerance), which every run checks on one block. The engine
> therefore adds no run-to-run term to the noise SD. The Poisson kick seed is one registered value per run,
> a declared nuisance factor; its SD is reported from a 9-seed sweep at the registered point (sprint 24).

## Runs

From the repository root, `export PATH=$HOME/.local/bin:$PATH`:

| Run | Command | Wall | Outcome |
|---|---|---|---|
| det-step (tmux, GPU 0) | `scripts/polite_run.sh -c 6 -m 48G -g 0 -t det-step -- uv run --frozen --extra frontend python -I <scratchpad>/det_step_parity.py <scratchpad>/det_step_out` | 11:05:14 to 11:13:53 (8.7 min) | exit 0; own peak 2.14 GB allocated; tmux session killed after exit; log `~/data/flybrain/logs/det-step.log` |
| adopt (CPU, sprint 23 review) | `scripts/polite_run.sh -c 6 -m 32G -g none -- uv run --frozen --extra frontend python -I scripts/det_step_parity.py --adopt <scratchpad>/det_step_out/results.yaml` | seconds | wrote `data/derived/det_step_parity/8f17371c7edfb66c/` (results.yaml, SHA-256 `46c524bd…`, byte for byte the scratch file; manifest.yaml with the input hashes and the run's git state); no rerun. Rechecked after the review: `--adopt` with `--root` in the scratchpad rebuilds key 8f17371c7edfb66c and both files byte for byte |
| GPU tests | `scripts/polite_run.sh -c 6 -m 48G -g 0 -- uv run --frozen --extra frontend python -m pytest -q tests/unit/test_deterministic_step.py tests/unit/test_gpu_step_spread.py tests/unit/test_openloop.py tests/unit/test_core_throughput.py` | 54 s | 41 passed (the CUDA-only tests included) |

The run was made with a scratch script in the session scratchpad, written to `det_step_out/results.yaml`
(wall time, per-row DN-pool rates and the SHA-256, first 16 hex, of each row's features per arm and block).
In the sprint 23 review the script was moved into the repository as `scripts/det_step_parity.py` (the same
measuring code; output key, manifest and `--adopt` added) and that results.yaml, unchanged, was stored with
its manifest in **`data/derived/det_step_parity/8f17371c7edfb66c/`**. The manifest hashes the inputs (the
pilot config `experiments/E3_openloop/blocks.yaml`, the input map's `input_map.yaml`, the connectome
instance's manifest and the manifests of episodes e00 and e01), records the run's git state (9e1c027,
dirty) and the status line (smoke under PI decision 3, not yet the OSF registration). Every number in the
tables above is read from that results.yaml. The script reads, without writing:
- the front-end cache of e00 and e01;
- the connectome instance;
- for the bit-for-bit check, the sprint 21 arms `cuda-eager-det-b1`, `cuda-eager-det-b4` and `cpu-b2` in
  `gpu_step_spread/cfad0be3b0d8417a`.

Row SHA-256 values (nominal):
- deterministic: e00 `3b961d48ae64e77c`, e01 `d4be92fc1fa91301` (all four runs and both sprint 21 probe
  arms);
- CPU: `373d8f1d314904a4`, `4014825dda941ea4`.

No MLflow run. Git 9e1c027, dirty (this sprint's uncommitted work).

The script's method (a rerun, `scripts/det_step_parity.py` without `--adopt`, under the GPU command of the
docstring; it refuses to overwrite the stored directory, so a rerun needs a changed input or a new root):
- It loads `experiments/E3_openloop/blocks.yaml` as the material and its `plan` and `front_end` for blocks
  0 and 1.
- For each arm it calls `run_openloop_pilot.run` with `cfg.model_copy(update={"step": ..., "device": ...})`
  at g_fe 0.05 and seed 0 + block.
- The arms, in order: deterministic b1 x 2, deterministic b4 x 2, compiled b1 x 2, compiled b4 x 2, CPU b1.
- The comparisons use `flybrain.core.parity.rate_parity` on the nominal row's DN rates, `np.array_equal`
  on the features, and the first frame where any DN differs.

## Choices made here (for review)

1. **A `step` field on `RunConfig`, not a fourth `Engine` value.** The model is the same `torch_csr`; only
   its GPU form changes. The field means nothing on the CPU.
2. **Default left at `compiled`, omitted from the hash.** No past output re-keys. A config at the
   registered point must name `step: deterministic` explicitly. Sprint 25's configs should do so, or the
   default flips once nothing of the old form remains to be resumed.
3. **Deterministic mode scoped to the engine's own steps**, not set process-wide. Other code in the same
   process, such as flyvis on the GPU in the closed loop, keeps its own mode. flyvis on the GPU is not
   covered by this decision and was not checked for determinism here.
4. **Measured through the pilot's path.** The step is exactly what a campaign run would use, and the wall
   includes compile and capture.

## Open (not decided here)

- Whether flyvis on the GPU in the closed loop also needs a deterministic mode for registered closed-loop
  runs. The open-loop pilot reads cached currents, so it does not need one.
- A larger batch per engine (more streams per block) to win back part of the 2 to 3x. Not timed.

## Verification

- ruff check and format clean over the repository.
- Full CPU suite (`pytest tests/unit tests/invariance tests/golden tests/benchmark sim/tests` under
  polite_run -g none): 750 passed, 7 skipped, 1 failed. The failure is
  `tests/unit/test_d1_gates.py::test_baseline_scorer_margin_from_the_lead_in_spread`, in a test and script
  that a parallel task of this sprint (the loom-gate scorer) is editing; this task does not touch them.
- The new tests, 6 of them: 5 passed and 1 skipped on the CPU, all 6 passed on GPU 0.
- Sprint 23 review (findings applied: parity evidence stored, the refusal validator, the honouring list):
  ruff clean (301 files); full CPU suite 754 passed, 7 skipped (CUDA only), 0 failed; `check_disclosure.py`
  OK; `verify_hashes.py` every manifest matches. The test file now holds 7 tests (6 passed, 1 skipped on
  the CPU); the GPU test was not rerun.
