# WP2: the twin batches' GPU checks read this process's memory (2026-10-16, sprint 30e)

Status: **a code change to how a run checks itself, not a result.** Nothing here is registered; every number
is a smoke until the registration note is filed. The 12 GB share and the 512 MiB tolerance are [design]
(the orchestrator ruling of 2026-10-12 17:50 and `sim/spike/_common.py`). CPU only: no GPU run, no Isaac.

Why: PI decision 56 (2026-10-16, 16:45): "The post-hoc GPU checks read whole-card totals. **Per-process
memory, the same 12 GB share as the bar.**" The sixteen-room timing batch (`wp2-t1-timing-batch.md`, GPU
checks section) ended with status 1 on two GPU checks that read nvidia-smi's whole-card totals on a card
shared with another job (decision 42: two vLLM workers hold about 91 GB of each card).

## What changed

One shared helper, `sim/spike/_common.py` (`GpuMonitor` and `Spike.gpu_checks`), used by every Isaac
script that subclasses `Spike`: `sim/tasks/t1_batch.py` (twin batches and their ego re-renders),
`sim/tasks/closed_loop_batch.py`, `sim/tasks/closed_loop.py`, `sim/tasks/t1_episode.py`,
`baselines/ppo_gru/train.py` and the five spike scripts.

- **Sampling, unchanged in where and how often:** the first sample when the `Spike` is built (before the
  app starts, so before the scene build), then every 0.5 s on a thread until `gpu_checks` at the end; peak
  is the maximum over all samples, growth is peak minus the first sample.
- **What a sample reads:** two nvidia-smi queries, `--query-gpu=index,uuid,memory.used` (whole-card totals)
  and `--query-compute-apps=gpu_uuid,pid,used_memory` filtered to `os.getpid()` and mapped to the card index
  through the UUID (`parse_smi`). A card the process does not appear on reads 0. pynvml is not in the Isaac
  environment; the query is the same per-process one as `sim/tasks/controller.own_gpu_mib`, with
  `gpu_uuid` added to map the memory to a card.
- **Which process holds the memory:** this one. `start_app` runs Kit in-process through `AppLauncher`
  (no child process), and the stored closed-loop runs show it: their per-process peak (`own_gpu_peak_mib`,
  the same query) is 32 to 722 MiB under the whole-card growth in 10 `closed_loop` runs and 34 to 799 MiB
  under it in 42 `closed_loop_batch` runs, so the renderer's memory is counted under this PID. Children are
  therefore not followed.
- **The checks (names unchanged):**

| Check | Before | Now |
|---|---|---|
| `gpu_memory_under_24GB` (all `Spike`s) | whole-card growth on this card <= 24,576 MiB | this process's peak on its card, 0 < peak <= 24,576 MiB (0 means nvidia-smi never listed the PID, so nothing was measured) |
| `gpu_growth_under_12GB` (`t1_batch.py`) | whole-card growth on this card <= 12,288 MiB | this process's peak minus its baseline on its card <= 12,288 MiB (code unchanged: it reads `growth_mib`, which is now per-process) |
| `renderer_stays_on_one_gpu` (all `Spike`s) | whole-card growth on every other card <= 512 MiB | this process's growth on every other card <= 512 MiB (expected 0: `CUDA_VISIBLE_DEVICES` holds one index) |
| `gpu_memory_measured` | fails when nvidia-smi cannot be read | the same |

- **result.json, `metrics.gpu_memory`:** the fields `baseline_mib`, `peak_mib`, `growth_mib` keep their
  names and now hold this process's memory per card; `card_baseline_mib`, `card_peak_mib` and
  `card_growth_mib` beside them hold the whole-card totals as plain numbers (no check reads them);
  `n_samples` as before; the `note` says which is which. The checks' expected strings are unchanged; the
  24 GB check gained a note, and `renderer_stays_on_one_gpu`'s note now reads "this process's memory on
  the other cards" (the old one, "other users' load changes also show here", no longer applies).
- `t1_episode.py`'s `gpu_growth_under_10GB` reads `growth_mib` too and becomes per-process with no edit.
- Left as they are: the closed-loop scripts' own `own_gpu_under_12GB` / `own_gpu_under_8GB` and the PPO
  script's check (already per-process, sampled every 50 or 250 steps by the loop); they now sit beside a
  0.5 s per-process sample of the same quantity.

Lines: `sim/spike/_common.py` 294 to 323 (one nvidia-smi call site: `versions()` uses `smi()`); `sim/tasks/t1_batch.py` 825 to 825 (the cap's comment only).
New tests: `sim/tests/test_gpu_monitor.py` (parsing, the driver call mocked and failing, the arithmetic on a
fake sampler built from the timing batch's whole-card figures, the five pass/fail cases of the two shared
checks including 512 and 513 MiB on the other card and a zero reading) and
`tests/unit/test_pilot_siblings.py` (below).

## The stored batches under the new rule

No stored twin batch can be re-scored: their result.json files hold the whole-card totals only (every
`twin_batches/*/result.json` has `gpu_memory.baseline_mib/peak_mib/growth_mib` as card totals and no
per-process sample).

| Batch | Whole-card figures (stored) | Under the new rule |
|---|---|---|
| `20261016T083157Z`, the timing batch (16 rooms) | GPU 0 baseline 74,557, peak 88,700, growth 14,143 MiB; GPU 1 baseline 79,498, peak 84,416, growth 4,918 MiB; status 1 on `gpu_growth_under_12GB` and `renderer_stays_on_one_gpu` | **Not computable** (whole-card totals only). On GPU 1 the process could hold nothing by construction (`CUDA_VISIBLE_DEVICES=0`, multi-GPU rendering off), so the renderer check would read 0 and pass; that is an inference, not a measurement. Whether this process's growth on GPU 0 was under 12,288 MiB is unknown: the 14,143 MiB mixes it with the other job's. |
| `20261016T112003Z`, its ego re-render | GPU 0 growth 12,818 MiB (failed `gpu_growth_under_12GB`); GPU 1 growth 18 MiB | Not computable, for the same reason. |
| `20261013T111719Z`, `20261013T115701Z` (two-room smoke and ego) and the 2026-10-09 batches | GPU 0 growth 848 to 10,575 MiB, GPU 1 18 or 36 MiB; all passed | Not computable; a card's growth equals this process's only if the other jobs' load stayed flat, which nothing records. |

What the stored data do allow, from the closed-loop runs that also recorded the per-process peak
(`own_gpu_peak_mib`, sampled every 50 or 250 steps): every `gpu_memory_under_24GB` there would still pass
(per-process peaks 6,554 to 9,923 MiB), and every `renderer_stays_on_one_gpu` too (their GPU 1 whole-card
growth was 18 MiB throughout). The next twin batch is the first whose result.json holds both.

## The pilot's sibling scripts

`tests/unit/test_pilot_siblings.py` imports `scripts/run_leak_checks.py`, `det_step_parity.py`,
`gpu_step_shape_spread.py` and `run_d2_pilot_stats.py` as modules (each guards its main behind
`__name__`), and reads their source with `ast`: every `pilot.<name>` (where `pilot` is the alias of
`from scripts import run_openloop_pilot`) must exist in `scripts/run_openloop_pilot.py`, and every call
`pilot.f(...)` must bind to `inspect.signature(f)`, which covers `front_end`'s five arguments in
`det_step_parity.py` and `gpu_step_shape_spread.py`. A synthetic source with `pilot.no_such_name` and a
four-argument `front_end` call shows both are caught. At HEAD all four pass; `run_d2_pilot_stats.py`
references no pilot attribute (its `pilot` is a local path).

## Checks run

All on the CPU (`CUDA_VISIBLE_DEVICES` empty), no GPU, no Isaac:

- The two new test files, twice: 15 passed both times (`sim/tests/test_gpu_monitor.py` 10,
  `tests/unit/test_pilot_siblings.py` 5).
- With `sim/tests/test_closed_loop_batch.py`, `test_spike_preflight.py`, `test_log_result.py` and
  `test_twin_batch.py`: 58 passed.
- ruff check and format on the four touched Python files: clean.
- The full suite once through `scripts/polite_run.sh -c 6 -m 32G -g none` first gave 947 passed, 7 skipped,
  1 failed in 389 s: `tests/unit/test_pilot_multicamera.py::test_t1_k5_config_validates_once_filled`
  asserted the `<BATCH>` and `<EGO>` placeholders were still in `experiments/E3_openloop/pilot_t1_k5_ego.yaml`,
  which commit 05f1a68 filled with the timing batch and its ego re-render. This sprint fixed it (commit
  54e387c): the test is renamed `test_t1_k5_config_validates` and the placeholder assertion removed
  (`tests/unit/test_pilot_multicamera.py:242`); the other assertions are unchanged. After it the suite is
  **948 passed, 7 skipped** (780 in `tests/`, 168 in `sim/tests`; pytest's testpaths is `tests/` only, so
  `sim/tests` must be named).
- `scripts/check_disclosure.py` OK; `scripts/verify_hashes.py` every file matches.

## Open questions for the PI

1. **The 24 GB check's zero guard.** A per-process peak of 0 now fails `gpu_memory_under_24GB` (nvidia-smi
   never listed the PID, so the run measured nothing). Every Isaac run holds memory, so this should only
   fire if the driver hides processes (a container or permissions). It also makes a card-index mismatch
   loud: if nvidia-smi's index ever differed from the CUDA index the checks key on (no `CUDA_DEVICE_ORDER`
   is set in the repo), the own card would read 0 and fail here, and the other card would show the
   renderer's growth and fail `renderer_stays_on_one_gpu`, instead of both passing silently. Note the
   check now reads the peak where it read growth; with the baseline sampled before Kit starts (the PID
   then holds nothing) the two are equal. Recommendation: keep it.
2. **The closed-loop scripts' second per-process check** (`own_gpu_under_12GB`, sampled every 50 steps)
   now duplicates the 0.5 s sample. Retire it in favour of a `gpu_growth_under_12GB` there, or leave both?
