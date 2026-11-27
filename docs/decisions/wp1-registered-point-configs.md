# WP1 record: the configs at the decided operating point (sprint 25, task 3)

Status: 2026-10-12. **Implements the configs for PI decision 1 of 2026-10-12
(docs/decisions/pi-decisions-2026-10-12.md) at the point the sprint 24 sweep chose
(docs/decisions/wp1-operating-point-sweep.md), for sprints 26 and 27. A decision, not yet the OSF
registration: every number these runs give is a smoke until the registration note is filed.** Nothing was
run on the GPU for this record; the configs were validated on the CPU only.

**Update 2026-10-13 (sprint 27, PI decision 20; record docs/decisions/wp1-relaxed-point.md).** The regime
check and the gates move to **g_fe 0.05** (Poisson gain 0.06875 mV, rate 1 Hz, deterministic step
unchanged) under the relaxed regime criterion: band 0.5 to 10 Hz for every superclass (80% in band kept),
under 2% of core neurons above 100 Hz (`REGIME_MAX_FRAC_ABOVE` in `flybrain/core/criteria.py`). Rows (a)
and (b) below carry the new hashes; their headers name decision 20 and two caveats: the relaxed criterion
(VPNs about 18 Hz) replaces the weak-drive caveat, and the drive-alone pass still holds at 0.05 (23 of 25
in the old band, 0.83% above 100 Hz, so also under the relaxed form). Gate (a), the pilot, the seed sweep
and the closed-loop configs are unchanged and stay at decision 1's g_fe 0.0125 below; whether they move
to 0.05 is open (the sprint 27 items that use them wait on the task design). Still a smoke until the
registration note is filed.

## The point and its two open caveats

g_fe 0.0125, Poisson gain 0.06875 mV, rate 1 Hz into every core neuron, the deterministic uncompiled GPU
step (decision 3), one Poisson kick seed per run (`seed: 0`), ties_fixed, no synapse threshold, histamine
excitatory, units off (decision 11), s = 1 (decision 10). Every config's header names the decision, the
sweep record and two caveats the PI has not answered:

1. **Weak visual drive.** The VPNs fire about 5 Hz at this point (4.6 Hz on the connectome), against the
   30 Hz target of the old g_fe stand-in.
2. **Drive-alone pass.** The Poisson drive plus the front end, with no recurrence, pass the regime
   criterion by themselves (24 of 25 in band, 0.04% above 100 Hz), and 94 to 97% of neurons fire at the
   drive-alone rate.

How g_fe is fixed: the regime grid takes `g_fe` directly. The gates and pilot scripts calibrate g_fe by
picking the grid value whose VPN rate (central-to-VPN edges cut) is nearest `g_fe_target_hz`. These configs
give a one-point grid, `g_fe_grid: [0.0125]`, which fixes g_fe for any target. The target keeps the
stand-in 30 Hz and has no effect. The closed loop reads g_fe from the pilot's results.

## The configs

Config hash is the SHA-256 of the canonical JSON of the validated config, as `RunConfig.config_hash`
computes it. The directional run file is plain YAML read by `sim/tasks/closed_loop_batch.py`, so for it
the file's SHA-256 is given.

| Config | Lines | Validated by | Config hash | Run (sprint) | GPU cost (computed from the records) |
|---|---|---|---|---|---|
| (a) `experiments/E1_engine_gate/regime_registered_19.yaml` | 50 (45 at decision 1) | `FrontendGridConfig` (`scripts/run_regime_check.py frontend`) | **decision 20 (g_fe 0.05, band 0.5 to 10 Hz): `0fe96c341638a3cfce1e0bfa0ea3e8f8646e9b86b847a72c0d832b5e526c5f29`**; decision 1 (g_fe 0.0125, band 0.5 to 5 Hz): `b07e453f95e1624e544be6b2e218aef05a2a03f209e38640c0b2ff4f47156449` | regime check, connectome + 19 each of N5, N1, N3c, 24-point grid (26 at decision 1, not rerun; 27 at decision 20) | **about 2.5 h** (2.0 to 2.9 h): compiled 60 min for the same 58 x 24 (sprint 14, run 7851588c) x the deterministic factor 2.0 to 2.9 (wp1-deterministic-step.md); sprint 24's confirmation took 151.5 min beside a second job. Peak about 1 GB |
| (b) `experiments/D1_gates/gates_abcd_30_registered.yaml` | 70 (65 at decision 1) | `GatesConfig` (`scripts/run_d1_gates.py`) | **decision 20 (g_fe_grid [0.05]): `f14cdee22051444b095daa0eb38e05609d3c381d8bebfa9f83e27a05eed4def8`**; decision 1 (g_fe_grid [0.0125]): `fc45ca2e977df5258ba66ea9def06d76d5ac333d5f4626e1f3ef18d8dab0a74f` | gates (b) to (d), 30 trials, connectome, N1-8b236d, N3c-8a1dad, sprint 23 controls; decision 22's gate (c) scorer since sprint 27 (in the code of `scripts/run_d1_gates.py`, no config field) (26 at decision 1; 27 at decision 20) | **about 10 min** (computed 7 to 8.5 min): sprint 23's 5.3 min on the compiled step, plus its core part (28 to 32 s per instance, 3 instances) times 1.0 to 1.9 more for the deterministic step. Peak 2.02 GB there |
| (b) gate (a): `experiments/D1_gates/through_sampler_registered.yaml` | 30 | `ThroughSamplerConfig` (`scripts/run_d1_stimuli.py --through-sampler`) | `2f41b00b704aaff4688681644db336cf8d9d13f6256b2abc30ccd330bd108294` | gate (a), front end only (26) | **none**: CPU, about 3.5 min (d1-sampler run, 203.7 s). The operating point does not enter gate (a) (no core, g_fe or drive), so this file is `through_sampler.yaml` with only a new run_id |
| (c) `experiments/E3_openloop/pilot_k19_ego.yaml` | 160 | `PilotConfig` (`scripts/run_openloop_pilot.py`) | `4e85967c3c4402ce69d61028425db278f752a9f997e0b63ee24d226c05b56340` | open-loop pilot, connectome + 19 each of N5, N1, N3c, 16 blocks x 4 streams (nominal, T4.1, ego/nominal, ego/T4.1) (27) | **5.7 to 9.0 h** state stage on the 16 blocks (480 s): 58 x 16 blocks x 22 to 35.1 s (wp1-deterministic-step.md, cost table: K = 19 row), plus a one-point g_fe calibration and the CPU parity block. With `replay_s` set by decision 5, up to about 34 h at 1,800 s and 102 h at the 5,400 s cap (same record). Disk about 29 GB of states (sprint 20: about 8 GB for 16 instances) |
| (d) `experiments/E1_engine_gate/gpu_step_seed_spread_registered.yaml` | 89 | `SpreadConfig` (`scripts/gpu_step_shape_spread.py`) | `0b83b67581640bc250680f35f2f90742f558b2fb93836a5d0d3200fbc64b9d50` | 9 Poisson seeds (offsets 0 to 8,000) x {connectome, N5-a9f549, N1-8b236d, N3c-8a1dad} = 36 arms, 16 blocks x 4 streams (after the pilot) | **3.5 to 5.6 h**: 36 arms x 16 blocks x 22 to 35.1 s. Sprint 22's 18 arms took 52 min on the compiled step (157 to 205 s per arm); peak 6.0 GB there. Disk about 9 GiB (0.24 GiB per arm in float16). **The 1 h in the task brief does not hold** (see Open points) |
| (e) `experiments/E3_closedloop/closed_loop_k5_registered.yaml` | 62 | `ClosedLoopConfig` (`sim/tasks/controller.py`) | `413e12b2f7b634e1561ba3af94601352fc8af734d5ef51682f98ed4a07e4d6ff` | closed-loop bundle: connectome + 5 each of N1, N3c, readouts from the K = 19 pilot (decision 5); the goal arm is added by `arms_of` (decision 6) | CPU (bundle build) |
| (e) `experiments/E3_closedloop/directional_k5_registered.yaml` | 31 | plain YAML; keys checked against `directional_k5.yaml`, arms against `arms_of(bundle arms)` | file `f00554bcc68aed6cd9e3809ec3c00d811a57ed169f45c8e5294ea4b77763eef5` | K = 5 directional loop, 12 arms (goal included) x 2 conditions = 24 batches, episodes end at goal-region arrival (27) | **about 5 to 6 h**: sprint 19's one-rule chain ran 22 batches in about 5.3 GPU-hours (median 11.9 min per batch, 11.5 to 22.0), so 24 batches take about 5.8 h. Two effects were not timed. The deterministic step's share is small: the core took 0.063 of 6.9 wall s per robot s in the one-environment loop. Ending at arrival does not shorten a lockstep batch unless every room arrives early. Own peak about 9.5 to 9.7 GiB there |

Total at the 480 s replay: about 17 to 23 GPU-hours (computed: the sum of the rows above), all on GPU 0
shared, plus a few CPU minutes. Of that, 2.6 to 3.1 h are sprint 26's regime and gates runs; the rest
needs the pilot first.

Two configs are new beyond the five the task named. `through_sampler_registered.yaml` exists because gate
(a) runs in its own script. `closed_loop_k5_registered.yaml` exists because the directional run takes its
operating point, arms and readout source from a bundle config.

## Run order (the configs depend on each other)

1. `regime_registered_19.yaml`, `gates_abcd_30_registered.yaml`, `through_sampler_registered.yaml`. No
   dependencies.
2. `pilot_k19_ego.yaml` (output key computed here: **`openloop_pilot/185d24b3b6395c42`**, from config and
   sources with `replay_s` unset; the key moves if `replay_s` is set).
3. Then put the pilot's output directory in the two `TODO(orchestrator)` lines:
   - `gpu_step_seed_spread_registered.yaml`, `pilots: k19-b4`;
   - `closed_loop_k5_registered.yaml`, `pilot`.

   Both hold `data/derived/openloop_pilot/PENDING-pilot-k19-ego` until then (no such directory exists or
   was created). Their config hashes above change when the path is filled in.
4. The seed sweep, and the bundle (`python -m sim.tasks.controller ...closed_loop_k5_registered.yaml`)
   followed by the 24 directional batches.

## Validation (CPU only, `polite_run -c 6 -m 32G -g none`)

- Each config loads under its script's class. The validation script was a scratchpad file (`python -I`).
  Every listed instance directory has a manifest.
- Cross-checks:
  - the seed sweep's networks are in the pilot's instance list, as the script requires;
  - the bundle's arms (with `arms_of`) are in the pilot's instances;
  - the directional arms are in the bundle's arms;
  - the bundle and the pilot share gain, rate and step.
- **No key collides with an existing directory.**
  - No run_id appears twice under `experiments/`.
  - Before the runs of 2026-10-13, none of the six config hashes appeared in any `manifest.yaml` or
    `run_card.yaml` under `data/derived/` (rechecked for the two decision 20 hashes that day before the
    runs: 1,499 files scanned, no hit); the run cards of `E1_regime_check/b3a82b2897e05a5b` and
    `D1_gates_bcd/76fdfe33ce4ae89c` now carry the two decision 20 hashes.
  - The regime and gates keys also include the git sha and dirty flag, so an existing directory would need
    both the same config and the same tree.
  - The pilot's full output key `185d24b3b6395c42` does not exist.
  - The seed sweep's key needs the pilot's manifest, so it is not computable before the pilot runs.
- Unit test `tests/unit/test_registered_point_configs.py` (99 lines, 11 tests; 150 lines, 13 tests after
  decision 20: the header test takes decision 20's words for the regime and gates configs and decision 1's
  for the rest, and `test_relaxed_criterion` pins the 2% bar, the 0.5 to 10 Hz band and the notes). Every config parses under
  its class, sits at the point, and its header carries the decision, the record, "smoke until the
  registration note" and both caveats. The pilot has 19 per rung. The cross-links above are checked. The
  last test (added in review) checks that both scripts' stand-in lists follow the config.
- ruff check and format clean on the test.

## Parallel tasks seen in the working tree

- **Task 2** added `PilotConfig.replay_s` (rung -> s or `default`; unset keeps every block for every
  instance, and an unset field is left out of the dump). The pilot config names the field in a comment and
  leaves it at its default.
  - Lengths above 480 s need more distinct scene blocks listed (another twin batch), because the script
    refuses to repeat blocks.
  - The per-rung lengths from the reliability rule are not set here.
- **Task 1** added the goal arm to every bundle (`controller.arms_of`) and the run-file keys `step` and
  `poisson_seed`. The directional config includes `goal` and sets both keys, as `directional_k5.yaml` now
  does.

## Open points for the orchestrator

- **Order against the board.** The sprint queue puts the 9-seed sweep in sprint 26 and the pilot in
  sprint 27. The spread script needs a pilot at the point as material and reference (operating point
  checked against its run card, plus its g_fe and teacher labels). Either the pilot runs first, or a small
  reference pilot is added. The smallest one is the connectome plus the three seed-0 instances: about 0.4
  to 0.6 GPU-hours, computed as 4 x 16 x 22 to 35.1 s.
  Ruled 17:50 and decision 17: the sweep runs after a pilot at the point; a small reference pilot
  (connectome plus the seed-0 instances) and the sweep on it in sprint 27.
- **Seed-sweep cost.** 36 deterministic arms take 3.5 to 5.6 h, not about 1 h. About 1 h fits only the
  connectome's 9 seeds (0.9 to 1.4 h) or the compiled step (about 1.6 h for 36 arms, but compiled runs do
  not repeat bit for bit).
- **Stand-in lists in results** (fixed in review): `run_openloop_pilot.py` (`stand_ins(cfg)`) and
  `gpu_step_shape_spread.py` (`stand_ins(pcfg, g_fe)`) now take the drive, gain and g_fe entries from the
  config (the spread's g_fe from its reference pilot's results); a one-point g_fe grid is named as fixed,
  and the "calibrated on the first episode" entry is dropped for it. At the old point (2 Hz, g_fe 0.05 or
  a 30 Hz target) the lists equal the old ones, so earlier results reproduce. Both scripts' figure titles
  now say "every number a smoke until the registration note is filed". Still open: the gates figure footer
  says the operating point is a placeholder, and `run_leak_checks.py` writes `pilot.STAND_INS` (the
  2 Hz list) into its results whatever pilot it reads. Each config holds the true values, hashed in the
  manifests.
