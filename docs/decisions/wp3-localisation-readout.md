# WP3 record: the localisation readout and the parallel labeller (sprint 30b, 2026-10-15)

Status: done 2026-10-15 (CPU only, nothing rendered, nothing on the GPU). **A smoke, not a result.**
Nothing here is registered, and every number stays a smoke until the registration note is filed. This record
implements the remaining code item of PI decision 24: "A localisation readout (Antonelo's task: where am I,
from the DN state history) runs beside it as a cheap open-loop diagnostic against N5 and N6". It also implements
item C of docs/decisions/pragmatic-picture-2026-10-13.md. **The localisation readout is a diagnostic beside
H1. It is never a gate and decides nothing.** Decision 37 holds; decision 39's wait ended with decisions 40 to 42. The teacher's rules, the people rule
and `labels.PARAMS` are untouched (label hash prefix b410a5331f6a5881, rule version 2), and everything ran on
the CPU.

## What changed

| Path | Lines (before, after) | What |
|---|---|---|
| `flybrain/readout/localisation.py` | new, 83 | `LAGS`, `kept`, `window`, `pose_target`, `room_key`, `room_accuracy`, `scores`: the readout, on `ridge.nested_cv` unchanged |
| `scripts/run_localisation.py` | new, 179 (184 before the quality pass) | runs the readout on an open-loop pilot's stored states, every instance plus N6, and writes `data/derived/localisation/<hash>/results.yaml` |
| `tests/unit/test_readout_localisation.py` | new, 166 | seven tests on synthetic states and one on a synthetic pilot directory |
| `flybrain/teacher/run_labels.py` | 172, 198 | `find` is split out of `stored`; new `stored_all`, a process pool over (episode, seed) pairs; `pilot` and `main` call it |
| `sim/tasks/dagger.py` | 211, 213 | `learner_round` checks every episode of the round first, then labels them all through `stored_all` |
| `scripts/run_openloop_pilot.py` | 731, 733 | `teacher_labels` labels every (episode, seed) pair through `stored_all` |
| `tests/unit/test_teacher_parallel.py` | new, 51 | serial against a pool of three workers on three synthetic episodes, compared array by array |

## The localisation readout: the definition proposed to the PI

The reference is Antonelo, Schrauwen and Stroobandt 2008 (Neural Networks 21). In that paper a readout
trained on a reservoir's state predicts where a small robot is (its location, read as room and position)
from the sensor history. The reservoir is worth having when it beats the raw sensors, because that gain is
memory. Our version asks decision 24's question: **does the connectome's DN state hold more of where the
robot is than the states of N5 and N6 on the same streams?** Every item marked [design] below is a choice
made here and offered to the PI. None is in the frozen plan.

- **Target, position [design].** The route progress s in metres is read from the episode's logged
  `progress` stream. The runner's `route.Carrot` produces it: the path point nearest the base, searched
  forward only, so s never decreases. The second target is the fraction s / L, where L is the length of
  the logged `route` polyline. Both are regression targets scored by held-out R².
- **Target, room [design].** The room is the logged floor plan (`floor_rects`, `floor_bounds`, hashed), taken
  as a class. The readout is a one-hot ridge with the same nested CV, and the predicted room is the argmax.
  It is scored by held-out accuracy against the majority share (the share of samples in the most frequent
  room). Only rooms whose episodes fall in two or more outer folds are scored, because a room that sits in
  one outer fold never appears in training when that fold is held out. That excludes every room of one
  episode, and also a room of several episodes whose block ranks all differ by a multiple of five (the
  folds are dealt round-robin, `ridge.block_folds`). Dropping a room re-deals the folds over the rest, so
  the check repeats until it holds. When fewer than two such rooms remain, the room is not scored.
  - **On T1 batches** each episode is its own room draw (decision 25: a layout per episode seed). The room
    is therefore not scored there unless a batch repeats layouts, and the target is s and s / L.
  - **On the loop-room pilots** there is one room, the loop room. Its floor plan comes in four sizes in the
    batch these pilots replay: three held by 4 to 6 episodes each, one held by a single episode. So the
    target there is s and s / L. The "room" score reads which of three sizes the robot is in. That is
    geometry the current view already shows, not memory of the route, so it is reported but carries no
    weight.
- **Input [design].** The input is the nominal row (row 0) of the pilot's stored DN features. These are the
  filtered rates the H1 readout uses, standardised on the training folds with the 1 Hz SD floor
  (`ridge.fit`). N6 is the pilot's N6 state: the filtered VPN currents under the seeded projection to N_DN
  dimensions (`ladder/n6.features`, seed 0).
  - **Window:** the state at lags 0, 25, 50 and 100 frames (now, 0.5 s, 1 s and 2 s ago), side by side,
    which gives 4 N_DN features.
  - **No-memory baseline:** the current state alone.
  - Both are scored on the same steps: those at least 100 frames into their episode, so the first 2 s of
    every episode are dropped from both.
- **Model.** The model is `flybrain/readout/ridge.nested_cv`, unchanged: 17 lambdas from 10^-4 to 10^4,
  five outer and four inner folds by scene block (one episode each), and ties go to the larger lambda. One
  lambda per outer fold serves both position outputs, as it serves v_x and omega in H1.
- **Clock control [design].** Elapsed time (t, t², t³) goes through the same nested CV on the same steps.
  It shows how much of s is time alone: a robot that drives its route at a steady pace makes s nearly a
  function of t. Any state that drifts slowly from the episode's start then "localises" by keeping time.
  This is the main confound of a progress target, and Antonelo's looping robot did not have it.
- **Report.** The report gives every instance, the per-rung median, and the window beside the no-memory
  baseline, so that the memory question reads off as window minus now. The script prints "a diagnostic
  beside H1, never a gate" at the head of its table, and the results file carries the same status.
- **The size of the window readout.** It has 4 N_DN + 1 weights per output, not the H1 budget of 2(N_DN + 1)
  over both outputs. The diagnostic compares substrates at the same width, so this does not bias the
  comparison. It does make the window prone to overfitting on 16 episodes (see the smoke).

## Tests (synthetic, deterministic)

`tests/unit/test_readout_localisation.py`: 8 episodes of 220 frames, three rooms.

1. A state that encodes position: R² of s above 0.95 for the window and for the current state, and room
   accuracy above 0.95.
2. A state of noise: R² of s between -0.2 and 0.05, and room accuracy at most the majority share plus 0.1.
3. The window matters: x(t) holds the target 25 frames ahead, so only x(t - 25) holds the target at t. The
   window gives R² above 0.9 and the current state alone gives R² below 0.05.
4. No leak across episodes:
   - windowed rows never draw from another episode;
   - every episode sits in one outer fold;
   - a state that only names its episode cannot predict an episode-level target held out by episode
     (R² < 0.05; folds that split episodes would give about 1);
   - a block that is not contiguous is refused.
5. A room held by one episode is left out, and no room score is given when fewer than two rooms remain.
   A room of two episodes at block ranks 0 and 5 (one outer fold) is left out too: with the room one-hot in
   x, the two other rooms then score accuracy 1.0 (the old count by episodes gave 0.667).
6. Two runs give equal results.
7. The script on a synthetic pilot directory with the file contract. The directory holds `run_card.yaml`,
   `manifest.yaml` with the outputs' SHA-256, `states/<name>/<episode>.npz`, `states_n6/N6-s0/` (each
   `features` (rows, T, n_dn) float32, row 0 nominal) and episodes with the five streams read. The test
   checks that:
   - substrates are read in order, with an instance of shorter replay reading its five blocks;
   - row 0 is taken;
   - the per-rung median is computed;
   - the results file is written once and a second run is refused;
   - a state file whose SHA-256 differs from the pilot's manifest is refused.

## Smoke on stored data (pipeline check only; loop room, stale labels, not the diagnostic)

**Everything in this section is a pipeline smoke on the loop room, which decision 26 sets aside as a task. It
is not the localisation diagnostic, and every number is a smoke until the registration note is filed.**

Pilot `data/derived/openloop_pilot/96de8aa9cbfbd787`:

- It is the most recent pilot: `pilot_k5_ego.yaml`, 16 loop-room episodes of batch 20261009T083448Z, 30 s
  each.
- It holds core states for the connectome and five instances each of N5, N1 and N3c, N_DN = 1,316.
- Its labels are stale under the current teacher hash. That does not touch a pose target read from the
  logged streams.
- It has no `states_n6/`, so N6-s0 was computed in memory from the pilot's nominal front-end cache
  (`frontend_cache/68d9cf1e77830221/<episode>/nominal`, hash-checked), as the pilot writes it now. The
  smoke ran before the fix pass, with N6 kept in float64; the script now rounds it through float32 like the
  pilot's `states_n6/` files, and the recheck in "Fix pass" below gives the same N6 numbers.
  Nothing was written into the pilot directory.

Run: `scripts/polite_run.sh -c 6 -m 32G -g none -t loc-smoke-30b -- env CUDA_VISIBLE_DEVICES= uv run --frozen
--extra frontend python -I scripts/run_localisation.py data/derived/openloop_pilot/96de8aa9cbfbd787`. It ran
from 11:29 to 12:39 (70 min, about 4 min per substrate) and exited 0. The output is
`data/derived/localisation/769f6a3246278ce1/results.yaml` (42 kB).

### Per rung median (loop-room pipeline smoke, not the diagnostic; every number a smoke)

Room accuracy is over three floor-plan sizes held by 15 episodes; the majority share is 0.400.

| Substrate (K) | R² s, window | R² s, now | R² s/L, window | R² s/L, now | room acc., window | room acc., now |
|---|---|---|---|---|---|---|
| connectome (1) | 0.208 | 0.095 | 0.248 | 0.117 | 0.313 | 0.289 |
| N5 (5) | -0.080 | -0.024 | -0.041 | -0.002 | 0.299 | 0.283 |
| N1 (5) | -0.010 | 0.020 | 0.023 | 0.037 | 0.302 | 0.280 |
| N3c (5) | 0.138 | 0.068 | 0.178 | 0.093 | 0.313 | 0.289 |
| N6-s0 (1) | 0.622 | 0.494 | 0.771 | 0.619 | 0.454 | 0.434 |
| clock (t, t², t³) | 0.928 | | 0.996 | | | |

### Per instance (loop-room pipeline smoke, not the diagnostic; every number a smoke)

| Instance | R² s, window | R² s, now | R² s/L, window | R² s/L, now | room, window | room, now |
|---|---|---|---|---|---|---|
| connectome | 0.208 | 0.095 | 0.248 | 0.117 | 0.313 | 0.289 |
| N5-1c555d | -0.080 | -0.025 | -0.041 | -0.002 | 0.299 | 0.280 |
| N5-46984d | -0.087 | -0.024 | -0.062 | -0.008 | 0.295 | 0.283 |
| N5-695045 | -0.087 | -0.029 | -0.065 | -0.012 | 0.295 | 0.281 |
| N5-a9f549 | -0.038 | 0.011 | 0.018 | 0.043 | 0.302 | 0.293 |
| N5-bc57d5 | -0.071 | 0.006 | -0.036 | 0.024 | 0.316 | 0.301 |
| N1-8b236d | -0.061 | -0.015 | -0.024 | 0.007 | 0.302 | 0.280 |
| N1-95ca00 | 0.061 | 0.039 | 0.104 | 0.064 | 0.303 | 0.281 |
| N1-af82dc | -0.071 | -0.012 | -0.047 | 0.000 | 0.277 | 0.268 |
| N1-c11471 | -0.010 | 0.020 | 0.023 | 0.037 | 0.302 | 0.289 |
| N1-e9af50 | 0.018 | 0.026 | 0.050 | 0.041 | 0.292 | 0.278 |
| N3c-02df61 | 0.120 | 0.053 | 0.165 | 0.078 | 0.304 | 0.286 |
| N3c-3dc1cb | 0.159 | 0.096 | 0.205 | 0.123 | 0.313 | 0.287 |
| N3c-6b2b2c | 0.128 | 0.068 | 0.177 | 0.097 | 0.313 | 0.289 |
| N3c-8a1dad | 0.153 | 0.077 | 0.178 | 0.093 | 0.322 | 0.298 |
| N3c-f8fe9c | 0.138 | 0.066 | 0.189 | 0.092 | 0.322 | 0.295 |
| N6-s0 | 0.622 | 0.494 | 0.771 | 0.619 | 0.454 | 0.434 |

### What the smoke shows about the pipeline (loop-room pipeline smoke, not the diagnostic)

The pipeline reads every substrate, applies the window and the baseline on the same steps, and writes and
prints the table. The numbers themselves are not a reading of decision 24:

- **The clock dominates.** Elapsed time alone gives R² 0.93 for s and 1.00 for s / L. In the loop room the
  robot drives every route at a near-constant pace, so progress here is mostly time. No substrate comes
  near the clock. The diagnostic needs T1 streams, where people, stalls and back-offs break the link
  between s and t.
- **N6 reads far more than any core.** N6 reaches R² 0.62 for s with the window, against 0.21 for the
  connectome and -0.08 for the N5 median. N6 is the filtered front-end input under a projection; the
  cores run at this pilot's stand-in operating point, where the nominal H1 I was below zero for every core
  instance (-0.04 to -0.08; N6 0.12).
- **The window adds 0.07 to 0.13 in R² of s for the connectome, the N3c median and N6, and costs N5 and N1 a little.** With
  4 x 1,316 features over 16 episodes, the window overfits where the state holds little. It also cannot
  separate memory from a slow drift that keeps time.
- **Room accuracy is below the majority share** (0.27 to 0.32 per instance, medians 0.28 to 0.31, against 0.40) for every core, and above it
  only for N6 (0.45). With three size classes and 15 episodes under episode folds this score has no power.

## The parallel labeller

`run_labels.stored_all(jobs, workers=None)` takes a list of (episode, seed) pairs and returns their label
directories in the same order:

- It looks each pair up under OUT first (`find`, the old body of `stored`), in the parent process. No worker
  ever reads a manifest another worker is writing.
- It labels each missing pair once (a pair listed twice is labelled once, under any spelling of the path:
  the pairs are keyed on the resolved path) with `labels.write(episode, OUT,
  seed)`. The labelling runs in a `ProcessPoolExecutor` with the spawn start method (fork is not used).
- `workers` defaults to `OMP_NUM_THREADS`, the core cap that `scripts/polite_run.sh -c N` exports, and else
  to 1. With one worker, or one missing pair, it labels in process with no pool.
- The output is the serial path's, bit for bit. `labels.label` depends only on the streams and the seed:
  step k's noise is drawn from (seed, k). Each directory is named by the hash of (episode, streams, seed,
  PARAMS), so the set of written files does not depend on order or on worker count.

`stored` stays as it was (find, else write). Three callers now label through the pool:

- `sim/tasks/dagger.learner_round`: every episode of the round is checked (bundle, round, arm, seen
  condition, listed twice) before any labelling starts.
- `run_labels.pilot`, the bundle's teacher round.
- `run_labels.main` and the open-loop pilot's `teacher_labels`.

Test `test_parallel_labels_equal_the_serial_ones`: three synthetic episodes (the teacher test room, with no
box, one box and two boxes), four jobs with one pair repeated under a second spelling (`ep1/../ep0`). The test labels them serially into one root
and with three workers into another, then checks that:

- the directory names are equal and in job order;
- every array in labels.npz is equal;
- the manifests are equal, the SHA-256 of labels.npz included, with `built_utc` set aside;
- a second call labels nothing;
- a fresh serial run calls `labels.write` once per episode (the two spellings as one).

**Timing** (scratch, six synthetic episodes in the teacher test room, polite_run -c 6):

| Episodes | Serial | 6 workers | Speed-up |
|---|---|---|---|
| 6 of 40 steps | 9.5 s | 3.3 s | 2.9x |
| 6 of 150 steps | 35.6 s | 8.0 s | 4.5x |

The 6 x 150 run works out to about 0.04 s per step for the two chains in this room. Pool start-up is about
1 to 2 s. A DAgger round of 20 T1 episodes per readout therefore runs in about a quarter of the serial wall
time on six cores (4.5x measured).

## What ran

- The new tests, then `tests/unit/test_readout_*.py`, `tests/unit/test_teacher*.py` and
  `sim/tests/test_dagger_core.py`: 71 passed.
- `ruff check` and `ruff format --check` on the seven touched files: clean.
- The full suite (polite_run -c 6 -m 32G -g none, CUDA_VISIBLE_DEVICES empty; tests/unit, tests/invariance,
  tests/golden, tests/benchmark, sim/tests): **904 passed, 7 skipped** (CUDA only) in 447 s, exit 0. That is
  896 plus the 8 new tests.
- `scripts/check_disclosure.py`: OK (denylist unset, so the term scan was skipped).
- `scripts/verify_hashes.py`: every manifest matches, exit 0.
- The smoke above: 70 min on six cores, exit 0.

Data written: `data/derived/localisation/769f6a3246278ce1/results.yaml` (42 kB). Nothing else under data/
was written, and nothing was deleted.

### Fix pass (after review, same day)

Three minors from the review, applied:

- `localisation.room_accuracy` counts a room by its distinct outer folds, not by its blocks (see the room
  target above); a new test covers a room whose two episodes share one fold.
- `run_localisation.n6_from_cache` rounds N6 through float32, so the in-memory N6 equals what a pilot's
  `states_n6/` file would give, bit for bit.
- `run_labels.stored_all` keys its pairs on the resolved path, so two spellings of one episode are one job;
  the parallel test now repeats a pair under a second spelling and counts the `labels.write` calls.

Recheck of the smoke (scratch, polite_run -c 6, 5 min, nothing written under data/): the 16-block room
classes are the same three under the fold rule (a room of 4 or more episodes always spans two of the five
folds), and N6-s0 recomputed through float32 differs from the stored results by at most 2.4e-7 in R², with
room accuracy unchanged. The smoke file `769f6a3246278ce1/results.yaml` therefore stands and was not rerun
(the spec hash would be the same, and the script never rewrites a results file). The stored file's
definition string ("rooms held by two or more blocks") and table footer ("room chance (majority share)") are
the pre-fix wording; its numbers are unchanged (the room classes are the same three). After the fix pass: full
suite **905 passed, 7 skipped** (CUDA only) in 367 s, exit 0; `ruff check` and `ruff format --check` clean on
the whole repo; `check_disclosure.py` OK; `verify_hashes.py` exit 0.

## Left alone, and why

- **The teacher, the people rule and `labels.PARAMS`**: frozen by decision 37 and untouched (hash prefix
  b410a5331f6a5881).
- **`states_n6/` in the stale pilots.** The smoke computes N6 from the pilot's cache in memory; writing into
  another run's output directory is not this sprint's to do. A T1 pilot run with the current
  `run_openloop_pilot.py` writes `states_n6/` itself, and the script reads it from there.
- **MLflow.** The localisation script writes one results file and prints the table. It logs no MLflow run,
  because a diagnostic with no gate needs no tracking beyond its file. This can be added if the PI wants
  the table beside the pilot's run.
- **BLAS threads in the label workers.** Each spawned worker inherits `OMP_NUM_THREADS`. The MPPI step is
  mostly element-wise work on small arrays, and the measured speed-up (4.5x on 6 workers) shows no harmful
  oversubscription, so no thread pinning was added.
- **Two runs labelling the same episode at once from separate processes** (two pilots started together)
  could still both write the same directory, as before. Within one call the pairs are deduplicated on the
  resolved path.
- **The `rung` field in each `per_substrate` entry of results.yaml.** No path reads it (the medians recompute
  the rung from the name); dropping it would change the results-file layout and the synthetic SHA-256. It
  goes at the next layout change.
- **`baselines/il_gru/run.py`** still labels serially through `run_labels.stored`, one episode at a time.
  It is outside this sprint's diff; moving it to `stored_all` is a later quality pass.
- **The four-kernel N6 variant and the reference substrates (ESN, NG-RC)**: decision 24 asks for N5 and N6.
- **Stale directories, left in place:**
  - the loop-room open-loop pilots `data/derived/openloop_pilot/{4d90dae746794547, 5a875502d72c72ad,
    820e04cfee7f207d, 96de8aa9cbfbd787}`;
  - the loop-room twin batch `data/derived/twin_batches/20261009T083448Z`;
  - `fcc45f8d1ec152b8`, named as a working directory of this session, does not exist under
    `data/derived/openloop_pilot/`.

## Open questions for the PI

1. **The position target.** Is route progress s (and s / L) the "where" decision 24 means? Antonelo's
   targets were discrete places. An alternative is route segments as classes (for example quintiles of s),
   scored by accuracy. A map-frame target (x, y) is another option, but it differs per room and does not
   pool across T1 rooms.
2. **The window.** Lags of 0, 0.5, 1 and 2 s give 4 N_DN features. Would the PI rather have longer lags
   (5 to 10 s, closer to a route's duration) or fewer, given that the window overfits on 16 episodes?
3. **The room class on T1.** Every T1 episode is its own layout, so under episode folds the room cannot be
   scored. Should a T1 diagnostic batch repeat layouts (two or more episodes per layout, with different
   people and starts), or should the room target be dropped?
4. **The clock.** Should the diagnostic read as the substrate's gain over the clock, or should s be scored
   after regressing out t? As defined now, both are reported and neither is subtracted.
5. **Which pilot is the diagnostic.** The proposal is the first T1 open-loop pilot now that the data drive
   is in (decisions 41 and 42: the pilot's states land on the drive; the batch waits for 20 GB free on GPU 0),
   with its `states_n6/`. These loop-room numbers stay a pipeline smoke.
