# WP2: the sixteen-room T1 timing batch, scored against the rehearsal (2026-10-16)

Status: **a smoke under the current rules, not a result.** Nothing here is registered; every number is a
smoke until the registration note is filed. The bar, the people rule, the teacher's costs and the field set
are [design]. Scoring ran on the CPU in the project environment (no GPU).

Why: decisions 26, 41 and 42 asked for a sixteen-room T1 batch to time the twin; decision 37 said "the first
twin batch shows the gap between the rehearsal and the twin". This record reads both out of the batch.

## The batch

- `data/derived/twin_batches/20261016T083157Z` (on the drive through the symlink), host mammoet, GPU 0.
- Training seeds 1,000,000 to 1,000,015 (`--split train --first 0`), 90 s, condition nominal, 16 environments.
- The MPPI teacher drives every room; DART noise (sd 0.08 m/s, 0.4 rad/s) on the odd env ids, so 8 clean
  and 8 noised.
- Label parameters `rule_version` 2, hash prefix b410a5331f6a5881 (sprint 29e, the current people rule).
- Provenance: git_sha afefd312, `git_dirty: true` (the tree was dirty at launch).
- Ended at 13:20 with **status 1**: two GPU checks failed (below). Every scene check passed
  (scan matches the scene model, both scans non-empty, images not constant, rooms look different, the end
  rule, the speed cap 0.396 m/s, cameras follow the base, base on the floor).
- The ego re-render (`20261016T112003Z`) was still running in tmux `t1timing` when this was written; it is
  not scored here.

## Per episode

From `scripts/teacher_quality_bar.py` (summary) and the streams (path length from `odom_pose`; people
clearance over the steps with a person within 5 m; protective events are onsets of `l0_protective`, the
placeholder field). Draw: family/shape, clutter count c, people count p.

| env | Seed | Draw | Noise | Ended by | End (s) | Path (m) | Route progress / length (m) | People p5 (m) | People min (m) | Static min (m) | Protective events | Steps in protective field |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e00 | 1000000 | corridor/L c10 p2 | clean | time | 90.0 | 20.2 | 6.0 / 19.6 | 0.61 | 0.60 | 0.168 | 3 | 98% |
| e01 | 1000001 | laboratory/island c29 p4 | DART | time | 90.0 | 22.1 | 11.2 / 13.1 | 0.92 | 0.75 | 0.129 | 10 | 77% |
| e02 | 1000002 | corridor/U c11 p6 | clean | time | 90.0 | 14.0 | 1.8 / 16.7 | 0.52 | 0.37 | 0.154 | 1 | 100% |
| e03 | 1000003 | office/U c10 p0 | DART | arrival | 53.6 | 18.2 | 18.0 / 18.5 | - | - | 0.159 | 14 | 41% |
| e04 | 1000004 | laboratory/island c21 p6 | clean | time | 90.0 | 20.5 | 9.6 / 17.8 | 0.73 | 0.40 | 0.072 | 11 | 91% |
| e05 | 1000005 | corridor/U c16 p2 | DART | **contact (person)** | 24.2 | 6.7 | 6.1 / 21.2 | 0.03 | 0.00 | 0.093 | 4 | 83% |
| e06 | 1000006 | home/corridor_room c21 p1 | clean | time | 90.0 | 18.9 | 10.8 / 14.7 | 1.17 | 0.81 | 0.129 | 6 | 90% |
| e07 | 1000007 | home/corridor_room c20 p3 | DART | arrival | 48.4 | 15.7 | 14.4 / 14.9 | 0.40 | 0.16 | 0.075 | 15 | 60% |
| e08 | 1000008 | home/box c16 p6 | clean | arrival | 44.2 | 14.7 | 13.8 / 14.3 | 0.80 | 0.65 | 0.210 | 10 | 39% |
| e09 | 1000009 | corridor/U c13 p0 | DART | arrival | 71.1 | 24.2 | 23.8 / 24.3 | - | - | 0.148 | 21 | 46% |
| e10 | 1000010 | home/L c15 p1 | clean | time | 90.0 | 18.7 | 10.0 / 12.3 | 0.72 | 0.65 | 0.046 | 2 | 88% |
| e11 | 1000011 | corridor/U c19 p2 | DART | arrival | 55.7 | 17.1 | 16.2 / 16.7 | 0.59 | 0.39 | 0.114 | 7 | 49% |
| e12 | 1000012 | corridor/U c17 p5 | clean | time | 90.0 | 17.9 | 5.7 / 20.6 | 0.89 | 0.67 | 0.062 | 4 | 100% |
| e13 | 1000013 | corridor/U c10 p4 | DART | time | 90.0 | 15.2 | 5.1 / 11.4 | 0.59 | 0.50 | 0.056 | 5 | 98% |
| e14 | 1000014 | laboratory/box c26 p5 | clean | arrival | 56.5 | 17.8 | 11.2 / 11.7 | 0.77 | 0.42 | 0.212 | 11 | 55% |
| e15 | 1000015 | home/corridor_room c25 p6 | DART | time | 90.0 | 17.3 | 7.0 / 10.8 | 0.56 | 0.43 | 0.083 | 2 | 97% |

Arrival is the first step within 0.5 m of the goal, which the base reaches about 0.5 m short of the route's
end (hence progress 0.4 to 0.6 m under the route length in the arrivals).

## The bar (docs/04 1.5, [design]: success at least 95%, no collision, p5 at least 0.5 m)

| | Episodes | Success | Collisions | Timeouts | People p5 (m) | People min (m) | Steps with a person within 5 m | Protective events |
|---|---|---|---|---|---|---|---|---|
| **Clean (the bar)** | 8 | **0.25** (2 of 8) — fails | 0 — holds | 6 | **0.60** — holds | 0.37 | 29,650 | 48 |
| DART-noised (beside it) | 8 | 0.50 (4 of 8) | 1 (person) | 3 | 0.56 | 0.00 | 18,663 | 78 |

The clean p5 pools every step to 90 s; in the six timeouts most of those are the base hovering in place
after the rehearsal's stall cut would have ended it (below), so it is not the rehearsal's p5 (0.63 m, to
the cut) on the same footing.

## The rooms figure and movie

- `data/figures/wp2-twin/20261016T083157Z/rooms.png` and `.svg` (and `rooms.dark.png`, `.svg`).
- `data/animations/WP2-twin/20261016T083157Z/tiles.mp4` (the four fisheyes of e00 to e03, 257 MB; 3.2 min
  on the CPU).
- MLflow run `b1d7b321497e4c34aebb4d322a8e7dbb` (WP2-twin; 152 metrics, 4 figures and the movie). The
  logger exits 1 because the batch's status is 1.

What the driven paths show in the failed rooms (from the figure):
- **e00 corridor/L:** follows the route down the right-hand corridor and stops a third of the way, its end
  footprint on a person's (pink) path, with a short tangle where it hovered.
- **e01 laboratory/island (DART):** the most wandering path: loops to the left of the island in the
  people's (pink) crossing area, then on to within about 2 m of the goal.
- **e02 corridor/U:** tight curls in the top-left corner, 1.8 m along the route, beside a (green) person's
  path; it never leaves the corner.
- **e04 laboratory/island:** goes round the island on the right, off the route by up to about a metre in
  one excursion, and ends halfway along the top side.
- **e05 corridor/U (DART):** a straight drive up the left corridor; ends in the contact before the first
  corner.
- **e06 home/corridor_room:** along the bottom corridor and up the diagonal; stops in the opening to the
  goal's room, where a person's (pink) path crosses.
- **e10 home/L:** along the top corridor; hovers at the corner before the turn down to the goal, on a
  (pink) person's path, in clutter.
- **e12 corridor/U:** a wavy path through the clutter of the bottom corridor, ending in its middle.
- **e13 corridor/U (DART):** along the top corridor; a dense scribble at its middle, beside a (purple)
  person's path.
- **e15 home/corridor_room (DART):** curls at the opening past the partition, with a (green) person's path
  across it.

In every timeout the end footprint sits on or beside a person's path or in a cluttered opening, and the
path ends in a scribble: the base kept moving in place. The protective field was on in 88 to 100% of the
steps of the clean timeouts.

## Room by room against the rehearsal

The rehearsal is `wp2-backing-off.md`, the committed run (`sprint29e/out_fix.jsonl`), the same sixteen
training draws. Two differences of rule are not differences of simulator:
- **The rehearsal ran every room clean.** The twin noised the odd rooms; there the comparison mixes the DART
  noise with the simulator.
- **The rehearsal cut a room at a stall** (net displacement under 0.5 m over 30 s); the twin has no such
  cut and runs a failing room to 90 s. The column "twin at the cut" applies the rehearsal's net cut to the
  twin's `odom_pose`.

| Seed | Draw | Twin | Twin end | Twin at the cut (s) | Twin progress (m) | Rehearsal end | Rehearsal progress (m) | Largest xy gap to the rehearsal's path (m) |
|---|---|---|---|---|---|---|---|---|
| 1000000 | corridor/L p2 | clean | time 90.0 | 48.5 | 6.0 | stall 46.6 | 6.0 | 0.34 |
| 1000001 | laboratory/island p4 | DART | time 90.0 | 72.0 | 11.2 | stall 73.0 | 6.9 | 1.65 |
| 1000002 | corridor/U p6 | clean | time 90.0 | 32.2 | 1.8 | stall 31.6 | 1.8 | 0.05 |
| 1000003 | office/U p0 | DART | arrival 53.6 | - | 18.0 | arrival 51.7 | 18.0 | 0.66 |
| 1000004 | laboratory/island p6 | clean | time 90.0 | - (not cut) | 9.6 | time 90.0 | 9.6 | 1.84 (back to 0.06 at the end) |
| 1000005 | corridor/U p2 | DART | **contact 24.2** | - | 6.1 | arrival 80.9 | 20.7 | 0.63 |
| 1000006 | home/corridor_room p1 | clean | time 90.0 | 68.9 | 10.8 | stall 68.9 | 10.8 | 0.05 |
| 1000007 | home/corridor_room p3 | DART | **arrival 48.4** | - | 14.4 | stall 64.3 | 8.4 | 6.07 |
| 1000008 | home/box p6 | clean | arrival 44.2 | - | 13.8 | arrival 44.3 | 13.8 | 0.14 |
| 1000009 | corridor/U p0 | DART | arrival 71.1 | - | 23.8 | arrival 68.5 | 23.8 | 0.89 |
| 1000010 | home/L p1 | clean | time 90.0 | 53.8 | 10.0 | stall 53.8 | 9.9 | 0.15 |
| 1000011 | corridor/U p2 | DART | arrival 55.7 | - | 16.2 | arrival 57.9 | 16.2 | 1.00 |
| 1000012 | corridor/U p5 | clean | time 90.0 | **75.1** | 5.7 | stall 50.0 | 3.6 | 3.73 (from 19 s) |
| 1000013 | corridor/U p4 | DART | time 90.0 | 46.8 | 5.1 | stall 49.6 | 5.0 | 0.69 |
| 1000014 | laboratory/box p5 | clean | arrival 56.5 | - | 11.2 | arrival 56.4 | 11.2 | 0.07 |
| 1000015 | home/corridor_room p6 | DART | time 90.0 | **53.7** | 7.0 | stall 43.5 | 5.1 | 2.90 |

(The gap is the twin's `odom_pose` against the rehearsal's 0.5 s trace, up to the rehearsal's end.)

- **Arrive in both (5):** 1000003, 1000008, 1000009, 1000011, 1000014.
- **Twin only (1):** 1000007, a DART room; the noise took it off the rehearsal's path by 13 s (6 m by the
  end) and through.
- **Rehearsal only (1):** 1000005, a DART room: the twin ended in a person contact at 24.2 s where the clean
  rehearsal arrived at 80.9 s.
- **Fail in both (9):** 1000000, 1000001, 1000002, 1000004, 1000006, 1000010, 1000012, 1000013, 1000015.
- **Totals:** 6 of 16 arrive in each (the twin 2 clean + 4 noised; the rehearsal 2 of the even rooms and 4
  of the odd).
- **End times differing by more than 10 s:** taken at face value, every failure but 1000004 (90 s against the
  rehearsal's stall time), which is the cut rule. On the same cut: 1000012 (clean, 75.1 against 50.0 s),
  1000015 (DART, 53.7 against 43.5 s), and the two changed outcomes 1000005 (24.2 against 80.9 s) and
  1000007 (48.4 against 64.3 s). Every shared arrival is within 3 s (the three noised ones 2 to 3 s; the
  two clean ones 0.1 s).
- **Contacts:** one, 1000005, **a person** (people clearance 0.000, static 0.160 m at the contact step).
  None static. The person (p1) stood still (speed 0) at the base's right, about 0.57 m centre to centre,
  for the last 3 s, the bumper clearance 0.01 to 0.04 m for the last 1.2 s, while the base drove past at
  0.30 to 0.36 m/s under the protective field. At the last step the teacher's own label turned right
  (y = 0.34 m/s, -0.84 rad/s) and the noised command saturated the turn (-1.0 rad/s), swinging the body into
  the person. The rehearsal of this room (clean) never came closer than 0.34 m.

### What the gap looks like

What the data support:
- **On the clean rooms the twin reproduces the rehearsal.** All eight end the same way; six of them stay
  within 0.34 m of the rehearsal's path up to its end (three within 0.07 m), with the same route progress
  (to 0.1 m) and the same stall time to within 1.9 s (three to within 0.6 s). The two arrivals end 0.1 s apart. The Isaac part (actuated steering and
  drive joints instead of ideal twist tracking, ray-cast scans instead of the 2D scan model, the rendered
  scene) shifts the paths by centimetres here: twist tracking error median 0.002 / 0.004 m/s and
  0.012 rad/s, p95 0.03 / 0.06 m/s and 0.14 rad/s; 99.9% of rays within 1 cm of the 2D scene model.
- **One clean room diverges:** 1000012 departs from 19 s (0.3 m at 20 s, 3.7 m by 50 s) in its five-person
  corridor and ends 2 m further along, still a failure. 1000004 makes a 1.8 m excursion near 52 s and
  rejoins. Whether these are the people's rule reacting to a few centimetres (the crowd steps against the
  base's pose) or the teacher's sampler is not separated by these data.
- **The odd rooms' differences are the DART noise as far as these data go.** The noised paths are 0.1 m off
  by 3 to 8 s in every odd room, while the clean ones are under 0.04 m at 10 s. The rehearsal never ran
  noise, so the noise and the simulator cannot be told apart in the odd rooms; the clean rooms say the
  simulator's share is small.
- **People behaviour:** the same rule in both; the one contact is with a standing person, under noise.
- **The protective fields:** the placeholder field is on in 88 to 100% of the steps of every clean timeout
  and 39 to 55% of the clean arrivals. It is counted, not acted on, in both.
- **Rendering:** the images play no part in the teacher's drive, so nothing here bears on the visual gap.
- **The failures are the rehearsal's failures.** The failure split (2 sealed, 6 clutter band, 4 open, on 12
  rehearsal failures of 24) is not recomputed on the twin; on the clean rooms, which end where the
  rehearsal ended, it carries over by the path match, not by a new test.

## Timing

`result.json` metrics, 4,500 control steps (the loop runs until the last room ends; one did run 90 s).
The per-part seconds overlap: `physics_s` holds the render step (`step(render=True)` at the last physics
substep), `render_s` is the camera read-back, and `people_s` holds the people's prim writes, which sit
inside the physics substeps too.

| Per control step (s) | Two-room smoke (20261013T111719Z) | Sixteen rooms (this batch) | Ratio | Share of the loop |
|---|---|---|---|---|
| **Loop** | 0.505 | **2.192** | 4.3 | 100% |
| Render (camera read) | 0.166 | **1.396** | 8.4 | 64% |
| Physics (with the render step) | 0.262 | 0.524 | 2.0 | 24% |
| Ray casting | 0.033 | 0.081 | 2.5 | 4% |
| People | 0.049 | 0.124 | 2.5 | 6% |
| Teacher (with people states, clearance, carrot) | 0.034 | 0.166 | 4.9 | 8% |

- **Loop 9,863 s (2.74 h); whole run `wall_s` 10,084 s (2.80 h)**, app start 8.4 s, scene build 7.5 s.
- 0.456 control steps/s, 7.3 environment steps/s, 29.2 camera frames/s, real-time factor 0.009 per env.
- Per environment-step 0.137 s against the smoke's 0.252 s: 16 rooms cost 4.3 times 2 rooms, not 8.
- **The camera read dominates and scales about linearly in the rooms** (×8.4 for ×8 rooms); physics,
  ray casting and the people about ×2 to ×2.5, the teacher (8 threads under 6 cores) ×4.9.
- **Against the prep's scenarios:** 2.19 s per step is above the middle one (1.5 to 1.8 s, 2 to 2.5 h) and
  well under the linear one (4.04 s, 5.2 h). The miss is the render: the middle scenario took render plus
  physics from the old rooms (0.69 to 0.87 s), and here they take 1.92 s.
- **The card was shared at 100% with another job throughout** (GPU 0's baseline before the run was already
  74,557 MiB), as in the smoke (99%). These times are a shared-card figure; a free card is unmeasured.

### What a three-batch night and the K = 19 rehearsal would cost at this rate

- **One batch:** 2.80 h whole run. **Three batches: about 8.4 h** of batch alone, back to back.
- **Their ego re-renders:** unmeasured at sixteen T1 rooms (this batch's is running now). With the prep's
  shared-card estimate (0.6 to 0.7 s per step, 50 to 55 min each), **three batches with ego renders come to
  about 11 h**, longer than a night from the evening. The smoke's linear ego figure (5.4 h each) would make
  it about 25 h. The ego record will settle this.
- **The K = 19 rehearsal's twin material:** 1,800 s of distinct replay per rung (decision 15; 60 blocks of
  30 s, the 17:50 ruling's three more batches). This batch holds 1,164 s of episode time (16 rooms to their
  ends), of which the timeouts' last tens of seconds are mostly the base hovering in place after
  the cut. If blocks are cut from T1 episodes as from the old 90 s rooms, three batches give about 3,500 s;
  at this rate that is the 8.4 h (11 h with ego) above. The K = 19 states themselves are GPU-h on the
  network side (up to about 34 GPU-h at 1,800 s on the deterministic step, `wp1-deterministic-step.md`), not
  at this rate.

### GPU memory and the failed checks

| Check | Value | Limit | Passed |
|---|---|---|---|
| `gpu_memory_under_24GB` | 14,143 MiB | 24,576 MiB | yes |
| `gpu_growth_under_12GB` | 14,143 MiB growth on GPU 0 | 12,288 MiB | **no** |
| `renderer_stays_on_one_gpu` | 4,918 MiB growth on GPU 1 | 512 MiB on other cards | **no** |

- nvidia-smi totals over 18,694 samples: GPU 0 baseline 74,557 MiB, peak 88,700 MiB; GPU 1 baseline
  79,498 MiB, peak 84,416 MiB. The smoke grew 6,758 MiB on GPU 0 and 36 MiB on GPU 1.
- **Cause:** both checks read whole-card totals, so another job's load counts (the result's own note). The
  run was pinned to GPU 0 (`CUDA_VISIBLE_DEVICES` 0, multi-GPU rendering disabled in the kit args), so the
  4.9 GB on GPU 1 is not the renderer's by construction; on GPU 0 the 14.1 GB mixes this run's growth with
  the other job's. Neither number measures this run alone; a per-process reading or a free card is needed
  before either check means anything at sixteen T1 rooms.

## Stale

- **The two-room smoke batch and its ego re-render** (`20261013T111719Z`, `20261013T115701Z`): old people
  rule and teacher (already stale after 29e). `scripts/pi_figures.py` (lines 894 to 905) still draws the
  dashboard figure from `20261013T111719Z` and needs repointing to this batch.
- Left in place, untouched: an empty directory `data/derived/twin_batches/20261015T175337Z` (2026-10-15
  19:53, no `batch.yaml`), from an earlier launch.

## Open questions for the PI

1. **The bar.** Clean success 2 of 8 against 95%; no collision and p5 0.60 m hold on the clean rooms. The
   twin confirms the rehearsal's failures room for room, so the teacher's failures are the teacher's, not the
   simulator's. Does the next twin batch wait for a teacher fix, or run as is for timing and material?
2. **A stall cut in the twin.** Five of the six clean timeouts hover in place from the cut (32 to 75 s) to
   90 s: 172 s, 27% of the clean episode time, with the protective field on. Should `t1_batch` end an episode at the rehearsal's net
   cut, both for the material's quality and to shorten the loop (it runs until the last room ends)?
3. **DART near standing people.** The one contact is a noised turn into a standing person at 1 to 4 cm
   clearance. Should the noise be gated (for example off inside the protective field), or is a contact in a
   noised room accepted as part of DART?
4. **The night's budget.** At 2.8 h per batch on a shared card, three batches with ego renders are about
   11 h. Run them across two nights, or wait for a free card and time it?
5. **The GPU checks.** Replace the nvidia-smi totals with this process's own memory (or accept status 1 on
   a shared card as known), so a status 1 means something again.
6. **How T1 episodes are cut into replay blocks** for the K = 19 rehearsal, given the arrivals end early
   and the timeouts hover.
