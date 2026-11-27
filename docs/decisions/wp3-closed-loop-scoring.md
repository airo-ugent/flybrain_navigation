# WP3 record: closed-loop outcome scoring and the directional criterion (sprint 10, task 2)

Status: done 2026-10-10; rescored after the review on the rerun of the closed loop (readout labels y -
u_goal of the law), with the review's changes to the criterion output and the split-half rule. **A smoke, not a result**: one episode per arm, condition and room (two rooms), K = 1
per rung, the readout and goal law of the first closed loop (docs/decisions/wp3-closed-loop-first.md) and
every stand-in listed there. Authorities: docs/04 1.2 (reliability rule), 1.8 (metrics), E3 (closed-loop
criterion, closed-loop floor), E7; docs/06 section 6 (`directional.py`).

## What exists

| Path | What |
|---|---|
| `flybrain/metrics/navigation.py` | per-episode metrics from an episode directory (`load`, `score`): pSPL, pSPL to the first failure, collisions, protective and warning events (onsets) and per km, progress, time to goal and success, minimum static and people clearance, people 5th percentile and share below 0.5 m, the readout's share per output |
| `analysis/directional.py` (additive) | `statistic` (mean pSPL over the H1 conditions), `criterion` (per rung: K, 80th percentile, `above_p80`, `holds` only at K >= 49 and None below, descriptive below K = 49), `split_half_noise_sd` (one value per instance per half; raises on a shape mismatch), `episode_count` (30 planned, raised until the noise SD is below 25% of max(null SD, Delta), cap 90), `beats_goal` (the D2 closed-loop floor) |
| `scripts/score_closed_loop.py` | scores run directories, applies the criterion, writes the table, figure and MLflow run; arms and conditions from the episode manifests ("connectome" required, "goal" = u_goal alone, every other arm one rung's instance, every condition but nominal an H1 condition) |
| `tests/unit/test_navigation.py` | 9 tests with known answers (synthetic straight and out-and-back routes; planted events, contact and failure; criterion at K = 49 and K = 1; split-half noise on 20,000 draws and the shape check; episode count and cap; floor) |

## Definitions (design, for review)

1. **Global path** = the route the carrot follows (`sim/scenes/route.py`, grid-planner stand-in); pi =
   progress / route length (at most 1), l_pi = progress, p = executed odometry path length.
2. **Failure rule.** docs/04 1.8 ends an episode at a contact or protective event; the stand-in field set
   marks the failure time only. Both are reported: `pspl` over the whole episode (the statistic) and
   `pspl_to_failure` (progress and path up to the first contact or protective step).
3. **Events** are onsets of the boolean stream (a True first step counts once); per km of executed path.
4. **Success and time to goal**: within 0.5 m of the route's end (docs/04 1.8) with progress past half the
   route (the people route starts 0.26 m from its goal), and no contact or protective event.
5. **Reliability rule.** Per instance, the paired connectome-minus-instance difference on two disjoint,
   equal halves of the episodes, a and b; noise SD of the whole set = RMS(a - b) / 2; noise scales as
   1/sqrt(episodes). The script splits the rooms into two disjoint halves (alternate rooms; an odd count
   raises) and takes each instance's mean difference per half. In the smoke each half is one room (not
   exchangeable episodes), K = 1 (null SD set to 0) and Delta = 0.05 is **illustrative only** (the D2
   pilot fixes Delta). The proper form (several episodes per room, K instances) needs the D2 pilot.
6. No nominal adjustment (step 3 of E3) is applied: it needs a rung of instances.
7. `readout_share` lives here only; `sim/tasks/controller.py` imports it.
8. Below K = 49 `holds` is None (MLflow logs no `holds` metric then); `above_p80` carries the comparison.

## Run (rescore of the rerun)

`scripts/polite_run.sh -c 6 -m 48G -- uv run --frozen --extra frontend python -I scripts/score_closed_loop.py
data/derived/closed_loop/20261010T015917Z data/derived/closed_loop/20261010T022023Z`: exit 0, 12 episodes,
every streams.npz hash and every progress and path length match the episode manifests. Output
`data/derived/closed_loop_scores/d0803a34ede7f01f/` (episodes.csv, results.yaml, manifest.yaml with the
streams hashes and git state), figures `data/figures/E3_closedloop/scores-d0803a34ede7f01f/outcomes{,.dark}.{png,svg}`,
MLflow E3-closedloop run 0dfbd214bdb84e059ef90b0efe52f9e1. The first scoring (first closed-loop run, the
earlier script) is `closed_loop_scores/9baedac3e7de53f4/`, MLflow 749ce3432fa743caae5e556e5f182470, left
in place.

| Room | Arm | Condition | pSPL | pSPL to failure | Collisions / km | Protective / km | Min clearance static / people (m) | Readout share omega |
|---|---|---|---|---|---|---|---|---|
| people | connectome | nominal | 0.346 | 0.128 | 0 | 623 | 0.204 / 0.163 | 0.522 |
| people | connectome | T4.1 | 0.341 | 0.110 | 0 | 413 | 0.236 / 0.123 | 0.508 |
| people | N1 | nominal | 0.319 | 0.129 | 0 | 393 | 0.216 / 0.098 | 0.507 |
| people | N1 | T4.1 | 0.309 | 0.131 | 0 | 572 | 0.263 / 0.079 | 0.499 |
| people | goal | nominal | 0.379 | 0.137 | 208 | 208 | 0.000 / 0.192 | 0 |
| people | goal | T4.1 | 0.379 | 0.137 | 208 | 208 | 0.000 / 0.192 | 0 |
| batch e00 | connectome | nominal | 0.536 | 0.561 | 0 | 992 | 0.635 / 0.480 | 0.422 |
| batch e00 | connectome | T4.1 | 0.537 | 0.264 | 0 | 1,529 | 0.635 / 0.434 | 0.428 |
| batch e00 | N1 | nominal | 0.537 | 0.561 | 0 | 1,632 | 0.635 / 0.470 | 0.433 |
| batch e00 | N1 | T4.1 | 0.565 | 0.259 | 0 | 1,079 | 0.635 / 0.433 | 0.483 |
| batch e00 | goal | nominal | 0.533 | 0.603 | 0 | 784 | 0.626 / 0.449 | 0 |
| batch e00 | goal | T4.1 | 0.533 | 0.603 | 0 | 784 | 0.626 / 0.449 | 0 |

No episode arrives; no success. Per km figures are over 4.8 to 6.4 m of path, so one event is about 200/km.

Criterion (descriptive, K = 1; `holds` null, `above_p80` true): statistic (mean T4.1 pSPL over both rooms)
connectome 0.439, N1 0.437, goal alone 0.456 (first scoring: 0.438, 0.434, 0.456); the connectome is above
N1's single value (meaningless at K = 1); type-level rung not run. Drop from nominal: connectome 0.002, N1
-0.009 (T4.1 above nominal), goal 6e-8. Floor: N1 does not beat u_goal alone in median pSPL (nominal or
T4.1), so under the D2 rule closed loop would be estimation. Reliability: paired connectome-minus-N1
differences -0.027 (batch) and +0.032 (people), noise SD 0.030 (first scoring 0.0089); at the illustrative
Delta 0.05 the count stays at the planned 30.

## Open for the PI

- Which pSPL is the statistic while the stand-in field set holds (whole episode or up to the first failure);
  with the placeholder 3 m field, failures start at 4 to 13 s and dominate `pspl_to_failure`.
- The global path for pSPL: the route as now, or a planner's shortest path per episode.
- Delta (D2) and the null SD for the episode count; the H1 condition set beyond T4.1.
