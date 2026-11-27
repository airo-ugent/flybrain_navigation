# WP3 record: the male-cns structure ladder at the registered count (K = 99; N5, N1, N3c)

Status: 2026-10-11, sprint 19; **done as a smoke** (two detached CPU sessions 2026-10-10 22:20:52 to
03:17:11 (`ladder-99-a`) and 03:29:57 (`ladder-99-b`), both exit 0; merged at 03:35 into the floor table
`ladder_floor/31e074741df015b7`, 298 rows, MLflow run 1add6c340acb420e9d31322a173cfdbc in WP1-ladder). **A smoke, not a gate decision and not a registration.** Follows
docs/decisions/wp1-regime-19.md (the 19-seed male-cns ladder, floor table `bdb15ae76df1d48e`) and
docs/decisions/wp3-flywire-ladder-19.md (the form). docs/04 E2 ("K = 99 per rung in open loop"), E1 item 3.

**Everything here is a smoke under stand-ins for open PI decisions**: ties_fixed, no synapse threshold,
histamine excitatory, N3c as the type-level rung with its change share beside it (it fails its own change
check at 19 and at 99 seeds), the male-cns source hash `3d0ea09d4995da0d…` (changes if the threshold or tie rule
changes, and with it every instance id). The drive, band, g_fe, units, front-end and closed-loop stand-ins
(Poisson 2 Hz at gain 0.06875 mV, band 0.5 to 5 Hz, g_fe 0.05, s = 1, units off, the GPU step with
rate-level parity, docs/decisions/wp3-closed-loop-k5.md) do not enter a graph-only ladder run. docs/04 E2
also asks for matching (section 1.3) and an echo-state check per instance; neither is part of this run.

## Method

| Item | Value |
|---|---|
| Code | `flybrain/ladder/run.py`: pilot `e2-99` (identity, N5, N1, N3c, ties_fixed, seeds 0 to 98, regenerates seed 0 of N5 against its frozen instance); `--rungs` and `--seeds` run a subset into its own floor table (the identity always runs, as the reference); `--merge` joins floor tables of one source and generator, refusing an instance whose rows differ. With neither option every registered pilot runs as before (unit test). Tests `tests/unit/test_ladder_run.py` |
| Reuse of seeds 0 to 18 | not regenerated: their rows come from the 19-seed table `bdb15ae76df1d48e` in the merge. Confirmed before launch (scratch script, 54 s, peak RSS 8.1 GB): `load_source("ties_fixed")` hashes to `3d0ea09d4995da0d…` as the table's source; `instance_id` reproduces all 58 ids of the table (0 mismatches); N5 seed 0 regenerates to `a9f549648f7e40d5`, `instance.write` confirms its edge content hash, changed share 2.94187 and edges changed 0.996986 equal the table's |
| Session a | `ladder-99-a`: `scripts/polite_run.sh -c 6 -m 32G -g none -t ladder-99-a -- uv run --frozen python -I -m flybrain.ladder.run e2-99 --rungs N5,N1 --seeds 19-98`; log `~/data/flybrain/logs/ladder-99-a.log`; 160 new instances |
| Session b | `ladder-99-b`: the same with `--rungs N3c --seeds 19-98`; log `~/data/flybrain/logs/ladder-99-b.log`; 80 new instances |
| Why two sessions | one process runs the rungs in sequence: 80 x (35 + 180 + 250) s is about 10.3 h at the 19-seed per-instance walls on a loaded machine, over the 6 h line; the subset options leave the registered pilots' outputs unchanged |
| Outputs | instances under `data/derived/ladder/<rung>/<id>/` (ladder/0.3); one floor table per session under `data/derived/ladder_floor/<id>/`; run cards and figures under `data/figures/WP1_ladder/wp3-ladder-e2-99-…/`; MLflow experiment "WP1-ladder" |
| Deviation | both sessions were launched as `uv run --frozen python -I ...` without `--extra frontend` (the workstation rule), as the earlier ladder records (wp3-flywire-ladder-19.md, wp1-regime-19.md); a graph-only run, the venv unchanged (log line 1 of both logs) |
| Merge (2026-10-11, 03:35) | `scripts/polite_run.sh -c 6 -m 32G -g none -- uv run --frozen --extra frontend python -I -m flybrain.ladder.run e2-99 --merge bdb15ae76df1d48e 3d58a28b4231168d 2d7044f2722b70d2` (19-seed table, session a, session b): floor table `31e074741df015b7` of 1 + 3 x 99 rows, run card and changed-share figure under `data/figures/WP1_ladder/wp3-ladder-e2-99-merged-20261011-0335/` |

## Disk projection (measured 2026-10-10, 22:00 to 22:20)

| Item | Value |
|---|---|
| `~/data/flybrain` now | 311 GB (`du -sh`) |
| One instance (seed 0, `du -sk`) | N5 128 MiB (`a9f549648f7e40d5`), N1 127 MiB (`8b236d4a81471fd0`), N3c 120 MiB (`8a1dad6be2ceefc7`); `data/derived/ladder` 18 GB in all |
| 80 new per rung | 80 x 375 MiB = about 29 GiB |
| Chain rerun (`closed-loop-k5-rule2`) | about 35 GB |
| Projected total | about 311 + 35 + 29 = 375 GB, under the board's 400 GB line (docs/status/progress.md, sprint 18 item 1), so all three rungs run at 99 |

## Cost

Expected, from the 19-seed male-cns walls (N5 about 35 s, N1 about 180 s, N3c about 250 s per instance on
a loaded machine): session a about 47 min of N5 and 4.0 h of N1 (end about 03:05), session b about 5.6 h
of N3c (end about 04:00), each plus about 1 min of source load, identity and the N5 seed-0 regeneration.
Measured on the first instances (load about 5 plus both sessions): source load 24 s, identity 30 s, N5
34 to 42 s (80 done 22:21:47 to 23:09:58), N1 183 to 188 s (seeds 19 to 21 by 23:19:15), N3c 228 to 235 s
(seeds 19 to 28 by 23:00:03). So session a ends about 23:10 + 80 x 186 s = 03:20, session b about
22:22 + 80 x 229 s = 03:27, each plus about 2 min (N5 seed-0 regeneration, floor table, figures, MLflow).
`~/data/flybrain` was 330 GB at 23:19 (80 N5 and 10 N3c written, the chain rerun going).

Measured (2026-10-11): session a wall 17,776 s (4.94 h, 22:20:52 to 03:17:11), session b 18,542 s
(5.15 h, to 03:29:57). Per instance, from the log lines (generate, validate and write, floor): N5 34 to
42 s (median 36, sum 2,894 s), N1 182 to 200 s (median 184, sum 14,817 s), N3c 213 to 251 s (median 230,
sum 18,475 s); source load 24 s and identity 30 s per session; the N5 seed-0 regeneration 10 s (a) and
9 s (b) after its generation; floor table, figures and MLflow a few seconds. The merge: under 1 min wall
(the script reports 0 s; the rest is the interpreter and MLflow start). Disk (`du -sk` of the 240 new
instance directories): 29.3 GiB, N5 80 x 127.8 MiB (9.99 GiB), N1 80 x 126.8 MiB (9.91 GiB), N3c
80 x 120.2 MiB (9.39 GiB), as projected; `data/derived/ladder` 47 GB, `data/derived/ladder_floor` 268 KB,
`~/data/flybrain` 373 GB at 03:38 (projected 375 GB). No `.partial` directory is left under
`data/derived/ladder`.

If a session dies, its floor table is never written (it is written at the end), so rerun the same command
under a new session name: instances already on disk regenerate and are confirmed against their edge
content hash, not rewritten, at the full generation cost; `instance.write` clears a stale
`.<id>.partial` directory of an interrupted write itself.

## Results

Merged floor table `ladder_floor/31e074741df015b7` (generator ladder/0.3, source `3d0ea09d…`, ties_fixed,
built 2026-10-11 01:35 UTC) from three inputs, all kept: `bdb15ae76df1d48e` (the 19-seed table: identity
and seeds 0 to 18), `3d58a28b4231168d` (session a: identity, N5 and N1 seeds 19 to 98; MLflow
8d169ba3c9e04d2689f0f3cf8d41ced3) and `2d7044f2722b70d2` (session b: identity, N3c seeds 19 to 98;
MLflow 6a63c467d6ad4d38b4af352d9749f9a9). The two session tables are the merge's inputs, not stale. The
identity (`abdbef8fd7035e0b`, effective VPN-to-DN total 185.945) is in all three and agrees (the merge
refuses an instance with differing rows). Run `wp3-ladder-e2-99-merged-20261011-0335`, MLflow
1add6c340acb420e9d31322a173cfdbc (WP1-ladder); figure
`data/figures/WP1_ladder/wp3-ladder-e2-99-merged-20261011-0335/changed_share.{png,svg}` (and `.dark`),
the run card beside it. **A smoke under the stand-ins above, not a gate decision and not a registration.**

Checked with `python -I` on the merged table: 298 rows; 99 rows per rung, seeds 0 to 98 each; 298 distinct
instance ids.

| Rung | Changed share, median (min to max), 99 seeds | male-cns, 19 seeds (`bdb15ae76df1d48e`) | FlyWire, 19 seeds (wp3-flywire-ladder-19.md) | Edges changed, min to max | Change check | Floor (>= 0.30) |
|---|---|---|---|---|---|---|
| N5 | 2.952 (2.932 to 2.980) | 2.947 (2.933 to 2.976) | 2.934 (2.914 to 2.954) | 0.99695 to 0.99702 | none (reported only); degree Pearson over the 99 seeds out 0.078 to 0.088 (median 0.083), in 0.342 to 0.346 (median 0.343) | clears, 99 of 99 |
| N1 | 1.894 (1.874 to 1.917) | 1.893 (1.877 to 1.904) | 2.126 (2.113 to 2.160) | 0.98742 to 0.98759 | passes (>= 0.95), 99 of 99 | clears, 99 of 99 |
| N3c | 0.826 (0.815 to 0.834) | 0.825 (0.821 to 0.834) | 0.9495 (0.936 to 0.963) | 0.67641 to 0.67679 | fails (< 0.90), 99 of 99 | clears, 99 of 99 |

The floor table carries no degree columns; the N5 degree correlations are the `out_degree_pearson` and
`in_degree_pearson` of the per-instance log lines (`ladder-19.log` for seeds 0 to 18, `ladder-99-a.log` for
19 to 98; FlyWire seed 0: out 0.17, in 0.34). Median synapses changed: N5 0.999, N1 0.995, N3c 0.742;
VPN-output edges changed: N5 0.999, N1 0.995, N3c 0.507.

Reading: going from 19 to 99 seeds moves no median by more than 0.005 (N5 2.947 to 2.952, N1 1.893 to
1.894, N3c 0.825 to 0.826) and widens the ranges a little; every instance of every rung clears the 30% floor;
N1 passes its change check and N3c fails its own, on every seed, as at 19 seeds on both datasets. Against
FlyWire at 19 seeds, N5 agrees within 0.02 while N1 and N3c are lower on male-cns by 0.23 and 0.12.

The two session runs keep the degree and weight check arrays only at their first seed (19), and the identity
runs at seed 0, so their `degrees` and `weights` figures (titled "seed 19") lack the connectome reference
line (fixed in `pilot` after launch, unit-tested; the session figures cannot be redrawn without a rerun).
The record cites the merged run's changed-share figure (a merge draws no degree or weight figure).

## The validation.yaml hash of a regenerated N5 seed 0

A regenerated N5 seed 0 (`a9f549648f7e40d5`) has another `validation.yaml` hash than the frozen instance
(frozen `3c7f65fda449…`, regenerated `f61849fea73a…`) while the edge content hash (`e5f4bd5d163d…`) and the
`edges.parquet` file hash (`06a24ea95477…`) match. Regenerated on 2026-10-11 into the session scratchpad
(`instance.write` with a scratch root, 35 s wall under polite_run) and compared field by field with
`python -I`: every value in both files is equal (edges changed, synapses changed, VPN-output shares, core
edges, weight factor range, generation, change check with its degree correlations) except the `checks`
block, which differs in two ways:

- the regenerated report has one more check, `every neuron keeps input of each sign it had and no other:
  true`;
- two checks swap places: `weights carry the presynaptic sign` now comes before `counts travel with their
  edges (multiset per sign)` (the report is dumped with `sort_keys=False`, so order changes the bytes).

Both come from commit a8cc0b3 (sprint 5, 2026-10-08 10:05), which added that check to `validate()` and
moved the count check into the per-rung branch; the frozen instance was written on 2026-10-07 15:19 UTC
by the sprint 4 validator. This is the known older-validator difference of wp1-ladder-pilot.md (note of
2026-10-08). The two manifests also differ beside the `files` hash: built time, and the newer writer adds
`edges_are` and an empty `generation` block.

No registered or reported result reads these fields. The code reads a stored `validation.yaml` only in
`instance.read` (`flybrain/ladder/instance.py`), which checks the file's SHA-256 against the instance's
own manifest, not against a regeneration; the regeneration check in `pilot` (`flybrain/ladder/run.py`)
compares the edge content hash only; the floor table's columns come from the in-memory report, not the
file. The check names appear only in `flybrain/ladder/validate.py` and in the invariance tests
(`tests/invariance/test_ladder.py`, on fresh in-memory reports). The frozen instances stay as they are;
the next registered ladder run (after the tie-rule and threshold decisions) rewrites them. The generator
is unchanged.

## Open decisions for the PI

As wp3-flywire-ladder-19.md: the type-level rung (N3c fails its own change check at 19 seeds on both
datasets and at 99 seeds on male-cns), tie rule, synapse threshold; any of them changes the source hash and every instance here.
