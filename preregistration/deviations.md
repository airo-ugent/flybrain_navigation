# Deviations log

Seeded in sprint 11 (2026-10-10) from the decision records (grep of docs/decisions for "deviation" and
"amendment", plus departures the records declare in other words). Nothing is registered yet: after
lodging, every deviation is a dated amendment here before the affected data exist (docs/04 1.11,
docs/06 section 6). The plan's own declared deviations (docs/05 section 9) are carried by reference.
Status: **open** (awaits the PI), **ruled** (the PI decided), **corrected** (the work was brought back to
the plan), **operational** (no effect on the protocol).

## Declared as deviation or amendment

| Date | Deviation | Departs from | Record | Status |
|---|---|---|---|---|
| 2026-10-07 | Isaac Sim 6.1.0 with Isaac Lab 3.0, uv on the host, replaces the 6.0.1 preference | docs/06 3.2, docs/02 section 4 | wp0-simulator-pair.md | ruled (PI, 2026-10-07); plan text revision pending |
| 2026-10-07 | g_fe target raised from 20 to 30 Hz after seeing the VPNs' response to the drive; not a priori | docs/04 1.3, docs/06 principle 6 | wp1-d1-chain-smoke.md, amendment 1 | open; no gate rerun until the PI registers the target |
| 2026-10-07 | Gate (d) panoramas full field, no fixed grey surround | docs/04 1.9 item 5 | experiments/D1_gates/README.md | open |
| 2026-10-07 | Ladder generator ladder/0.2 swap budget below "at least ten swaps per eligible edge"; ladder/0.3 counts accepted swaps, pilot regenerated | docs/04 E2 | wp1-ladder-pilot.md, amendment | corrected |
| 2026-10-07 | Regime grid took the connectome by a direct path under its own name; now only as the ladder's identity instance | docs/06 principle 6 | wp1-core-cpu-benchmark.md, amendment | corrected |
| 2026-10-07 | Translating control matched on the lattice only, energy ratio 0.82 through the sampler; re-matched to 1.004 (run 2340c69b not rerun) | docs/04 1.9 item 5 | wp1-d1-chain-smoke.md, amendment 2 | corrected (code); the smoke run stays unmatched |
| 2026-10-08 | Twin people episode run detached beyond the allowed foreground time; licence variable passed explicitly | none (task limits) | wp2-twin-people.md | operational |
| 2026-10-09 | `injection.py` (dropout, latency) in `flybrain/interfaces/`, not `sim/randomisation` | docs/06 2.1 | wp2-twin-gate.md | open (layout) |
| 2026-10-09 | Shiu paper supplement (Springer Nature, CC BY 4.0) fetched as a source outside the docs/02 list; 106 Fig. 2 types read from a pickle by opcode walk, not unpickled | docs/02 source list; no-pickle rule | wp1-shiu-predictions.md items 6 and 7 | open |
| 2026-10-10 | `degradations.py` in `flybrain/interfaces/` beside `injection.py` | docs/06 2.1 | wp3-degradations.md | open (layout) |
| 2026-10-10 | Multi-camera lost-camera W (T4.2, T4.3) built at run time and cached outside the frozen input map; hashes only in the run manifest and MLflow tags | docs/05 1.4, docs/04 1.3 | wp3-degradations.md | open |
| 2026-10-10 | Command-path rate limit (a_max, alpha_max) not applied in the closed loop, the twin campaign or the teacher | docs/05 6.7 | wp3-closed-loop-first.md | open |
| conditional | Added-unit fallback `c_no_unit_edges_norm` drops the unit-to-unit edges docs/05 names (a deviation if chosen); the recommended variant sub-steps and takes the lower bound of the per-offset sum | docs/05 2.5, docs/04 E1 item 2 | wp1-ol-units.md | open (units off is the stand-in) |

## Declared in other words

| Date | Departure | Departs from | Record | Status |
|---|---|---|---|---|
| 2026-10-08 | Teacher written in numpy, not PyTorch | docs/04 1.5 | wp3-teacher-notes.md item 1 | open |
| 2026-10-08 | HM-c saturation keeps v_y = κ_c ω and cuts v_x (docs/05 scales (v_x, v_y) with ω kept); shared by twin and teacher | docs/05 6.7 | wp3-teacher-notes.md item 4 | open |
| 2026-10-08 | No passing-side memory in the teacher | docs/04 1.5 | wp3-teacher-notes.md item 5 | open |
| 2026-10-08 | Information retained lives in `flybrain/readout/ridge.py` (re-exported by `flybrain.metrics`) | docs/06 2.1 | wp3-readout-notes.md | open (layout) |
| 2026-10-08 | Teacher labels under `data/derived/teacher_labels/<hash>/`, not beside the frozen episode | docs/06 benchmark record (labels listed with the streams); the derived-output rule (data/derived/<name>/<hash>/) allows it | wp3-teacher-notes.md item 9 | open |
| 2026-10-09 | ESN dropped from the GPU pilot (16 GB cap); the CPU run's ESN values stand for it | docs/04 1.6 reference substrates | wp3-openloop-gpu.md | open (pilot only) |
| 2026-10-10 | RE2 target set and REr pools and draws outside the frozen input map | docs/05 1.4 | wp3-range-encoders.md item 8 | open |
| 2026-10-10 | REr-1 cannot match DNp01 distance (all RE1 targets synapse on DNp01) | docs/05 3.4 | wp3-range-encoders.md item 1 | open |
| 2026-10-10 | Closed loop uses the twist-free linear law in place of the online y_free chain | docs/04 1.6 (the law is the declared fallback for Paper B only) | wp3-closed-loop-first.md | open |
| 2026-10-10 | flyvis and pyarrow in a `--no-deps` overlay beside the Isaac venv, not installed into it | docs/06 3.1 | wp3-closed-loop-first.md | open |
| 2026-10-10 | Echo state checked at 20 ms frame resolution in the front-end-on grid | docs/04 1.9 item 4 | wp1-operating-point-frontend.md | open |
| 2026-10-10 | Leak check (b), second round: "repeats the test" read as decoding the extended goal features from the same DN states | docs/04 1.9 item 7b | wp3-leak-checks.md, choice 1 | open |
| 2026-10-10 | Leak check (a) T4.4 states in a two-row batch with the nominal stream, not the pilot's five-row batch; kicks match the pilot's to rate level only (nominal row r >= 0.99998) | none (pilot only) | wp3-leak-checks.md, choice 5 | operational |
| 2026-10-10 | Closed-loop episode rule applied with the open-loop Δ (an R² value) to pSPL; units differ | docs/04 1.2 | docs/decisions/wp3-d2-stats.md; D2-pilot f0ed2ec46b41453d967e57a187352782, D2_pilot_stats/126768f71def861a | open (pilot only) |
| 2026-10-10 | Handicap calibration on one instance per direction (K = 2), not four | docs/04 E3 step 4 | docs/decisions/wp3-d2-stats.md; D2-pilot f0ed2ec46b41453d967e57a187352782, D2_pilot_stats/126768f71def861a | open (pilot only) |
