# WP1 record: Shiu's prediction list and the "fraction reproduced on v783" gate

Status: recorded 2026-10-09, sprint 8 task 4 (docs/04 E1 gate table row 1: "fraction reproduced on v783
>= 0.85 (0.91 published on v630)"; closes the "prediction list" gap in d1-note-draft.md). Runs from a dirty
tree on bea78a9. **Stand-ins**: Shiu's signs for the replication (PI decision 2026-10-07,
wp1-e1-replication-signs.md). The other open stand-ins (Poisson background, band, g_fe, ties, threshold,
histamine, s, units, N3c, teacher, g_hat, HM-c, masks, arm pose, field set, walking speeds, samples per
pixel) do not enter this run: the Shiu model has no background drive and no front end.

## Sources

| Item | Value |
|---|---|
| Paper | Shiu et al. 2024, Nature 634:210-219, doi:10.1038/s41586-024-07763-9, open access, CC BY 4.0. Discussion: "Across 164 predictions we were able to test empirically, 91% were consistent with our empirical results (Supplementary Table 9)"; without the Fig. 2 split-GAL4 screen 84% (49 of 58, Supplementary Table 10) |
| Supplement | Supplementary Tables 1-12, `https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-024-07763-9/MediaObjects/41586_2024_7763_MOESM2_ESM.xlsx`, 2,539,037 bytes, SHA-256 `6922e168…b8d9`; manifest `data/manifests/shiu_paper_supplement.yaml`, fetch entry `shiu_paper_supplement` in `scripts/fetch_data.py`. The publisher gives no checksum: `upstream_checksum` is null and the pin is the manifest's own `sha256` (our first read, 2026-10-09). **Not a docs/02 source** (Open for the PI, item 7). Read as XML with the standard library; no openpyxl in the environment |
| Pinned code | `data/raw/shiu_model/91bdd1e7…/`: id lists from `figures.ipynb` (parsed with `ast.literal_eval`, nothing executed); the 106 Fig. 2 cell types from `sez_neurons.pickle`, read by walking its opcodes (`pickletools.genops`: a plain `{str: [int]}`, 106 keys, 372 ids), never unpickled; `results/` holds only the example outputs, no prediction list |
| List | `experiments/E1_engine_gate/shiu_predictions.yaml`: 164 predictions, 144 conditions, 147 neuron sets, the v630 to v783 id map |

## The list (Supplementary Table 10, rows 1 to 10)

| Rows | Paper | Predictions | Condition | Readout | Rule |
|---|---|---|---|---|---|
| P001-P002 | Fig. 1c, ED Fig. 1d | 2 | left / right sugar GRNs 200 Hz [verify rate] | contralateral against ipsilateral MN9, same trials | up |
| P003-P016 | Fig. 1d, Suppl. Tables 1A, 2 | 14 | left sugar GRNs 200 Hz (top of the 10-200 Hz sweep) | the cell type's neurons named in the supplement | up against rest |
| P017-P026 | Fig. 1f, Suppl. Tables 1C, 2 | 10 | sugar 50 Hz with one neuron silenced | contralateral MN9 | down if <= 0.8 x unsilenced |
| P027-P132 | Fig. 2a-c, Suppl. Table 3 | 106 | each SEZ type at 50 Hz | MN9 (notebook "left", Table 3 MN9_Left) | up against rest |
| P133-P136 | Fig. 3b-e, Suppl. Table 9A | 4 | sugar 60 or 200 Hz plus bitter or Ir94e 200 Hz [verify rates] | MN9 | down if <= 1 Hz (Fig. 3f) |
| P137-P146 | Fig. 4a, Suppl. Tables 5, 6A | 10 | water GRNs 260 Hz (top of Table 6A) | the cell type | up against rest |
| P147-P157 | Fig. 4c,d, Suppl. Tables 5, 6C, 9B | 11 | water 160 Hz with one neuron silenced | MN9 | down if <= 0.8 x unsilenced |
| P158-P160 | Fig. 5b, Suppl. Table 7A | 3 | all JONs 220 Hz | aBN1, aDN1, aDN2 | up by > 2 Hz |
| P161-P162 | Fig. 5d-f, Suppl. Table 7D | 2 | JONs 140 Hz with aBN1 or aBN2 silenced | aDN1 | down if <= 0.8 x unsilenced |
| P163-P164 | Fig. 5g,h, Suppl. Table 8 | 2 | JO-CE or JO-F 150 Hz | aBN1 | up by > 2 Hz |

`expect` is the published experimental outcome (behaviour, calcium imaging or the cited study); each entry
also carries Shiu's own v630 model value and call. Curated check: Shiu's calls match the experiment in 150 of
164 entries, Supplementary Table 10's count (unit test). The silenced single neuron is the one whose
Supplementary Table 1C or 6C value equals Table 2 or 5, except sugar Bract (1.08748 is in no row; both
bract_a_l and bract_b_l silenced, [verify]).

**Names.** The notebook calls the 21 Fig. 1 sugar GRNs "right hemisphere" and MN9 `…219265` "left"; the paper
and the supplement call the same GRNs left (`sugar_l_*`) and that MN9 `MN9_r`. The list follows the paper
(`sugar_grn_L`, `MN9_contra_L` = `…219265`) and gives both in each set's `source`.

## Scoring rule (declared before the run)

Per prediction: per-trial readout rate (mean over its neurons) in `condition` against `baseline_readout` in
`baseline`, paired by trial seed (`seed * 1000 + k`, common random numbers). Two-sided sign test, ties
dropped, alpha 0.05. Call **up** if the test says increase and the mean difference exceeds `up_hz` (default
0); **down** if it says decrease, the test mean is at most `down_ratio` times the baseline mean and at most
`down_hz`; else **none**. Reproduced: call equals `expect`. The bounds are Shiu's own criteria: "greater than
20% decrease" (Supplementary Table 10 rows 3 and 7), "reduce 40 Hz MN9 firing to 1 Hz" (Fig. 3f), "greater
than 2 Hz" (Fig. 5f). A readout with no neuron on v783 counts as not reproduced. The gate verdict is given
only when all 164 ran at the registered 30 trials.

Known strictness against Shiu's rule: the two-sided sign test at 30 trials needs at least 21 of 30 trials
moving one way (p 0.043; 20 of 30 gives 0.099), so a Fig. 2 type that drives MN9 to 0.03 Hz (TH_VUM in
Supplementary Table 3, one spike in 30 trials) is "none" here and "up" in Shiu's ">0 Hz" rule.

**The same strictness inflates the gate (added after review).** 107 of the 164 expectations are "none"
(101 of them Shiu's v630 call too; 92 of the 106 Fig. 2 screen rows), and any weak or silent response is
called "none". A silent engine therefore reproduces 107 of 164 (0.65) by construction and clears 0.85 with
33 of the 57 directional rows (0.58; 140 of 164 needed). The predictions mode now reports, beside the
gate, the reproduced count and fraction per expected outcome (up 40, down 17, none 107) and over the 57
directional rows (`reproduced_by_expect` in results.yaml and the figure title, MLflow
`fraction_reproduced_directional`). On the first 10 (all "up") the split is up 10 of 10, nothing else.

## v630 to v783 ids

71 Shiu ids are not in v783 (`Completeness_783.csv`). Each was matched by connectivity: synapse counts to and
from partners present in both versions (Shiu's v630 and v783 tables), cosine similarity, candidates the
ids new in v783; accepted at cosine >= 0.95 with a unique target. 70 mapped (cosine 0.954 to 1.000, next
candidate 0.13 to 0.95), 1 rejected (`…629997050` in pSG1, 0.884 against 0.825; pSG1 keeps 5 of 6).
Cross-checks with the FlyWire annotation table: the missing MN9 (`…645521262`) maps to `…618238523`, the
other `CB0701` (left) beside `…219265` (right); the two salivary MN13 map to the two `CB0836` salivary motor
neurons. Single-neuron sets that needed the map: the second MN9, aBN2 (`…611163610` to `…644473760`), TH-VUM
(`…616857174` to `…610482883`); Fig. 2 types missing in full on v783: bamboo, gallinule, meteor,
Salivary_MN13, TH_VUM, all mapped. The map is in the YAML with both cosines.

## Run

`scripts/run_e1_shiu.py --config experiments/E1_engine_gate/shiu_v783_brian2.yaml --predictions
experiments/E1_engine_gate/shiu_predictions.yaml --full [--first N]`, under `polite_run -c 8 -m 48G`.
Brian2 reference, cython, dt 0.1 ms, 30 trials of 1 s per condition, 5 workers, FlyWire v783 with Shiu's
signs (graph content hash `81324607…9e93`).

**Cost.** Dry run qRTF 12.6; the first-10 run 243 s wall for 90 trials (13.5 s per trial per worker
slot, qRTF 12.1 to 12.4, load average about 15 to 21 from other jobs). The full set is 144 conditions x 30
trials = 4,320 trials, about 4,320 x 13.5 s / 5 = 3.2 h (computed here), over the 3 h cap, so only the first
10 predictions ran.

**First 10 (P001-P010).** MLflow "E1" run `eb1078eb9cfb4954b549b6c82f158b00`, dir
`data/derived/E1_engine_gate/e1-shiu-v783-brian2-predictions-full_20261009T145542/`, figure
`predictions_reproduced` (light and dark; redrawn once from results.yaml to fix a clipped title, same run).
**10 of 10 reproduced, 10 of 10 agree with Shiu's v630 calls**, every one 30 of 30 trials up (p 1.9e-9):
contralateral MN9 93.6 against ipsilateral 62.4 Hz (left GRNs; Shiu v630 93.2 against 62.9) and 51.9
against 40.5 Hz (right GRNs); Zorro 98.3, G2N-1 57.1, Rattle 114.8, Clavicle 99.2, FMIn 94.9, Roundup 73.3,
Phantom 46.4, MN6 36.9 Hz against 0 at rest. Rest: 0 spikes in all 30 trials. **Partial: no gate verdict.**
The first 10 are all positive-control activations from the easiest table; they say nothing about the
silencing, Fig. 2 and inhibition rows.

## Open for the PI

1. Run the full list (about 3.2 h at 5 workers, tmux `e1-predictions`), or allow more workers.
2. The scoring rule: the paired sign test (as tasked) or Shiu's per-row thresholds alone (">0 Hz",
   ">20%", "1 Hz"); the bounds above keep both, the sign test makes small effects "none". Because "none"
   is 65% of the expectations, the sign test's strictness raises the gate fraction through the "none" rows
   besides lowering the "up" calls: offered alternative, Shiu's own ">0 Hz" MN9 threshold for the 106 Fig. 2 screen rows
   (a "none" there then needs MN9 silent in every trial), the sign test elsewhere.
3. Which denominator the gate uses: all 164 (0.91 on v630) or without the Fig. 2 screen (0.84 on v630),
   and whether a second bar applies to the directional rows (57; a silent engine scores 0 there and 0.65
   overall).
4. The [verify] items in the YAML (28 on 23 predictions): stimulation rates the paper does not state (Fig. 1c, Fig. 3,
   water 260 Hz), the sugar Bract silencing target, TH-VUM's experimental direction (Marella et al. 2012,
   not read), MN6's water response, the 2 Hz bound borrowed from Fig. 5f for Fig. 5b and 5g.
5. The id map rule (cosine >= 0.95, unique target) and the one rejected id.
6. Reading `sez_neurons.pickle` by opcode only: a pickle file read without unpickling. If that is not
   acceptable under the no-pickle rule, the 106 Fig. 2 types need another source (the supplement names
   the types but gives no ids for them).
7. **Deviation, to confirm: the supplement is not a docs/02 source.** docs/02 lists the Shiu model code
   repository, not the paper's supplement; `shiu_paper_supplement` was fetched from the publisher
   (Springer Nature static ESM URL above; CC BY 4.0 supplement of the listed paper; 2,539,037 bytes,
   SHA-256 `6922e168…b8d9`). The FlyWire task applied the same rule to refuse the Matsliah column table, so
   either the PI accepts the supplement as part of the listed source or the list (and the 164 curated
   predictions, which rest on Supplementary Tables 1 to 10) needs another basis.

## 2026-10-10: the full run hung on a lost trial; per-trial files, --resume and a guarded dispatch

The full run started 2026-10-09 22:54 (log kept as `~/data/flybrain/logs/e1-predictions-hung-20261009.log`)
completed 4,319 of 4,320 trials and then waited forever. The missing trial is `sugarR_200` trial 11: it
never printed "network built", while trials 10 and 12 to 14 of the same batch did (log lines 1546 to
1550, about 3 minutes into the run). Its forked worker vanished with no traceback or error line; the
`multiprocessing.Pool(maxtasksperchild=1)` replaced the worker, dropped its in-flight task and
`imap_unordered` waited for it for over 5 hours. The log cannot say why the worker died (a signal, an OOM
kill in the 48G scope, or a deadlock after forking a multi-threaded parent, which Python warns about);
the fix does not depend on which. Counts were only aggregated in memory, so the run directory (renamed
`stale-predictions-hung_20261009T225458`) held only `run_card.yaml`.

Changes in `scripts/run_e1_shiu.py`, predictions mode only (the conditions mode keeps its Pool):

- Every finished trial is written at once, atomically, to `<run dir>/trials/<condition>__trial<NNN>.npz`
  (counts, seed, t_run_ms, timings).
- Trials run one forked process each, at most `workers` at once (as `maxtasksperchild=1` did). The parent
  watches each process: one that exits without its file (crash, signal) or runs past `--trial-timeout`
  (default 900 s; a trial takes about 13 s) is logged as `worker death: ...` on stderr and rerun once; a
  trial that fails twice stops the run with an error naming it, after all other trials have finished.
- `--resume <run dir>` reads the trial files present (checking condition, trial, seed and duration
  against the job) and runs only the missing trials; a resumed run writes `run_card_resume_<time>.yaml`
  beside the first card.
- results.yaml, the scoring (split by expect class with the directional fraction) and the MLflow logging
  are unchanged.

Relaunched 2026-10-10 04:04 with the same command into
`data/derived/E1_engine_gate/e1-shiu-v783-brian2-predictions-full_20261010T040449` (MLflow run
`b3c49e1d351f4550bd283ecaa4f9d0e6`); expected end about 07:20. If it stops, rerun with
`--resume data/derived/E1_engine_gate/e1-shiu-v783-brian2-predictions-full_20261010T040449`.
