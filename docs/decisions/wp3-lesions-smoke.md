# Lesions for the H3 form: CPU smoke (2026-10-09; finished and recomputed 2026-10-10)

Status: **smoke, not a result**. Protocol: docs/04 E5 (H3), docs/04 1.9 item 5 (stimulus hygiene),
docs/05 4.1 (no gap junctions; the LPTC set). Code: `flybrain/ladder/lesion.py` (application, added to the
N8 sampler), `analysis/dissociation.py` (E5 statistics), `scripts/run_e5_lesions.py`, config
`experiments/E5_lesions/smoke.yaml`, tests `tests/unit/test_lesions.py`. Every run uses the stand-ins for
the PI's open decisions: Poisson background 2 Hz at gain 0.06875 mV, g_fe target 30 Hz, ties_fixed, no
synapse threshold, histamine excitatory, s = 1, units off, N3c as the type-level rung, and the
illustrative LPTC set.

## Lesion form

docs/04 E5: "a lesion clamps neurons at rest". The core has no gap junctions, so a neuron at rest acts on
the rest of the core only through its outgoing chemical synapses. A lesion therefore **zeroes the
lesioned neurons' outgoing weights** (rows of the pre x post matrix, `lesion.silence`), which is exact for
every other neuron, and **discards the lesioned neurons' own spikes** in the readouts, so they read 0.
Their incoming edges, front-end currents and Poisson kicks stay in place, unused. A lesion is identified
by `lesion.mask_sha256`: SHA-256 of its neurons' sorted body ids. Masks are built on the core's VPNs only
(a type name outside the VPNs is not lesioned).

- Loom set: LPLC1, LC16, LPLC2, LC4 (`lesion.LOOM_SET`), 627 neurons on the connectome.
- LPTC set [verify]: docs/05 4.1 says "HS, VS and the other LPTCs". Used here: the N8 sampler's
  illustrative list, H2, HS*, LPT*, VS* (25 typed VPN types, 135 neurons;
  docs/decisions/wp3-ladder-rungs.md), written out in the config.
- Random lesions: N8 draws (whole VPN types outside both sets, matched per DN distance class on neuron
  count and on total out-strength, each within 10%), drawn on each instance's own graph. A stored instance
  is turned back into source indices by `lesion.stored`. 3 per targeted set, the first draws of a
  generator seeded with the run seed. The registered numbers are 99, and 19 for the wiring-specificity
  rank.

## Statistics (`analysis/dissociation.py`)

- I = the relative loss of a function's mean response, (intact - lesioned) / |intact|, where larger is
  worse (docs/04 E5: "relative loss"). The task text called I "information retained". docs/04 is
  followed here.
  I is undefined (NaN) when |intact mean| < 1 Hz [stand-in, `dissociation.INTACT_MIN`; review pass].
- z = (I_target - mean I_random) / max(SD_random, 0.1).
- SI_loom = z(I_loom) - z(I_opt) under the loom set. SI_opt = z(I_opt) - z(I_loom) under the LPTC set.
- Bootstrap: resample each function's trials with replacement, one draw per function applied to every
  condition of that function (paired by common random numbers within a function). 95% percentile
  interval. (As first run: one draw shared by both functions; fixed in the review pass.)
- The rank of the target's I among the random lesions, and of the connectome's z among the instances'
  (wiring specificity), uses `analysis.rank_test.rank_p`.
- Known-answer tests: a constructed double dissociation gives z = 8 and -1, SI = 9, and rank p 0.25. A
  bootstrap of proportionally scaled trials gives a degenerate interval at 9. The SD floor applies at
  SD 0.

**Functions in the smoke are proxies.** The registered loom function is the loom head's TTC at response
onset, which does not exist yet. Here:
- loom = DNp01 (R) response to the loom minus its largest control response (recede, translate, dim).
  Response = mean from onset to the end minus the mean of the last 300 ms of the grey lead-in.
- opt = DNa01 + DNa02 left minus right, sign-corrected, mean over the six panoramas (3 speeds x 2
  directions).

## Run

`e5-lesions-smoke-17c7c95768d6aa0d`, MLflow experiment E5, run e3877225b652401aba0a4355e535495b. Outputs
in `data/derived/E5_lesions/17c7c95768d6aa0d/`, figures in `data/figures/E5_lesions/<run>/`. It runs
under polite_run (-c 6, -m 48G), detached as `e5-smoke`. The chain is that of
docs/decisions/wp1-d1-chain-smoke.md: the 4 loom-set stimuli and 10 panorama stimuli, the eye sampler,
flyvis, VPN currents without units, torch CSR on CPU at dt 1 ms. Each condition runs as two engine
batches: the loom set (4 x 3 trials) and the panoramas (10 x 3).

Instances: identity abdbef8fd7035e0b (connectome), N1 8b236d4a81471fd0, N3c 8a1dad6be2ceefc7. Each runs
under 9 conditions: none, loom, 3 random matched to loom, LPTC, and 3 random matched to LPTC.

The run finished at 01:27 (tmux `e5-smoke`, exit 0; about 113 min). `results.yaml`, `rates.npz` and the
figures `responses_per_readout` and `dissociation_si` (light and dark) are in place.

- The front end took 90 s. The translate control matches the loom through the sampler (energy ratio
  1.00).
- g_fe = 0.05 (VPN rate 24.7 Hz against the 30 Hz stand-in target; 353 s).
- Each condition took about 4 to 5.5 min.
- Connectome, intact (trial means, Hz):
  - LPLC2 R: loom +3.51, largest control +6.25
  - LC4 R: loom -4.51, largest control -1.35
  - DNp01 R: loom -2.66, largest control -3.29
  - DNa01 asymmetry: +0.17
  - DNa02 asymmetry: +22.58
- Connectome, loom set silenced (627 neurons): LPLC2 and LC4 read 0, as they must. The DNp01 R response
  falls to 0. DNa01 asymmetry +1.33, DNa02 +25.28.
- Intact function means (Hz): loom proxy 0.63 (connectome), 0.31 (N1), -1.26 (N3c); opt 22.75, 0.14,
  10.22.

**As run** (`17c7c95768d6aa0d`, I defined wherever the intact mean was not exactly 0; one bootstrap draw
shared by both functions):

| Instance | SI_loom [95% CI] | SI_opt [95% CI] |
|---|---|---|
| connectome | -1.06 [-2.76, 1.16] | +5.81 [3.79, 7.31] |
| N1 | -3.20 [None] | -20.08 [None] |
| N3c | -2.88 [-4.23, -0.89] | -2.60 [-8.84, 0.02] |

ci95 None: some resamples had an intact mean of exactly 0, which made I NaN. These numbers are not
usable: the loom proxy's intact value is a fraction of a hertz, so I under random lesions reached 4.5 to
11 and, with the 0.1 SD floor, z reached 19 (N1, loom function under the LPTC set). The relative loss is
unbounded near an intact value of zero.

**Review fix and recomputation** (2026-10-10, `python -I scripts/run_e5_lesions.py --restat
data/derived/E5_lesions/17c7c95768d6aa0d`; no simulation; output `data/derived/E5_lesions/3d87046bc3a4f709/`,
MLflow E5 run `e5-lesions-smoke-restat-3d87046bc3a4f709`, figure
`data/figures/E5_lesions/e5-lesions-smoke-restat-3d87046bc3a4f709-r2/dissociation_si`):

- `impairment` returns NaN when |intact mean| < `INTACT_MIN` = 1 Hz [stand-in], and z, SI and the rank
  are then undefined (NaN, rank None); `ci95` is None when any resample is undefined, and
  `bootstrap_defined_share` says how many were defined.
- The bootstrap draws each function's trials on its own (one draw for `loom`, one for `opt`, each applied
  to every condition of that function). The registered I_loom (held-out approaches) and I_opt
  (imposed-yaw trials) are different units with different counts; pairing holds within a function.

| Instance | SI_loom | SI_opt | Defined resamples | Note |
|---|---|---|---|---|
| connectome | undefined | undefined | 32% | loom proxy intact 0.63 Hz; I_opt under the LPTC set 0.53 (z_opt +5.72, rank p 0.25 of 3 random), but SI needs z_loom |
| N1 | undefined | undefined | 0% | both functions under 1 Hz intact (0.31, 0.14) |
| N3c | -2.88 (CI None) | -2.60 (CI None) | 61% | intact loom -1.26 Hz, near the bound |

With 3 trials and 3 random lesions per set, none of it can decide anything. What it shows is that the
DNp01-minus-largest-control proxy is too small (under 1 Hz on the connectome) to carry a relative loss.

Stale figure directory (left in place): `data/figures/E5_lesions/e5-lesions-smoke-restat-3d87046bc3a4f709/`
(the same statistics, with the "I undefined" labels overlapping the title; redrawn as `-r2`).

## Open for the PI

- **The LPTC set's male-cns types** (docs/04 E5 [verify]). This also decides the gate (d) sub-check,
  which this machinery can now run: the LPTC-set lesion against the intact DNa01/DNa02 asymmetry.
- **The lesion form:** outgoing weights zeroed plus own spikes discarded, read as "clamped at rest".
- **The loom function** before the loom head exists: whether the DNp01-minus-largest-control proxy, or
  MDN, should stand in for smokes. As run it is under 1 Hz on the connectome, so I is undefined there.
- **The intact floor** `INTACT_MIN` = 1 Hz [stand-in]: below it a relative loss is not computed. The
  registered loom metric (TTC at onset) will need its own floor or an absolute loss.
- **The random-lesion exclusions:** docs/04 says random lesions never draw "RO-bio types". The input
  map's lesion-exclusion set is not built yet, so only VPN types are drawn here (DNs never are).
- **Random lesions per set:** 3 per targeted set were run, because a z needs its own set's null; the
  task named 3 in total.
- **N3s vs N3c:** docs/04 E5 names N3s for wiring specificity. N3c is the stand-in here.
