# WP1 record: flyvis pin, ensemble member and native step

Status: recorded 2026-10-07 (docs/06 section 2.1 `frontend/flyvis_wrapper/`; docs/04 E1, D1 criterion
(a); docs/06 section 8, WP1 item "frontend/"). Facts and the choices made in sprint 2; open items for
the PI at the end.

## Pin

| Item | Value |
|---|---|
| Release | flyvis `v1.2.0` (PyPI `flyvis==1.2.0`, `flyvis.__version__` 1.2.0, `commit_id` g92b3845cc) |
| Commit | `92b3845cc426dd309a1a0e1b3890156c42e14021` (`TuragaLab/flyvis` tag v1.2.0) |
| Ensemble archive | `data/raw/flyvis/v1.2.0/results_pretrained_models.zip`, 3,417,042 B |
| Ensemble checksum (SHA-256) | `71c78d4070556a536b13b23ee3139cd2788aa2a9d07d430a223b4edead281db1` (manifest `data/manifests/flyvis.yaml`; equals the upstream hash hard-coded in flyvis) |
| Ensemble | `results/flow/0000` (50 members, 000 to 049; the only ensemble in the archive) |
| Member used | `flow/0000/000`, checkpoint `best_chkpt` |
| Member checksums (SHA-256) | `best_chkpt` `d8a57a022aa18ca338599be713af9db29b89cde4b00098ffe42b78f0d583e46a`; `_meta.yaml` `2aa8a9505324c82bbb4011ee2f7c375b5f8b1bddde1a5281e038baecf91fc5dd` |
| Native step | 0.02 s (20 ms): `task.dataset.dt` in the member's `_meta.yaml`, the step it was trained at; flyvis warns above 1/50 s |
| Lattice | hexagonal, extent 15, 721 columns, flyvis `get_hex_coords(15)` order; 5.8 deg between columns (flyvis `omm_width`) |
| Network | `ConnectomeFromAvgFilters` on `fib25-fib19_v2.2.json` (shipped in the package), `PPNeuronIGRSynapses`, ReLU; 45,669 nodes, 1,513,231 edges; 734 free, 2,959 fixed parameters |
| Constants in code | `flybrain/frontend/flyvis_wrapper/pin.py` (`ENSEMBLE_SHA256`, `MEMBER_CHECKPOINT_SHA256`, `MEMBER_META_SHA256`, `NATIVE_DT_S`) |

Why member 000: the release names no canonical member, but flyvis' own examples and analysis code load
`NetworkView("flow/0000/000")` (e.g. `flyvis/analysis/stimulus_responses.py`); its validation loss is
5.137 (`validation_loss.h5`). Member choice is a pin, not a selection on our stimuli.

## Cell types (65, flyvis order)

Input (8): R1, R2, R3, R4, R5, R6, R7, R8.
Intermediate (23): L1, L2, L3, L4, L5, Lawf1, Lawf2, Am, C2, C3, CT1(Lo1), CT1(M10), Mi1, Mi2, Mi3, Mi4,
Mi9, Mi10, Mi11, Mi12, Mi13, Mi14, Mi15.
Output (34): T1, T2, T2a, T3, T4a, T4b, T4c, T4d, T5a, T5b, T5c, T5d, Tm1, Tm2, Tm3, Tm4, Tm5Y, Tm5a,
Tm5b, Tm5c, Tm9, Tm16, Tm20, Tm28, Tm30, TmY3, TmY4, TmY5a, TmY9, TmY10, TmY13, TmY14, TmY15, TmY18.

Every type has a node at all 721 columns except Lawf1 and Lawf2 (123 columns each); the wrapper
returns NaN at their missing columns.

## How the wrapper loads it (and why not through flyvis)

- The archive is unpacked once into `data/derived/flyvis/v1.2.0/` (archive SHA-256 and a path check on
  every entry first; never into git).
- flyvis' own loader calls `torch.load(..., weights_only=False)`, a full unpickle of a downloaded
  file. The wrapper does not use it: it reads `_meta.yaml` with `yaml.safe_load`, loads `best_chkpt`
  with `torch.load(weights_only=True)` (tensors only; all keys match, `strict=True`), checks both
  SHA-256 values against `pin.py`, and builds `flyvis.network.Network` from that config.
- flyvis' connectome cache (datamate, generated from the packaged JSON) goes to
  `data/frontend_cache/flyvis/v1.2.0/` via `FLYVIS_ROOT_DIR`.
- Interface: `FlyvisFrontEnd.load()`; `.cell_types`, `.input_cell_types`, `.output_cell_types`,
  `.lattice` (u, v, planar xy in columns and degrees, central index), `.dt` (native step);
  `.run(frames)` with frames (n_frames, 721) or (batch, n_frames, 721) in [0, 1] at the native step,
  from the steady state after 1 s of grey (flyvis' default), returns (batch, n_frames, 65, 721) with
  `response["T4a"]` and `response.central("T4a")`.

## Stimuli and the grating golden

- `stimuli.py`: drifting sine gratings (direction, speed, period, contrast) and a looming disc
  (l/|v| law, 5 to 60 deg, then held) with receding and luminance-matched dimming controls. Hygiene
  per docs/04 section 1.9 item 5 as far as the lattice allows: one frame per native step with exact
  analytic phase (frame locked), grey lead-in, fixed grey surround outside a 12-column aperture,
  zero-mean gratings, dimming matched to the loom's summed luminance frame by frame, and each column
  averaged over 19 points of its hexagonal cell. Gratings below two columns' period or at or above the
  frame Nyquist frequency (25 Hz) are refused. The translating control of D1 (b) is not built here.
- Angle frame: flyvis `hex_to_pixel` default (as in its plots), 0 deg along +x, 90 deg along +y. The
  measured preferred directions (T4a ~176, T4b ~354, T4c ~68 deg) match flyvis' ground-truth tuning
  curves in the same frame (T4a 180, T4b 0, T4c 90), so the frames agree.
- DSI as in flyvis' moving-edge analysis: peak of the rectified central-column voltage per direction
  (stimulus window after a 0.5 s onset skip), DSI = |sum r e^{i theta}| / sum r over 8 directions.
- Golden `tests/golden/goldens/flyvis/grating_t4t5.npz` (94 KB): central-column T4a to T5d traces for
  8 directions x 3 speeds (15, 30, 60 deg/s; 30 deg period; contrast 1; 0.5 s grey then 2 s), DSI and
  preferred directions, stimulus samples and the checksums. Regenerate with
  `FLYBRAIN_REGENERATE_GOLDENS=1`.

Reference DSI of member 000 (15 / 30 / 60 deg/s):

| Type | DSI | Preferred (deg) |
|---|---|---|
| T4a | 0.26 / 0.37 / 0.45 | 171 / 176 / 180 |
| T4b | 0.39 / 0.50 / 0.53 | 353 / 355 / 355 |
| T4c | 0.27 / 0.36 / 0.41 | 70 / 68 / 67 |
| T4d | 0.09 / 0.05 / 0.03 | untuned |
| T5a | 0.17 / 0.25 / 0.35 | 164 / 167 / 168 |
| T5b | 0.02 / 0.02 / 0.06 | untuned (axis-selective, 0 and 180) |
| T5c | 0.25 / 0.33 / 0.39 | 113 / 114 / 118 |
| T5d | 0.09 / 0.15 / 0.25 | 229 / 237 / 243 |

Median over the 8 types of the speed-mean DSI: 0.29 (median over all 24 values 0.26). D1 (a) passes when
the median DSI through our sampler is at least 0.8 of this reference. Figures:
`data/figures/E1_D1/flyvis-grating-20261007-1154/` (MLflow experiment `paperA-E1-D1`).

## What the wrapper could not do on CPU, or did not do

- Nothing in the member needs a GPU. Load about 7 s (connectome build), 24 gratings x 125 frames in
  about 12 to 15 s on 8 cores, peak RSS about 4.5 GB (all 45,669 nodes are kept per frame; `run`
  chunks the batch by 8).
- flyvis picks CUDA at import when a GPU is visible; the wrapper hides CUDA during the import and
  restores torch's default device, so it always runs on CPU. flyvis also sets root logging to INFO
  and loads a `.env` file found upward from the working directory on import.
- Only member 000 is wrapped; no ensemble averaging or per-member spread.
- The stimulus is rendered analytically on the lattice, not through flyvis' `BoxEye` pixel renderer
  the network was trained with; the 19-point cell average stands in for its box filter.
- flyvis' Sintel and moving-edge datasets and the decoder were not used (the decoder weights are in the
  checkpoint but not loaded).

## Open items for the PI

1. **Low T4d and T5b selectivity in member 000** on gratings. Either keep 000 as the pin (the reference
   is what it is; D1 (a) is a ratio) or pin the reference to the median over several ensemble members,
   which costs about 15 s per member on CPU.
2. **Native step 20 ms vs flyvis' analysis step.** flyvis trained at 20 ms but runs its own stimulus
   analyses at 5 to 10 ms. docs/06 allows 5 to 20 ms; 20 ms is the pin until s and the latency
   budget say otherwise.
3. **Gratings or moving edges for D1 (a).** docs/04 says direction selectivity without naming the
   stimulus; flyvis' published DSI uses ON and OFF moving edges, which would separate T4 (ON) from T5
   (OFF) more cleanly than a sine grating.
4. **flyvis as an extra.** It pulls about 35 packages (ipython, google-api-python-client, numba,
   umap-learn, xarray, hydra-core, torchvision 0.29.1) and no version change to anything locked
   (torch stays 2.14.1). docs/06 section 3.1 puts flyvis in core; it stays the `frontend` extra
   until the simulator's torch is fixed.
