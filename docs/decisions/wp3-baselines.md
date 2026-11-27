# WP3 record: reference substrates as modules (ESN, NG-RC, DINOv2-small features)

Status: recorded 2026-10-08 (sprint 6, task 6). Authorities: docs/04 section 1.6 (N6, reference
substrates), docs/05 sections 2.3 and 6.6, docs/06 section 2.1, docs/02 (DINOv2-small, pinned by
SHA-256). No run on real data: the pilot uses these modules later. Open items for the PI at the end.

## What exists

| Path | Content |
|---|---|
| `baselines/common.py` | `tune` (registered configurations times the 17 lambdas, chosen by the readout's inner scene-block folds; the model's features are rebuilt per inner training fold), `block_order`, `nested_cv` (the readout's 5 outer folds with the tuning inside each), `N_DN` = 1,316 |
| `baselines/esn/` | leaky-tanh ESN: `weights`, `states`, `fit`, `predict` |
| `baselines/ngrc/` | NG-RC: `nvar` (delays and quadratic monomials), `scores` (whitened, clipped), `features` (standardised on the training samples), `fit`, `predict` |
| `baselines/dinov2_features/vit.py` | ViT-S/14 in plain torch, `load` (SHA-256 check, then `torch.load(weights_only=True)`, strict) |
| `baselines/dinov2_features/` | `pixel_features`, `column_features` (sampler W), `project` (seeded matrix to N_DN), `fit`, `predict` |
| `scripts/fetch_data.py` | entry `dinov2` (official URL, licence file at a pinned commit) |
| `data/manifests/dinov2.yaml` | checkpoint `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9` (88,283,115 bytes), LICENSE `600cc67c...` |

**Common interface.** `fit(x, y, blocks) -> model` and `predict(model, x, blocks) -> y_hat`, the
readout's signature plus the scene-block ids at prediction (the ESN restarts and the NG-RC delays stay
within each block). `fit` selects its configuration and lambda by inner CV and refits RO-lin's ridge
(`flybrain.readout.ridge.fit`) on all samples it gets; `baselines.common.nested_cv(module, x, y, blocks)`
gives pooled outer-fold predictions, R² per output and I as `ridge.nested_cv` does. Folds come from
`ridge.block_folds`, so they are the folds every ladder instance gets.

## Design choices (where the plan is silent)

1. **Budget.** At most 16 evaluations per substrate, the budget of the operating-point tuning and of
   PPO and Nav2 (docs/01 section 7, docs/04 section 1.6). An evaluation is one configuration scored by
   inner CV over the readout's lambda grid; lambda is the readout's, not a hyperparameter.
2. **ESN.** 1,316 units (the DN pool; docs/04 says 1,300), dense Gaussian W rescaled to spectral
   radius 1 then times rho, W_in Gaussian with variance 1/n_in, no bias, seed 0. Input standardised on
   the training samples (no SD floor; constant inputs keep scale 1). States start at 0 in every scene
   block, no washout. Grid: leak a in {0.1, 0.3, 0.6, 1.0} x rho in {0.8, 0.99} x input scale c in
   {0.1, 1.0} = 16.
3. **NG-RC.** PCA on the raw N6 vector (centred, not scaled; 64 components, randomized SVD, seed 0),
   scores whitened. Linear part k delays at stride s within the block (the block's first sample before
   its start), all unique quadratic monomials, the constant as the unpenalised bias. Grid (k, s):
   (1, 1), (2, 1), (2, 5), (2, 25) = 4 evaluations. At k = 2 there are 8,384 features. Since the
   review: the whitened scores are clipped to +/- 5 training SDs before the monomials, and the NG-RC
   features are standardised (mean, SD) on the training samples (item 4).
4. **Standardisation.** Every substrate goes through `ridge.fit` and the inner `ridge.held_out_errors`,
   which scale by max(SD, 1) (the 1 Hz floor meant for rates). ESN states (tanh) have SD at or below
   about 1, so in practice they are only centred; NG-RC features arrive standardised, so the floor does
   nothing to them. DINOv2 features are passed unscaled.
5. **DINOv2 input.** The sampler's 240 x 150 frame per camera, RGB in [0, 1] (not the lattice rendered
   as an image), edge-padded to 245 x 154, upsampled twice to 490 x 308 (35 x 22 patches, so one patch
   covers 7 x 7 sampler pixels, about 7 deg at the image centre against the 4.5 deg column spacing),
   ImageNet-normalised. Final-layer normalised patch tokens (384) are interpolated bilinearly back to
   the sampler pixels and sampled with each camera's W (docs/05 section 2.3); uncovered columns take 0.
6. **DINOv2 projection.** (1,442 x 384 = 553,728) -> 1,316 by one Gaussian matrix with variance 1/D,
   seed 0 with the tag "DINOv2", drawn in row chunks of 16,384 from one stream (the matrix itself is
   2.9 GB in float32, never held). A test checks it equals the matrix drawn in one piece.

## Checks

- **Backbone parity.** The plain-torch ViT-S/14 against the official `vit_small` (the repository at
  commit 7764ea0f, run once in a scratch directory, not vendored) on random inputs of 308 x 490 and
  224 x 224: max absolute difference 0.0 on the normalised patch tokens.
- **Tests** (tests/unit/test_baselines.py, test_baselines_fetch.py; 9 tests, about 3 s on CPU): the ESN
  (100 units) recalls u(t-1) and u(t-2) of a uniform input with nested-CV R² 0.99996 and 0.99988;
  states are the same whether a block runs alone or with others; NG-RC fits x0 x1 - 0.5 x2² + x3 and
  x0(t) x0(t-1) with R² 1.000 and chooses (k, s) = (2, 1) in every outer fold; the projection equals the
  one-piece matrix; RO-lin on DINOv2-style features recovers a planted linear map (I > 0.999); the loader
  refuses a file with another hash; the pinned backbone runs on one frame on CPU and the column
  sampling equals the expected pixel average; the fetch entry pins the official URL and licence.
- **Scale** (scratch, synthetic, 12,000 samples by 8,726 inputs, 40 blocks, 8 cores, `scripts/polite_run.sh`):
  one ESN `fit` (1,316 units, 16 configurations) 14.5 s; one NG-RC `fit` (4 configurations, up to 8,384
  features) 197 s, dominated by the 8,384-wide eigendecompositions and Gram matrices. A nested CV is five
  fits; the Gram cost grows with the sample count, so at 60,000 samples expect several minutes per ESN
  fit and roughly half an hour per NG-RC fit. DINOv2 on CPU (4 threads): 0.16 s per camera frame
  (0.6 s per four-camera frame set); `project` takes 6 s per call (50 frames), mostly drawing the matrix.

## Licence

DINOv2 (LVD-142M backbones): the repository README at commit 7764ea0f states "DINOv2 code and model
weights are released under the Apache License 2.0"; GitHub reports Apache-2.0; the LICENSE file is
fetched and hashed beside the checkpoint. The XRay-DINO and Cell-DINO models in the same repository
carry non-commercial licences and are not used. This resolves the docs/02 "[verify: licence]" for the
ViT-S/14 weights; docs/02 is frozen and not edited. No upstream checksum is published; our SHA-256 is
the pin. The checkpoint is a torch-saved state dict (a pickle container), loaded only with
`weights_only=True` after the hash check; no safetensors copy exists at the official source.

No new package: torch (locked 2.14.1), scikit-learn and PyYAML are already core dependencies, so the
`baselines` extra was not added.

## Review fixes (sprint 6 quality pass)

1. **NG-RC divergence** (pilot I = -8.9e5 nominal, -3.8e6 T4.1). The reviewer's diagnosis on the
   nominal cache: PCA(64, whiten) fitted on 8 of the 10 segments gives training |z| at most 5.6 but
   held-out |z| up to 1,951, the trailing components (explained variance about 0.09 of the first) with
   held-out SD up to 106 times the training SD; the quadratic monomials square that to about 4e6. Fix:
   `scores` clips the whitened scores to +/- 5 (`CLIP` [design]) and `features` standardises the NG-RC
   features on the training samples. Test: `test_ngrc_stays_bounded_on_a_block_with_other_trailing_variance`
   (a block whose trailing directions are 100 training SDs wide: unclipped, the held-out predictions
   exceed 100 times the target range; clipped, they stay bounded and R² > 0.5 on both outputs).
2. **Inner tuning fully nested.** `tune` now calls `features(config, train)` once per inner fold, and
   the ESN's input standardiser and the NG-RC's PCA and feature standardiser are refitted on each inner
   training fold (one drive or one PCA per fold, shared by all configurations). Before, both were fitted
   on the whole outer-training set, so inner held-out samples leaked unsupervised statistics into the
   configuration and lambda choice (outer scores were never affected). Cost: four input standardisations
   and drives per ESN fit, four PCAs per NG-RC fit.
3. `ridge._path_errors` is public as `ridge.path_errors`, built on `ridge.held_out_errors` (per lambda
   and output), which `baselines.common.tune` and `flybrain.descriptors.capacity.capacity_cv` reuse.
4. **"No pickle"**: the checkpoint is still the official torch-saved state dict, loaded with
   `torch.load(weights_only=True)` after the SHA-256 check, which unpickles tensors and containers only.
   This is recorded as the reading of the workstation rule in force; converting once to npz or
   safetensors (pinned beside the original) is the alternative if the rule is literal (PI decision
   below).

## Open for the PI

- **ESN and NG-RC grids** (items 2 and 3): register these, or another 16-point grid. docs/04 says 1,300
  units; here 1,316 (the DN pool, "as large as the DN pool" in docs/01).
- **DINOv2 input**: RGB (DINOv2's native input, used here) or the normalised luminance the core sees
  (docs/05 section 2.4, replicated to three channels); and the two-times upsampling (patch 7 deg) or
  native size (11 x 18 patches, about 14 deg).
- **Feature scaling** (item 4): keep the readout's 1 Hz SD floor for non-rate features, or standardise
  them plainly.
- **Uncovered columns** take 0 in DINOv2 features (no grey value exists in feature space).
- **NG-RC score clipping** at +/- 5 training SDs (review fix 1), or a component floor relative to the
  first.
- **Whether `torch.load(weights_only=True)` satisfies "no pickle"** (review fix 4), or a one-time
  conversion to npz or safetensors.
- **docs/02 lists ESN and NG-RC "in the core package"**; docs/06 section 2.1 places them in
  `baselines/`, followed here.
