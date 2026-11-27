# Third-party licences

Inventory of every dependency, dataset, weight file and asset the plan names, taken from docs/02
section 6 (licence table), section 5 (data) and section 4 (software), and the treatment groups of
docs/06 section 7. [verify] marks a licence that is not yet read from the source. Nothing in this
repository ships third-party data, weights or vendor runtimes; `data/` is gitignored except
`data/manifests/`.

Status: "in use" means the item is installed or fetched on the workstation for current work,
"planned" means a work package needs it, "optional" means an extra or a paper beyond Paper A.
Nothing is marked "in use" unless the code or data is actually present; update this file with each
dependency added. At the time of writing the status column reflects the plan, and no data download
has been made yet, so the data rows are "planned".

## Development tools and core Python dependencies

| Item | Licence | Treatment | Status |
|---|---|---|---|
| uv | MIT or Apache-2.0 | Development tool, does not ship | in use |
| ruff | MIT | Development tool, does not ship | in use |
| gitleaks | MIT | CI tool, does not ship | planned |
| numpy, scipy | BSD-3-Clause [verify] | Core dependency, declared in `pyproject.toml` | in use |
| torch (PyTorch) | BSD-3-Clause [verify] | Core dependency; the CSR engine fallback | in use |
| scikit-learn | BSD-3-Clause | Core dependency (ridge readouts) | planned |
| neuprint-python | BSD-3-Clause | Core dependency; token in an environment variable, never committed | planned |
| flyvis | MIT | Core dependency; shared front end | planned |
| Shiu model code | MIT | Reference code for the E1 replication | in use: commit 91bdd1e7 fetched by script and pinned in `data/manifests/shiu_model.yaml`, never in git or imported |
| GeNN | LGPL-2.1 | Installed library, unmodified, separate from the package | planned |
| Isaac Lab | BSD-3-Clause | `sim/` only | planned |
| NavIsaacLab | Apache-2.0 [verify] | Reference, `sim/` only | optional |
| rosbag2 | Apache-2.0 [verify] | `robot/` only | planned |

## Optional extras (never imported by `flybrain/`, never vendored)

| Item | Licence | Treatment | Status |
|---|---|---|---|
| Brian2 | CeCILL 2.1 | Optional reference extra (E1 reference engine) | planned |
| Brian2CUDA | GPL-3.0 | Optional, separately installed | optional |
| navis | GPL-3.0 | Optional, separately installed | optional |
| flybrains | GPL-3.0 [verify] | Optional, separately installed | optional |
| graph-tool | LGPLv3 | Test cross-check, used unmodified as installed library | optional |
| DR-SPAAM | GPL-3.0 | Runs as its own ROS 2 node | optional |
| Eon harness | GPL-2.0-or-later | Optional, separately installed | optional |
| Ultralytics package (detectors, tracker if taken from it) | AGPL-3.0 | Own process, never vendored; its nano model is AGPL-3.0 | optional |
| BANC pipeline code (`banc`, `bancr`) | GPL-3.0 | Fetched at build time | optional |

## Proprietary runtimes

| Item | Licence | Treatment | Status |
|---|---|---|---|
| Isaac Sim | Apache-2.0 plus the NVIDIA Isaac Sim Additional Software and Materials License | Images containing the Kit runtime never go to a public registry. `OMNI_KIT_ACCEPT_EULA=YES` bypasses the prompt without accepting the licence: it is read and accepted for UGent before any headless campaign. | planned |
| ZED SDK | Proprietary EULA | Installed from the vendor; EULA text read before release [verify] | planned |
| JetPack, TensorRT | NVIDIA licence | Installed from the vendor | planned |

## Datasets

| Item | Licence | Treatment | Status |
|---|---|---|---|
| male-cns v1.0 (flat connectome; neuPrint `male-cns:v1.0`) | CC-BY 4.0 | Fetched by script, hashed, never in git; attribution in README and papers; the test fixture (a subgraph under 5 MB) carries attribution | in use: fixture subgraph committed in `tests/fixtures/malecns_v1.0_subgraph/`, attribution and modification statement in `tests/fixtures/README.md` |
| FlyWire FAFB v783 | CC-BY 4.0 (not CC-BY-NC); flywire.ai terms checked before release [verify] | Fetched by script, never in git | planned |
| BANC v888 | CC-BY | Fetched by script, never in git | optional |
| eyemap_T4 (`reiserlab`) | GPL-3.0 | Fetched at build time; derived tables regenerated at run time, never committed [verify: licence position of derived tables] | planned |
| Male optic lobe data and code (`reiserlab`) | [verify] | Cross-check only | optional |
| Medulla column assignments | [verify] | Fetched by script | planned |
| JRDB | CC BY-NC-SA 3.0 | Evaluation only; no redistribution of data or derived annotations | optional |
| FROG | [verify] | Fetched by script, not committed until terms are read | optional |
| Our recordings | Release licence set after the DPIA and the publication clearance | Personal data in phases 2 and 3; not in git | planned |

## Pretrained weights (fetched by script, pinned by SHA-256, never in git)

| Item | Licence | Treatment | Status |
|---|---|---|---|
| flyvis pretrained ensemble (50 models) | MIT | Members fixed in WP3 and hashed with the input map | planned |
| DINOv2-small (ViT-S/14) | [verify: code and weights] | Not committed until terms are read | planned |
| ViNT or NoMaD checkpoints | [verify] | Not committed until terms are read | optional |
| DR-SPAAM checkpoints | [verify] | Not committed until terms are read | optional |

## Assets

| Item | Licence | Treatment | Status |
|---|---|---|---|
| Isaac Sim assets | NVIDIA materials licence | Never redistributed in the repository | planned |
| Pet assets (rigged dog and cat, Paper C) | Marketplace licences [verify] | Never redistributed | optional |
| Platform calibration and body masks | Not ours to publish | Encrypted storage; released only with the platform owner's written clearance | in use |
| Base URDF (`sim/assets/base/base.urdf`: the navigating base and its sensors, primitive geometry) | Released with the platform owner's agreement | In the repository | in use |

## Project licences

Code: Apache-2.0 (`LICENSE`), the PI's provisional choice per docs/06 section 7. Docs, figures and
benchmark data: CC-BY 4.0 (`LICENSE-docs`).
