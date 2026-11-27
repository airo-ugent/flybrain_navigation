# WP0 record: data sources, versions and hashes

Status: recorded 2026-10-07 (docs/06 section 4.1; docs/06 section 8, WP0 item "Data fetch and
manifests"). Facts and the fetch choices made in sprint 1; open items for the PI at the end.

## How the data are fetched

- `scripts/fetch_data.py DATASET` (standard library, curl and git only; run with `python3 -I`)
  downloads into `data/raw/<dataset>/<version>/` (`data/` symlinks to `~/data/flybrain/`) and writes
  `data/manifests/<dataset>.yaml`: source, URL, version or commit, licence, fetch date and host, and
  per file the URL, size, SHA-256 and the upstream checksum where one is published.
- Idempotent: complete files are not downloaded again but are re-hashed; partial files resume. Once a
  manifest exists it is the pin: a later run fetches the same files, URLs and commits and stops on
  any size or SHA-256 difference. `--refresh` re-resolves upstream and should be a dated decision.
- `scripts/verify_hashes.py [MANIFEST ...]` re-checks sizes and SHA-256 (`--quick`: sizes only);
  exit 1 on any mismatch. Per docs/06 the manifests are committed once a second machine agrees.
- Downloads are untrusted data: nothing in them is executed or imported by the fetch. Git clones run
  with hooks disabled and LFS smudge off (neither repository uses LFS).

## Sources

| Dataset | Exact source | Version or commit | Size fetched | Licence | Hash status |
|---|---|---|---|---|---|
| male-cns flat connectome | `https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/<file>` (public bucket `gs://flyem-male-cns`, listed through the GCS JSON API) | v1.0; objects dated 2026-06-03 (neurotransmitter tables 2026-06-08) | 10 files, 18.3 GB (prefix total 31.3 GB) | CC-BY 4.0 | GCS publishes an MD5 per object; each file is checked against it and its SHA-256 recorded. Manifest `data/manifests/male-cns.yaml`; `verify_hashes.py`: 10/10 |
| FlyWire FAFB | Zenodo record 10676866, doi:10.5281/zenodo.10676866, `https://zenodo.org/api/records/10676866/files/<file>/content` | v783 (record version 783.0, published 2024-06-02; the only version of the record) | 4 files, 1.1 GB (record total 10.6 GB) | CC-BY 4.0 (record metadata) | Zenodo publishes an MD5 per file; checked, SHA-256 recorded. Manifest `data/manifests/flywire.yaml`; `verify_hashes.py`: 4/4 |
| flyvis pretrained ensemble | `TuragaLab/flyvis` tag `v1.2.0` (commit `92b3845cc426dd309a1a0e1b3890156c42e14021`, released 2026-08-06, the newest release); archives on the Google Drive folder `15_8gPaVVJV6wGAspwkrdN8r-2NxMY4Kj`, fetched through the Drive API v3 exactly as `flyvis_cli/download_pretrained_models.py` does | v1.2.0; `results_pretrained_models.zip` dated 2024-10-15 | 3 files, 3.6 MB: `results_pretrained_models.zip` 3,417,042 B (353 entries, one ensemble `results/flow/0000`), `results_umap_and_clustering.zip` 149,056 B, `license.txt` | MIT | SHA-256 matches both the Drive metadata and the checksums hard-coded in the flyvis source (`71c78d40...281db1`, `6300ec1e...aa9b19`). `verify_hashes.py`: 3/3 |
| Eye map | `https://github.com/reiserlab/eyemap_T4`, default branch `main` | commit `99d2a43123db636cedb55af9ff31a59657e7d17e` (last push 2025-07-09) | 76 tracked files, 64.3 MB (includes `data/eyemap.RData`, `data/microCT/20240701_position/lens.csv` and `cone.csv`) | GPL-3.0 | SHA-256 per tracked file in `data/manifests/eyemap_T4.yaml`; `verify_hashes.py`: 76/76 |
| Shiu model code | `https://github.com/philshiu/Drosophila_brain_model`, default branch `main` | commit `91bdd1e7dcf193f3e7ca5a8933497fcef63b7960` (last push 2024-09-14) | 19 tracked files, 197.1 MB (includes `Connectivity_783.parquet`, `Completeness_783.csv` and the v630 tables) | MIT | SHA-256 per tracked file in `data/manifests/shiu_model.yaml`; `verify_hashes.py`: 19/19 |

Download status at recording: all five sources complete. male-cns and FlyWire were fetched in
detached tmux sessions (`fetch-male-cns`, `fetch-flywire`; logs `~/data/flybrain/logs/`), every file
passed the upstream MD5 check, and `python3 -I scripts/verify_hashes.py` reports 10/10 (male-cns),
4/4 (flywire), 3/3 (flyvis), 76/76 (eyemap_T4) and 19/19 (shiu_model) files matching by SHA-256
on mammoet, 2026-10-07.

### Files per source

male-cns v1.0, fetched (all flat-connectome tables except `syn-points`, per docs/06 4.1; the total
is far below the 150 GB threshold, so nothing else was dropped):
`body-annotations-...-minconf-0.5` (14.5 MB), `body-neurotransmitters` (43.3 MB), `body-stats-...`
(778.1 MB), `connectome-weights-...-minconf-0.5` (1.1 GB) and its `-significant-only` (502.2 MB) and
`-traced-only` (508.0 MB) variants, `syn-partners-...` (6.8 GB) and its `-significant-only` and
`-traced-only` variants (3.0 GB each), `tbar-neurotransmitters` (2.7 GB). Not fetched:
`syn-points-male-cns-v1.0-minconf-0.5.feather` (13.1 GB), needed only for column mapping (WP3).
docs/02 lists connectome-weights at 1.1 GB, body-annotations 13 MB and syn-partners 6.8 GB; the bucket
also holds the significant-only and traced-only variants, which docs/02 does not list.

FlyWire v783, fetched: `proofread_connections_783.feather` (852.0 MB), `proofread_root_ids_783.npy`
(1.1 MB), `per_neuron_neuropil_count_pre_783.feather` (16.9 MB), `per_neuron_neuropil_count_post_783.feather`
(233.8 MB). Not fetched: `flywire_synapses_783.feather` (9.5 GB, synapse level, no loader needs it;
`fetch_data.py` can include it by a one-line change).

flyvis: the Drive folder is the package's own first-use download route. The Drive API key that
flyvis ships in `flyvis_cli/download_pretrained_models.py` is read from that file at the pinned
commit when fetching and is not stored in this repository. The archives are kept as fetched; the
front-end code unpacks `results_pretrained_models.zip` (paths checked: no absolute or `..` entries).

## Notes for the consumers

- E1 engine agent: the Shiu repository carries its own FlyWire tables (`Connectivity_783.parquet`,
  `Completeness_783.csv`), derived from FlyWire v783, so the E1 smoke test can run on them; a check
  against the Zenodo `proofread_connections_783.feather` is cheap. It also contains
  `sez_neurons.pickle`: never unpickle it (unpickling runs code); read the same information from the
  notebooks as text or rebuild it. Run the Shiu code only as the engine task decides, not from inside
  `data/raw`.
- GPL-3.0 eye map: tables derived from eyemap_T4 are regenerated at run time and never committed
  (docs/06). The repository is R (`.RData`, `renv.lock`); reading `.RData` needs R or pyreadr (docs/02).

## Open decisions for the PI

1. FlyWire neuron annotations and classification are not in Zenodo record 10676866 (it holds
   connections, root ids, neuropil counts and synapses only). docs/02 needs them for N7 (cell types,
   `super_class`, side) from the FlyWire annotations [@schlegel2024wholebrain]. Candidate sources,
   none fetched: the Codex download (`classification.csv.gz`, FlyWire terms, login required [verify]),
   or the `flyconnectome/flywire_annotations` GitHub repository at a pinned commit [verify: licence].
   This is a WP1 need, not a sprint 1 blocker; E1 uses the Shiu tables.
2. Whether to keep the male-cns `syn-partners` tables (12.8 GB together) on the NVMe. The simulator
   needs only connectome-weights and body-annotations (about 1.2 GB, docs/02); syn-partners was
   fetched because the task asked for all flat-connectome tables. Which connectome-weights variant
   (all, significant-only, traced-only) is the substrate is a WP1 decision for docs/05.
3. flyvis: the release (v1.2.0) is newer than the ensemble archive (2024-10-15). The manifest pins
   the archive by SHA-256; the Python package version to pin in pyproject.toml is v1.2.0 unless the
   front-end work finds a reason otherwise.
4. Second-machine hash agreement (docs/06) is still to do; until then the manifests are first-machine
   records.
