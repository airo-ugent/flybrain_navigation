# Datasheet: real replay benchmark (C3) — skeleton

Status: skeleton (sprint 9). Every number below is a target from the plan (docs/04 E4, docs/06 section
4.4) until the phase 1 recordings exist; `[verify]` marks what must be measured, cleared or decided
before release. The only data scored so far is the simulated stand-in (`benchmark/reference/`), which
is not this benchmark. Nothing here may show the platform's photos, dimensions or sensor layout before
the platform owner's written clearance [verify: clearance].

## Motivation

- **Purpose.** Rank feature substrates (connectome-constrained cores, their structural nulls, reservoirs
  and conventional encoders) by the information about obstacle-attributable commands they retain after
  refit, nominally and under held-out sensor degradations, on real robot sensor streams.
- **Created by** the project team for Paper A; DOI on Zenodo at the Paper A preprint [verify: DOI].
- **Funding** [verify].

## Composition

- **Instances.** Streams: one recorded course (a scene block) under one condition. A scene block is one
  course run through one clutter arrangement; folds and bootstraps resample whole blocks.
- **Size.** Target at least 3 h of phase 1 recordings, at least 20 scene blocks per condition (nominal
  1 h; lighting change, held-out zone and H2 scenes 0.5 h each), two building zones [verify: actual
  size, stated at release].
- **Per stream** (`benchmark/schema.py`): downsampled raw frames per base fisheye (240 x 150, area-
  downsampled by 8 from 1920 x 1200); the 1,442 compound-eye column samples in the eye frame; range
  sectors S0 to S7 from lidar (and sonar [verify: sonar interface]); odometry and twist; IMU [verify:
  not yet in the schema]; the waypoint stream (carrot features f_c); teacher labels y, y_free,
  e = y − y_free, ĝ and the H1 target e⊥.
- **Clutter-free re-drives** of every course (same trajectory, movable clutter removed, walls and fixed
  furniture kept, same lighting), in the same formats, for the ego-corrected statistic I − I_ego
  (docs/04 section 1.9 item 7c).
- **Scenes** hold static obstacles only that cross the scan plane, no glass, no people (phase 1 has no
  people by design) [verify: final scene list].
- **Calibration shipped** [verify: which]: if cleared, the per-camera pixel-to-column sampling matrix W
  in place of extrinsics; otherwise none, and the column samples are the only eye-frame data.
- **Frozen interface**: the anatomical input-map hash with the script that rebuilds the map from public
  sources; eye-map-derived content is rebuilt by the user from eyemap_T4 [verify: licence position of
  derived tables and column samples].
- **Reference instances**: generator version and seed of every shipped null instance with its scores
  (`nulls.yaml`), K = 99 per rung [verify: rungs shipped].
- **Confidential or personal data.** None by design; any frame showing a bystander is deleted
  [verify: DPIA, deletion log].

## Splits

`benchmark/splits.py`, one YAML per split (`schema.Split`): whole scene blocks per part with a
registered seed.

- **pilot**: the designated pilot session (D2 only; never scored for a confirmatory result).
- **main**: the scored blocks for nominal and every condition but T4.8.
- **zone**: every block of the held-out building zone; only T4.8 (out-of-distribution texture) is scored
  there, and the zone never enters pilot or main.
- **seen** (T4.S: frame loss up to 200 ms; persistent loss of the left, right or rear camera) versus
  **held out** (T4.1 to T4.3 camera loss applied in the eye sampler and checked against physical
  covers, T4.7 a recorded lighting state, T4.8 the held-out zone) [design: docs/04 section 1.7].

## Collection

- **Platform**: [ROBOT NAME], a holonomic base [verify: wording cleared]; four base fisheyes at
  1920 x 1200 and 60 fps [verify: capture route], two safety laser scanners, sonars, odometry, AMCL pose.
- **Driver**: the frozen MPPI teacher with DART-style action noise (Gaussian, 20% of the command range
  [design]); lidar-plane occupancy and the carrot only (no agents on these courses).
- **Period**: phase 1, by mid-March 2027 [verify]. Ethics phase 1 [verify: approval reference].

## Preprocessing

- Frames area-downsampled by 8; column samples by the frozen eye sampler (docs/05 section 2.3) after
  luminance adaptation [verify: luminance weights].
- Labels offline from the logged streams (docs/04 sections 1.5 and 1.6); ĝ cross-fitted over scene-block
  folds and frozen [verify: g_hat rule].
- Label lag ℓ from E1 [verify]; stream rate [verify: 50 Hz control period or the camera rate].

## Uses

- **Scorer** (`benchmark/scorer.py`, CPU): a substrate hands in one feature matrix per stream; RO-lin with
  nested scene-blocked CV (5 outer, 4 inner folds, 17 log-spaced λ) gives I per condition, I_ego on the
  re-drives, I_nom and I_deg; each statistic is ranked against the shipped instances per rung
  (p = (1 + #{s_k ≥ s_0}) / (K + 1)). To add before release: the registered nominal adjustment, low-rank
  cross-modal transfer and robustness without refit (docs/06 section 4.4).
- **Not for**: claims about people or dynamic agents (static obstacles only), closed-loop performance, or
  re-identifying any place or person.

## Distribution

- Zenodo with a DOI at the Paper A preprint; CC-BY 4.0 recommended [verify: PI and UGent tech transfer].
- Withheld: full-resolution frames, phase 2 and 3 recordings, the calibration part of the input map, twin
  assets.
- Requires the platform owner's written clearance for data, photos, videos, dimensions and sensor layout
  shown [verify].

## Maintenance

- Maintainer: Francis wyffels [verify: ORCID]; versioned releases on Zenodo; errata in the repository.
