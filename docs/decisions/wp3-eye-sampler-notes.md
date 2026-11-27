# WP3 record: eye sampler, measured coverage and interpretations of docs/05

Status: recorded 2026-10-07 (sprint 3, task 2). docs/05 sections 2.1 to 2.6 and 2.8, docs/06 section 5
(goldens). Code: `flybrain/frontend/eye_sampler/`. Measurements from
`python -m flybrain.frontend.eye_sampler.report` (run eye-sampler-20261007T134542, MLflow experiment
paperA-WP3-eye-sampler, run 46a2334b76b347d5a94218bb5f9bff02; figures in
data/figures/eye_sampler/eye-sampler-20261007T134542/). Open items for the PI at the end.

## What exists

| Module | Content |
|---|---|
| `camera.py` | OpenCV fisheye (equidistant) model: project, unproject (bisection on the monotonic range), pixel rays, pixel solid angles, area-downsampled intrinsics; C01 to C04 poses in `base_link`; `eye_origin`; calibration hash; a unit test checks the poses against the base URDF |
| `directions.py` | per-eye column directions, eyes ordered (R, L): from the eye map at run time, or an analytic placeholder for CI |
| `rdata.py` | safe reader for the eye map's `.RData` files (R serialisation parsed as data, nothing evaluated) |
| `sampler.py` | nearest-camera assignment with the seam feather, 88 deg cut, body-mask hook, kernel, per-camera sparse W, coverage, hash, `sample(frames)`, save and load (npz without pickle plus JSON), cache under data/derived/eye_sampler/<key>/, camera-drop variants (`SamplerParams(dropped=...)`) |
| `render.py` | scenes as functions of direction rendered through the fisheye model with sub-pixel supersampling; equirectangular panoramas, point sources, band-limited random textures, rotations |
| `report.py` | the measurements below, coverage and sample figures (light and dark), MLflow run with run card |

Use: `sm = build_sampler()` (or `cached_sampler()`), then `sm.sample(frames)` with frames (4, 150, 240),
(T, 4, 150, 240), full-resolution (4, 1200, 1920) frames (area-downsampled by 8 first) or a dict by
camera id; it returns (2, 721) or (T, 2, 721), eye R first, flyvis column order. Body masks:
`base_cameras()[k].with_mask(bool_image)`, True = robot pixel; the placeholder is all-visible.

## Camera model and geometry

- Seed intrinsics (docs/05 2.1): 1920 x 1200, f = 460 px, principal point (960, 600),
  k = (0.07, 0.0061, -0.0018, -0.00037). Sampler image 240 x 150: f = 57.5 px, principal point
  (119.5625, 74.5625), 0.996 deg per pixel at the centre (docs/05: "about 1.0 deg").
- Field of the seed model at the frame edges: 201.5 x 135.6 deg (datasheet 204 x 137). The lens law is
  monotonic up to 122 deg off axis; the 92 corner pixels beyond it have no ray (weight 0).
- Poses (base URDF): front faces C01 (0.3248, 0, 0.246), C02 (-0.3338, 0, 0.246), C03 (0,
  0.2838, 0.246), C04 (0, -0.2838, 0.246) m; yaw 0, pi, pi/2, -pi/2; roll and pitch 0 (image-up = +z,
  assumptions.yaml camera_image_roll until a calibration image). Image plane 5.8 mm behind the front
  face. `eye_origin` = (-0.00225, 0, 0.246) m (docs/05 rounds to -0.002).
- Cache: W is cached by (calibration hash, directions hash, parameters including `SAMPLER_VERSION`,
  now `eye_sampler/2`); the version must be bumped whenever the code would change W for the same inputs.
- Rays are directions only; scenes are at infinity, so parallax (docs/05 2.6) is not modelled yet.

## Viewing directions

- Eye map `reiserlab/eyemap_T4` at 99d2a431, micro-CT eye 20240701: 1,709 ommatidia, 852 in the right
  eye. Directions are `ucl_rot_sm` (lens minus cone, smoothed, head frame x front, y left, z up, equator
  plane from the UP and DOWN cone labels) in lens order; hex indices (p, q) are `ind_xy_right`
  (`reghex`, v = p + q dorsal). Read with the safe reader; nothing derived is written outside data/.
- Anchor: the origin ommatidium is, among ommatidia within half an inter-ommatidial angle of elevation
  0, the one at the median azimuth (it lies at azimuth -61.9 deg, elevation -1.7 deg). Lattice
  orientation: flyvis +x is anterior and +y dorsal (T4a prefers 180 deg, T4c 90 deg in flyvis' frame,
  docs/decisions/wp1-flyvis-pin.md), so flyvis step +u (down) = -(e_A + e_P) and +v (anterior-down) =
  -e_P, with e_A and e_P the eye map's up-anterior and up-posterior hex steps, oriented from the measured
  directions (both orientation checks are asserted at load).
- Result: 673 of 721 flyvis columns get an ommatidium (azimuth -148 to +6 deg, elevation -76 to +67
  deg for the right eye); 48 columns have none and stay grey; 179 ommatidia lie outside flyvis' hex
  radius and stay unsampled. Neighbouring columns lie 4.4 deg apart at the origin.
- Left eye = right eye mirrored in the x-z plane (y -> -y), so both eyes share one anchor and the
  counts below are equal per eye.
- Analytic placeholder (CI, no GPL data): flyvis planar degrees (5.8 deg per column) on an azimuthal
  equidistant map around azimuth -70 deg, elevation 0; all 721 columns valid.

## Kernel and assignment (parameters used)

| Parameter | Value |
|---|---|
| FWHM | 5 deg (docs/05 [verify: value]); sigma = 2.123 deg; 7.7 to 9.5 deg are `SamplerParams(fwhm_deg=...)` variants |
| Kernel cut | 3 sigma = 6.37 deg |
| Pixel weight | Omega_i m_i a_ck exp(-angle^2 / 2 sigma^2), Omega_i from the four unprojected pixel corners |
| Normalisation | joint over cameras, as in docs/05: p_c = sum w Y / sum w |
| Coverage | kernel mass sum_i w_ci over K0, the kernel integrated over the 3-sigma cap (8.53e-3 sr); covered if >= 0.5 |
| Assignment | nearest boresight; feather between the nearest and second-nearest boresight |
| Feather | raised cosine over +/-5 deg of the seam great circle (equidistant from both boresights): a = (1 + sin(pi d / 10 deg)) / 2 for the nearer camera, 1 - a for the other |
| Cut | m_i = 0 beyond 88 deg off the boresight, on the body mask, and where the lens law has no ray |
| Grey | 0.5 (flyvis_wrapper GREY) for uncovered columns and columns without a direction |

Pixels per column: median 131 within 15 deg of a boresight (docs/05: "about 130"), median 360 to 373
in the feather (both cameras, and fisheye pixels subtend less towards the edge), at most 470.

## Measured coverage (before the body mask; placeholder masks are all-visible)

| Quantity | Value |
|---|---|
| Half-coverage elevation at the boresights | +67.9 / -67.8 deg (docs/05 2.6: about +/-68) |
| Half-coverage elevation at the seams (45 deg) | +63.2 / -63.0 deg (docs/05: about +/-63) |
| Covered columns, eye map | **661 of 721 per eye, 1,322 of 1,442** (673 with a direction; the 12 lost lie below -66.6 deg) |
| Covered elevation, eye map | -66.6 to +66.7 deg |
| Covered columns by camera, eye R (eye map) | C01 243, C04 402, C02 16 (the eye reaches azimuth -148 deg); 91 feathered per eye |
| Covered columns, analytic placeholder | 669 of 721 per eye |
| Largest off-boresight angle used | 75.1 deg (eye map), 76.6 deg (analytic): the 88 deg cut binds only when a camera is lost |
| Lost C01 (docs/05 2.8) | blind wedge -2.30 to +2.35 deg azimuth at the horizon (docs/05: about +/-2 deg) |
| W hash, analytic directions | 15adcda5ca04c1b3ee174b7c10a2393ed3b67da69015faec39bb669024becb17 |

The covered count after masking is pending the WP0 mask images; with a mask the same report gives
`coverage` (masked) and `coverage_unmasked`.

## Goldens (tests/golden/test_eye_sampler.py), on both direction sets

1. A point source (0.5 deg Gaussian) at a column's direction peaks at that column in 18 (analytic) and
   14 (eye map) covered target columns across all four cameras, seams, high and low elevations; next highest
   below half.
2. A band-limited random scene rotated by the rotation that takes a column onto its neighbour (steps +v
   and -u, five patches per eye) moves the local pattern by one column: correlation > 0.99 (analytic) or
   > 0.97 (eye map, a less regular lattice), RMS error under 0.2 (analytic) or 0.4 (eye map) of the
   unshifted error, median ratio under 0.2.
3. Seams: a_ck sums to 1; every column within 40 deg of the horizon, feathered ones included, has kernel
   mass 1 +/- 0.01 of a full kernel (a gap would fall towards 0, a double count rise towards 2); a linear
   luminance ramp is reproduced within 0.003 across the seams.
4. No W entry lies beyond 88 deg off its boresight, also with C01 lost (where C03 and C04 reach the cut).
5. Body-masked pixels have zero weight, changing them changes nothing, and an all-masked camera sends its
   unfeathered columns to grey.
6. Half-coverage elevation 67 to 69 deg at the boresights and 62 to 64 deg at the seams; covered columns
   equal per eye and at least 600.
7. Stored values (analytic only, `goldens/eye_sampler/analytic.json`, 36 KB): direction and calibration
   hashes, nnz per camera, covered mask, the 1,442 columns of a fixed scene (atol 1e-9). The W hash is
   stored for information, not asserted, since floating-point libraries may differ across machines.
   Regenerate with `FLYBRAIN_REGENERATE_GOLDENS=1`.

## Interpretations of docs/05 made here

1. **Angles beyond 90 deg.** OpenCV's fisheye code computes theta = atan(r) and fails behind the image
   plane; the lens reaches 102 deg, so theta = atan2(sqrt(x^2 + y^2), z) is used (as a renderer must).
2. **Downsampled principal point.** "Area-downsampled by 8" with OpenCV pixel-centre coordinates gives
   c' = (c + 0.5) / 8 - 0.5 = (119.5625, 74.5625), not (120, 75).
3. **Seam feather.** "Cosine feather over +/-5 deg around each seam" is read as a raised-cosine ramp in
   the signed angle to the seam great circle between the nearest and second-nearest boresights, so the
   two weights sum to 1; off the horizon this is the angle to the bisecting plane, not to azimuth 45 deg.
4. **Normalisation.** docs/05's single ratio normalises jointly over both cameras in the feather; with
   Omega_i each camera's kernel mass is its solid-angle integral, so this equals the a-weighted
   cross-fade (checked: mass 1 +/- 0.01 at the seams).
5. **"Less than half covered".** Read as kernel mass (with Omega_i, a_ck and m_i) under half that of a
   full kernel over the 3-sigma cap. This reproduces docs/05 2.6's +/-68 and +/-63 deg limits.
6. **Kernel at pixel centres.** The angle is taken to the pixel-centre ray; no sub-pixel integration of
   the kernel.
7. **Anchor.** "Anchored on its equator row and central meridian" is read as the ommatidium nearest the
   equator at the median azimuth of the equatorial ommatidia; flyvis axes oriented by T4 preferred
   directions. The acceptance check against male-cns T4 dendrite orientations (docs/05 2.2) is not done
   here.
8. **Columns without an ommatidium** (48 per eye) are treated as uncovered (grey), the same as the
   docs/05 rule for male-cns columns far from any flyvis column.
9. **Left eye.** The measured right eye mirrored (docs/05 1.1, "eye_L mirrors eye_R"), not the eye map's
   own left eye (857 ommatidia), so the two eyes are exactly symmetric.
10. **Body mask is not reassignment.** A masked pixel gets weight 0; its column is not handed to another
    camera (only a lost camera does that, docs/05 2.8), so a mostly masked column goes grey.
11. **Camera loss.** `dropped` reassigns columns over the remaining cameras with the same feather rule;
    between the two cameras flanking a lost one the "seam" is the great circle through the lost
    boresight.
12. **Luminance.** `sample` takes linear luminance Y per pixel; the Rh1 weighting, the 1 s frame-mean
    adaptation and scaling to flyvis' input range (docs/05 2.4) are not part of W.

## Open for the PI

- **Eye-map anchor and lattice match.** The anchor rule (item 7) leaves 48 flyvis columns without an
  ommatidium and 179 ommatidia unused. A different centre (for example the centroid of the hex indices,
  or a fit maximising matched columns) would change which ones; the 15 deg T4-orientation check of
  docs/05 2.2 should decide.
- **Left eye.** Mirror of the measured right eye (current) or the eye map's measured left eye.
- **FWHM 5 deg** remains [verify]; variants are one parameter.
- **Datasheet versus seed model field** (204 x 137 vs 201.5 x 135.6 deg): resolved by the on-robot
  calibration.

## Handoff

- Gate (a) agent: `render(scene_fn, supersample=3)` gives the four 240 x 150 images of any scene
  defined on directions (gratings: a function of azimuth and elevation); `cached_sampler().sample(...)`
  maps them to (2, 721). Moving stimuli: render per frame; rays are cached per (model, supersample).
- Input-map agent: `SamplerMatrix.sha256()` (W), `calibration_sha256(cameras)` and
  `EyeDirections.sha256()` are the hashes; W, the calibration and the masks belong to the calibration
  part, directions to the anatomical part. The eye-map directions and their W are cached under
  data/derived/eye_sampler/ and must be regenerated, not committed.
- Still to do in WP3: measured body masks (WP0 images), coverage after masking, parallax and seam-wedge
  errors against distance (docs/05 2.6), the luminance stage (2.4), male-cns column directions (2.2).
