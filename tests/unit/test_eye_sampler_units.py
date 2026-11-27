"""Eye sampler units: fisheye model, poses, R-data reader, assignment, W persistence (docs/05 2.1 to 2.3)."""

from __future__ import annotations

import gzip
import struct

import numpy as np
import pytest

from flybrain.frontend.eye_sampler import (
    CAMERA_IDS,
    FisheyeModel,
    SamplerMatrix,
    SamplerParams,
    analytic_directions,
    area_downsample,
    assignment,
    base_cameras,
    build_sampler,
    eye_origin,
    eyemap_available,
    eyemap_directions,
    sph,
)
from flybrain.frontend.eye_sampler.rdata import RDataError, as_float, read_rdata
from flybrain.frontend.eye_sampler.sampler import angle_between, fwhm_to_sigma, kernel_full_mass

# -- fisheye model ---------------------------------------------------------------------------------


def test_seed_intrinsics_and_sampler_resolution():
    full = FisheyeModel.zed_x_one_s()
    assert (full.width, full.height, full.f) == (1920, 1200, 460.0)
    m = full.downsampled(8)
    assert (m.width, m.height) == (240, 150)
    assert m.f == pytest.approx(57.5)
    assert (m.cx, m.cy) == pytest.approx((119.5625, 74.5625))
    # about 1.0 deg per pixel at the image centre (docs/05 2.3)
    ray0 = m.unproject(np.array(m.cx), np.array(m.cy))
    ray1 = m.unproject(np.array(m.cx + 1.0), np.array(m.cy))
    assert np.degrees(angle_between(ray0, ray1)) == pytest.approx(1.0, abs=0.01)


def test_project_unproject_round_trip_beyond_90_deg():
    m = FisheyeModel.zed_x_one_s().downsampled(8)
    rng = np.random.default_rng(0)
    theta = np.radians(rng.uniform(0, 100, 2000))
    phi = rng.uniform(-np.pi, np.pi, 2000)
    rays = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=1)
    u, v = m.project(rays)
    back = m.unproject(u, v)
    assert np.max(angle_between(back, rays)) < 1e-10
    uu, vv = m.pixel_grid()
    r = m.pixel_rays()
    ok = ~np.isnan(r).any(axis=-1)
    pu, pv = m.project(r[ok])
    assert np.max(np.hypot(pu - uu[ok], pv - vv[ok])) < 1e-8


def test_field_of_view_matches_datasheet():
    m = FisheyeModel.zed_x_one_s()
    # Datasheet 204 x 137 deg; the seed distortion gives 201.5 x 135.6 deg at the frame edges
    horiz = np.degrees(np.arccos(m.unproject(np.array(-0.5), np.array(m.cy))[2]))
    vert = np.degrees(np.arccos(m.unproject(np.array(m.cx), np.array(-0.5))[2]))
    assert horiz == pytest.approx(102.0, abs=2.0)
    assert vert == pytest.approx(68.5, abs=1.5)


def test_pixel_solid_angles_add_up():
    m = FisheyeModel.zed_x_one_s().downsampled(8)
    om = m.pixel_solid_angles()
    assert np.degrees(np.sqrt(om[75, 120])) == pytest.approx(1.0, abs=0.01)
    # pixels within 60 deg of the axis tile the 60 deg cap
    r = m.pixel_rays()
    inside = np.nan_to_num(r[..., 2], nan=-1) >= np.cos(np.radians(60))
    cap = 2 * np.pi * (1 - np.cos(np.radians(60)))
    assert om[inside].sum() == pytest.approx(cap, rel=0.01)


def test_poses_and_eye_origin():
    cams = base_cameras()
    assert tuple(c.cam_id for c in cams) == CAMERA_IDS
    expected = {"C01": (1, 0, 0), "C02": (-1, 0, 0), "C03": (0, 1, 0), "C04": (0, -1, 0)}
    for c in cams:
        np.testing.assert_allclose(c.boresight, expected[c.cam_id], atol=1e-12)
        # optical x right, y down: image-up is +z (roll 0)
        np.testing.assert_allclose(-c.R_base_optical[:, 1], (0, 0, 1), atol=1e-12)
        np.testing.assert_allclose(c.R_base_optical.T @ c.R_base_optical, np.eye(3), atol=1e-12)
        assert np.linalg.det(c.R_base_optical) == pytest.approx(1.0)
        assert np.linalg.norm(c.front_face - c.image_plane) == pytest.approx(0.0058)
    np.testing.assert_allclose(eye_origin(cams), (-0.002, 0.0, 0.246), atol=5e-4)
    # a ray to the left (+y) lands left of centre in the front camera
    u, v = cams[0].project_dirs(sph(np.array(10.0), np.array(5.0)))
    assert u < cams[0].model.cx and v < cams[0].model.cy


# -- R data reader ---------------------------------------------------------------------------------


def _xdr_int(i: int) -> bytes:
    return struct.pack(">i", i)


def _charsxp(s: str) -> bytes:
    b = s.encode()
    return _xdr_int(9 | (0x40 << 12)) + _xdr_int(len(b)) + b


def _sym(s: str) -> bytes:
    return _xdr_int(1) + _charsxp(s)


def _rdata_blob() -> bytes:
    # list(m = matrix(1:6 as double, 2, 3), k = c(1L, NA, 3L)) saved with save()
    real = _xdr_int(14 | (1 << 9)) + _xdr_int(6) + struct.pack(">6d", *range(1, 7))
    dim_attr = _xdr_int(2 | (1 << 10)) + _sym("dim") + _xdr_int(13) + _xdr_int(2) + _xdr_int(2) + _xdr_int(3)
    dim_attr += _xdr_int(254)
    ints = _xdr_int(13) + _xdr_int(3) + _xdr_int(1) + _xdr_int(-(2**31)) + _xdr_int(3)
    body = _xdr_int(2 | (1 << 10)) + _sym("m") + real + dim_attr
    body += _xdr_int(2 | (1 << 10)) + _sym("k") + ints + _xdr_int(254)
    head = b"RDX3\nX\n" + _xdr_int(3) + _xdr_int(0x040401) + _xdr_int(0x030500) + _xdr_int(5) + b"UTF-8"
    return gzip.compress(head + body)


def test_rdata_reader_reads_matrix_and_na(tmp_path):
    p = tmp_path / "x.RData"
    p.write_bytes(_rdata_blob())
    d = read_rdata(p)
    assert set(d) == {"m", "k"}
    np.testing.assert_array_equal(d["m"].array(), np.arange(1, 7, dtype=float).reshape(2, 3, order="F"))
    k = as_float(d["k"])
    assert k[0] == 1 and np.isnan(k[1]) and k[2] == 3


def test_rdata_reader_rejects_other_files(tmp_path):
    p = tmp_path / "x.RData"
    p.write_bytes(gzip.compress(b"not R data"))
    with pytest.raises(RDataError):
        read_rdata(p)
    p.write_bytes(gzip.compress(gzip.decompress(_rdata_blob())[:-6]))  # truncated
    with pytest.raises(RDataError):
        read_rdata(p)


# -- directions ------------------------------------------------------------------------------------


def test_analytic_directions_orientation():
    d = analytic_directions()
    assert d.dirs.shape == (2, 721, 3) and d.valid.all()
    np.testing.assert_allclose(np.linalg.norm(d.dirs, axis=-1), 1.0)
    az, el = d.azimuth_elevation_deg()
    c = d.lattice.central_index
    assert az[0, c] == pytest.approx(-70.0) and el[0, c] == pytest.approx(0.0, abs=1e-9)
    # +x (anterior) of the flyvis lattice is towards the front; +y is up; left eye mirrors right
    j_ant = d.lattice.index_of(np.array([-1]), np.array([2]))[0]
    j_up = d.lattice.index_of(np.array([-1]), np.array([0]))[0]
    assert az[0, j_ant] > az[0, c] and el[0, j_up] > el[0, c]
    np.testing.assert_allclose(d.dirs[1] * (1, -1, 1), d.dirs[0])


@pytest.mark.skipif(not eyemap_available(), reason="eye map not downloaded (GPL-3.0, fetched at run time)")
def test_eyemap_directions_properties():
    d = eyemap_directions()
    az, el = d.azimuth_elevation_deg()
    v = d.valid[0]
    assert 600 <= v.sum() <= 721
    assert np.all(az[0, v] < 30) and np.median(az[0, v]) < -45  # right eye looks right
    c = d.lattice.central_index
    assert v[c] and abs(el[0, c]) < 3.0
    j_ant = d.lattice.index_of(np.array([-1]), np.array([2]))[0]
    j_up = d.lattice.index_of(np.array([-1]), np.array([0]))[0]
    assert az[0, j_ant] > az[0, c] and el[0, j_up] > el[0, c]
    # neighbouring columns about one inter-ommatidial angle apart (about 4.5 deg)
    j_v = d.lattice.index_of(np.array([0]), np.array([1]))[0]
    assert 3.0 < np.degrees(angle_between(d.dirs[0, c], d.dirs[0, j_v])) < 6.5
    np.testing.assert_allclose(d.dirs[1] * (1, -1, 1), d.dirs[0])


# -- assignment and kernel -------------------------------------------------------------------------


def test_feather_partition_of_unity_and_ramp():
    bores = np.stack([c.boresight for c in base_cameras()])
    az = np.linspace(-180, 180, 721)
    el = np.zeros_like(az)
    a = assignment(sph(az, el), bores)
    np.testing.assert_allclose(a.sum(axis=1), 1.0)
    assert np.all((a > 0).sum(axis=1) <= 2)
    # 45 deg: half front, half left; 40 deg (5 deg from the seam): all front; 42.5: cosine ramp
    a3 = assignment(sph(np.array([45.0, 40.0, 42.5, 50.0]), np.zeros(4)), bores)
    assert a3[0, 0] == pytest.approx(0.5) and a3[0, 2] == pytest.approx(0.5)
    assert a3[1, 0] == pytest.approx(1.0)
    assert a3[2, 0] == pytest.approx(0.5 * (1 + np.sin(np.pi * 2.5 / 10)))
    assert a3[3, 2] == pytest.approx(1.0)


def test_kernel_constants():
    assert fwhm_to_sigma(5.0) == pytest.approx(2.1233, abs=1e-4)
    s = np.radians(fwhm_to_sigma(5.0))
    # small-angle limit: 2 pi sigma^2 (1 - exp(-4.5))
    assert kernel_full_mass(s) == pytest.approx(2 * np.pi * s**2 * (1 - np.exp(-4.5)), rel=1e-3)


def test_area_downsample_and_full_resolution_input():
    img = np.arange(16.0).reshape(4, 4)
    np.testing.assert_allclose(area_downsample(img, 2), [[2.5, 4.5], [10.5, 12.5]])
    sm = build_sampler(directions=analytic_directions())
    rng = np.random.default_rng(1)
    small = rng.uniform(size=(4, 150, 240))
    full = np.repeat(np.repeat(small, 8, axis=-2), 8, axis=-1)
    np.testing.assert_allclose(sm.sample(full), sm.sample(small))
    batch = sm.sample(np.stack([small, small * 0.5]))
    assert batch.shape == (2, 2, 721)
    np.testing.assert_allclose(batch[0], sm.sample(small))
    as_dict = sm.sample({k: small[i] for i, k in enumerate(CAMERA_IDS)})
    np.testing.assert_allclose(as_dict, batch[0])
    with pytest.raises(ValueError):
        sm.sample(rng.uniform(size=(3, 150, 240)))


def test_save_load_round_trip(tmp_path):
    sm = build_sampler(directions=analytic_directions(), params=SamplerParams(fwhm_deg=7.7))
    sm.save(tmp_path / "w")
    back = SamplerMatrix.load(tmp_path / "w")
    assert back.sha256() == sm.sha256()
    assert back.params == sm.params
    f = np.random.default_rng(2).uniform(size=(4, 150, 240))
    np.testing.assert_array_equal(back.sample(f), sm.sample(f))
    meta = (tmp_path / "w" / "W.json").read_text().replace(sm.sha256(), "0" * 64)
    (tmp_path / "w" / "W.json").write_text(meta)
    with pytest.raises(ValueError, match="hash mismatch"):
        SamplerMatrix.load(tmp_path / "w")


def test_hash_tracks_params_and_masks():
    d = analytic_directions()
    base = build_sampler(directions=d)
    assert build_sampler(directions=d).sha256() == base.sha256()
    assert build_sampler(directions=d, params=SamplerParams(fwhm_deg=9.5)).sha256() != base.sha256()
    cams = list(base_cameras())
    mask = np.zeros((150, 240), dtype=bool)
    mask[140:] = True
    cams[0] = cams[0].with_mask(mask)
    assert build_sampler(tuple(cams), d).sha256() != base.sha256()
    with pytest.raises(ValueError):
        cams[0].with_mask(np.zeros((10, 10), dtype=bool)).mask()
