"""Input-map invariants (docs/05 1.4, docs/06 principle 5 and section 5).

Both hashes are stable across builds, change when (and only when) an input of their part changes, and
the frozen files round-trip; a changed file or an unexpected hash refuses to load. Synthetic inputs and
the analytic directions only (no GPL eye map, no male-cns download); a last test loads the real frozen
map when one exists under data/derived/input_map/.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from flybrain.frontend.eye_sampler import EyeDirections, analytic_directions, base_cameras
from flybrain.frontend.eye_sampler.sampler import SamplerParams
from flybrain.frontend.vpn_interface import ReceptiveFieldBinsNotBuilt, receptive_field_bins
from flybrain.frontend.vpn_interface.types import FLYVIS_CELL_TYPES
from flybrain.interfaces import input_map as im

FACTOR = 16  # 120 x 75 sampler images keep W small; the rules are the same as at 240 x 150


# -- synthetic inputs -------------------------------------------------------------------------------------


def _neurons() -> pd.DataFrame:
    rows = [
        (1, "T4a", "ol_intrinsic", "R", 1),
        (2, "T4a", "ol_intrinsic", "L", 1),
        (3, "Tm1", "ol_intrinsic", "R", 1),
        (4, "Mi9", "ol_intrinsic", "R", -1),
        (5, "R1-R6", "ol_sensory", "R", 1),
        (6, "CT1", "ol_intrinsic", "L", -1),
        (7, "T5b", "ol_intrinsic", None, 1),
        (10, "LPi1-2", "ol_intrinsic", "R", -1),
        (11, "Li22", "ol_intrinsic", "L", -1),
        (12, "Tm6", "ol_intrinsic", "R", 1),
        (100, "LC4", "visual_projection", "R", 1),
        (101, "LC4", "visual_projection", "L", 1),
        (102, "LPLC2", "visual_projection", "R", 1),
        (200, "PS001", "cb_intrinsic", "R", 1),
        (300, "DNa01", "descending_neuron", "L", 1),
        (301, "DNa02", "descending_neuron", "R", 1),
        (302, None, "descending_neuron_tbc", None, 1),
    ]
    df = pd.DataFrame(rows, columns=["neuron_id", "type", "superclass", "side", "sign"])
    return df.astype({"neuron_id": np.int64, "sign": np.int8})


def _interface() -> pd.DataFrame:
    rows = [
        (1, 100, 10, "flyvis", "onto_vpn"),
        (2, 101, 5, "flyvis", "onto_vpn"),
        (3, 100, 7, "flyvis", "onto_vpn"),
        (4, 102, 3, "flyvis", "onto_vpn"),
        (5, 102, 6, "flyvis", "onto_vpn"),
        (6, 101, 4, "flyvis", "onto_vpn"),
        (7, 102, 1, "flyvis", "onto_vpn"),
        (10, 102, 6, "missing_ol", "onto_vpn"),
        (11, 100, 2, "missing_ol", "onto_vpn"),
        (12, 100, 3, "missing_ol", "onto_vpn"),
        (200, 100, 8, "core", "onto_vpn"),
        (100, 101, 2, "vpn", "onto_vpn"),
        (1, 3, 5, "flyvis", "frontend"),
    ]
    df = pd.DataFrame(rows, columns=["pre", "post", "count", "pre_class", "part"])
    return df.astype({"pre": np.int64, "post": np.int64, "count": np.int64})


def anatomy_inputs(**changes) -> im.AnatomyInputs:
    neurons = _neurons()
    vpn = neurons[neurons["superclass"] == "visual_projection"][["neuron_id", "type", "side"]]
    base = im.AnatomyInputs(
        neurons=neurons,
        vpn=vpn.reset_index(drop=True),
        interface=_interface(),
        interface_record={"directory_hash": "0123456789abcdef", "interface_content_sha256": "a" * 64},
        directions=analytic_directions(),
        flyvis=im.flyvis_identity(),
        sources={"male-cns": {"annotations": "b" * 64}},
    )
    return dataclasses.replace(base, **changes)


def calibration_inputs(**changes) -> im.CalibrationInputs:
    base = im.CalibrationInputs(cameras=base_cameras(FACTOR), sources={"robot_model_sha256": "c" * 64})
    return dataclasses.replace(base, **changes)


def build(anat=None, cal=None, **kw) -> im.InputMap:
    kw.setdefault("lost_cameras", ())
    return im.build(anat or anatomy_inputs(), cal or calibration_inputs(), **kw)


@pytest.fixture(scope="module")
def reference() -> im.InputMap:
    return build(lost_cameras=("C01",))


# -- stability --------------------------------------------------------------------------------------------


def test_hashes_stable_across_two_builds(reference):
    again = build(lost_cameras=("C01",))
    assert again.anatomy_sha256 == reference.anatomy_sha256
    assert again.calibration_sha256 == reference.calibration_sha256
    assert {n: c.sha256() for n, c in again.components.items()} == {
        n: c.sha256() for n, c in reference.components.items()
    }


def test_row_order_of_inputs_does_not_matter(reference):
    shuffled = anatomy_inputs(
        interface=_interface().sample(frac=1.0, random_state=3),
        neurons=_neurons().sample(frac=1.0, random_state=4),
    )
    assert build(anat=shuffled, lost_cameras=("C01",)).anatomy_sha256 == reference.anatomy_sha256


def test_split_follows_the_registry(reference):
    anat, cal = im.split(reference)
    assert set(anat) | set(cal) == set(reference.components)
    assert {"sampler_W", "cameras", "body_masks", "sampler_W_lost_C01"} <= set(cal)
    assert {"column_directions", "vpn_interface", "column_to_vpn", "dn_pool"} <= set(anat)
    assert not set(anat) & set(cal)


def test_unregistered_or_misplaced_component_is_refused(reference):
    with pytest.raises(KeyError):
        im.component("not_a_component", "record", {})
    c = reference.components["cameras"]
    bad = im.InputMap({**reference.components, "cameras": dataclasses.replace(c, part="anatomy")})
    with pytest.raises(ValueError, match="registry"):
        im.split(bad)


# -- sensitivity: each input moves its own part's hash ----------------------------------------------------


def _bump_count(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.loc[0, "count"] += 1
    return df


def _flip_sign(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.loc[df["neuron_id"] == 3, "sign"] = np.int8(-1)
    return df


def _new_dn(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.loc[df["neuron_id"] == 200, "superclass"] = "descending_neuron"
    return df


def _shift_direction(d: EyeDirections) -> EyeDirections:
    dirs = d.dirs.copy()
    dirs[0, 0] = np.array([1.0, 0.0, 0.0])
    return EyeDirections(dirs, d.valid, d.source, d.lattice)


ANATOMY_CHANGES = {
    "interface count": lambda: anatomy_inputs(interface=_bump_count(_interface())),
    "neuron sign": lambda: anatomy_inputs(neurons=_flip_sign(_neurons())),
    "DN pool": lambda: anatomy_inputs(neurons=_new_dn(_neurons())),
    "interface identity": lambda: anatomy_inputs(
        interface_record={"directory_hash": "fedcba9876543210", "interface_content_sha256": "a" * 64}
    ),
    "flyvis member": lambda: anatomy_inputs(flyvis={**im.flyvis_identity(), "member": "flow/0000/001"}),
    "source hash": lambda: anatomy_inputs(sources={"male-cns": {"annotations": "d" * 64}}),
}


@pytest.mark.parametrize("what", sorted(ANATOMY_CHANGES))
def test_anatomy_inputs_change_only_the_anatomy_hash(reference, what):
    m = build(anat=ANATOMY_CHANGES[what](), lost_cameras=("C01",))
    assert m.anatomy_sha256 != reference.anatomy_sha256
    assert m.calibration_sha256 == reference.calibration_sha256


def _changed_focal() -> tuple:
    cams = base_cameras(FACTOR)
    model = dataclasses.replace(cams[0].model, f=cams[0].model.f * 1.001)
    return (cams[0].with_model(model), *cams[1:])


def _masked() -> tuple:
    cams = base_cameras(FACTOR)
    mask = np.zeros((cams[1].model.height, cams[1].model.width), dtype=bool)
    mask[-10:, :] = True
    return (cams[0], cams[1].with_mask(mask), *cams[2:])


CALIBRATION_CHANGES = {
    "intrinsics": lambda: calibration_inputs(cameras=_changed_focal()),
    "body mask": lambda: calibration_inputs(cameras=_masked()),
    "robot model": lambda: calibration_inputs(sources={"robot_model_sha256": "e" * 64}),
}


@pytest.mark.parametrize("what", sorted(CALIBRATION_CHANGES))
def test_calibration_inputs_change_only_the_calibration_hash(reference, what):
    m = build(cal=CALIBRATION_CHANGES[what](), lost_cameras=("C01",))
    assert m.calibration_sha256 != reference.calibration_sha256
    assert m.anatomy_sha256 == reference.anatomy_sha256


def test_directions_and_kernel_change_both_parts(reference):
    """Directions and kernels are anatomy; W is built from them, so the calibration hash moves too."""
    for m in (
        build(anat=anatomy_inputs(directions=_shift_direction(analytic_directions())), lost_cameras=("C01",)),
        build(params=SamplerParams(fwhm_deg=7.7), lost_cameras=("C01",)),
    ):
        assert m.anatomy_sha256 != reference.anatomy_sha256
        assert m.calibration_sha256 != reference.calibration_sha256


def test_lost_camera_variants_are_calibration(reference):
    m = build(lost_cameras=())
    assert m.anatomy_sha256 == reference.anatomy_sha256
    assert m.calibration_sha256 != reference.calibration_sha256


def test_dropped_params_are_refused():
    with pytest.raises(ValueError, match="dropped"):
        build(params=SamplerParams(dropped=("C01",)))


# -- contents ---------------------------------------------------------------------------------------------


def test_column_to_vpn_rows(reference):
    t = reference.table("column_to_vpn")
    assert set(t["pre"]) == {1, 2, 3, 4, 5, 6, 7}  # flyvis-type sources onto VPNs only
    r16 = t[t["pre"] == 5]
    assert sorted(r16["flyvis_type"]) == ["R1", "R2", "R3", "R4", "R5", "R6"]
    assert np.allclose(r16["weight"], 1 / 6)
    ct1 = t[t["pre"] == 6]
    assert sorted(ct1["flyvis_type"]) == ["CT1(Lo1)", "CT1(M10)"] and (ct1["sign"] == -1).all()
    assert (t.loc[t["pre"] == 7, "eye"] == "R").all()  # no side: the VPN's side
    assert (t.loc[t["pre"] == 2, "eye"] == "L").all()
    assert (t["column"] == im.POOLED).all()


def test_added_units_and_dn_pool(reference):
    a = reference.table("added_unit_neurons")
    assert a["neuron_id"].tolist() == [10, 11] and a["family"].tolist() == ["LPi", "Li"]
    dn = reference.table("dn_pool")
    assert dn["neuron_id"].tolist() == [300, 301, 302]
    assert reference.components["dn_pool"].record["by_superclass"] == {
        "descending_neuron": 2,
        "descending_neuron_tbc": 1,
    }


def test_placeholders_are_named_and_hashed(reference):
    ph = reference.placeholders()
    for name in ("receptive_field_bins", "added_unit_parameters", "column_assignment", "g_fe"):
        assert ph[name]["status"] == "placeholder" and ph[name]["stand_in"] and ph[name]["needs"]
    hashes = [reference.components[n].sha256() for n in ph]
    assert len(set(hashes)) == len(hashes)
    with pytest.raises(ReceptiveFieldBinsNotBuilt):
        receptive_field_bins()


def test_vpn_current_operator_matches_the_formula(reference):
    with pytest.warns(im.PooledColumnWarning, match="POOLED"):  # every row is the pooled placeholder
        op = im.VpnCurrentOperator.from_map(reference, FLYVIS_CELL_TYPES)
    rng = np.random.default_rng(0)
    act = rng.normal(0.2, 0.5, size=(3, 2, len(FLYVIS_CELL_TYPES), 721))
    act[:, :, FLYVIS_CELL_TYPES.index("Mi9"), 200:] = np.nan  # a type without nodes at some columns
    cur = op(act, g_fe=2.0)
    assert cur.shape == (3, 3)
    t = reference.table("column_to_vpn")
    f = np.maximum(act, 0.0)
    want = np.zeros((3, 3))
    for r in t.itertuples():
        e = 0 if r.eye == "R" else 1
        k = int(np.searchsorted(op.vpn_ids, r.post))
        want[:, k] += (
            2.0
            * r.sign
            * r.count
            * r.weight
            * np.nanmean(f[:, e, FLYVIS_CELL_TYPES.index(r.flyvis_type)], -1)
        )
    np.testing.assert_allclose(cur, want, rtol=1e-12)


def test_vpn_current_operator_unit_drive(reference):
    with pytest.warns(im.PooledColumnWarning):
        op = im.VpnCurrentOperator.from_map(reference, FLYVIS_CELL_TYPES)
    act = np.full((2, len(FLYVIS_CELL_TYPES), 721), -1.0)  # below threshold: f = 0
    act[0, FLYVIS_CELL_TYPES.index("T4a")] = 1.0
    cur = op(act)
    assert cur.tolist() == [10.0, 0.0, 0.0]  # only neuron 1 (T4a, right eye) onto VPN 100 with 10 synapses


# -- freeze and load --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def frozen(reference, tmp_path_factory) -> Path:
    return im.freeze(reference, root=tmp_path_factory.mktemp("input_map"))


def test_frozen_files_round_trip(reference, frozen):
    m = im.load(
        frozen, expect_anatomy=reference.anatomy_sha256, expect_calibration=reference.calibration_sha256
    )
    assert frozen.name == reference.map_id
    assert m.hashes() == reference.hashes()
    for name in ("column_to_vpn", "vpn_neurons", "dn_pool", "added_unit_neurons"):
        pd.testing.assert_frame_equal(m.table(name), reference.table(name))
    np.testing.assert_array_equal(m.directions().dirs, reference.directions().dirs)
    assert m.placeholders() == reference.placeholders()
    img = np.random.default_rng(1).random((4, 75, 120))
    np.testing.assert_array_equal(m.sampler().sample(img), reference.sampler().sample(img))
    np.testing.assert_array_equal(m.sampler("C01").sample(img), reference.sampler("C01").sample(img))
    doc = yaml.safe_load((frozen / "input_map.yaml").read_text())
    assert doc["anatomy_sha256"] == reference.anatomy_sha256
    assert set(doc["sources"]) == {"anatomy", "calibration"}
    for meta in doc["components"].values():
        for rel in meta["files"]:
            assert not os.stat(frozen / rel).st_mode & stat.S_IWUSR


def test_refreeze_is_a_noop_and_expected_hashes_are_enforced(reference, frozen):
    assert im.freeze(reference, root=frozen.parent) == frozen
    with pytest.raises(im.InputMapMismatch, match="must not start"):
        im.load(frozen, expect_anatomy="0" * 64)
    with pytest.raises(im.InputMapMismatch, match="must not start"):
        im.load(frozen, expect_calibration="0" * 64)


def _copy(frozen: Path, dst: Path) -> Path:
    out = dst / frozen.name
    shutil.copytree(frozen, out)
    for p in out.rglob("*"):
        if p.is_file():
            os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)
    return out


def test_changed_table_is_refused(frozen, tmp_path):
    out = _copy(frozen, tmp_path)
    p = out / "anatomy" / "column_to_vpn.parquet"
    df = pq.read_table(p).to_pandas()
    df.loc[0, "count"] += 1
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), p)
    with pytest.raises(im.InputMapMismatch, match="SHA-256"):
        im.load(out)


def test_changed_record_is_refused(frozen, tmp_path):
    out = _copy(frozen, tmp_path)
    y = out / "input_map.yaml"
    doc = yaml.safe_load(y.read_text())
    doc["components"]["g_fe"]["record"]["stand_in"] = "2"
    y.write_text(yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(im.InputMapMismatch, match="g_fe"):
        im.load(out)


def test_changed_part_hash_is_refused(frozen, tmp_path):
    out = _copy(frozen, tmp_path)
    y = out / "input_map.yaml"
    doc = yaml.safe_load(y.read_text())
    doc["calibration_sha256"] = "0" * 64
    y.write_text(yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(im.InputMapMismatch, match="calibration"):
        im.load(out)


# -- the real frozen map, when present --------------------------------------------------------------------


def _real_maps() -> list[Path]:
    return sorted(p for p in im.DERIVED_ROOT.glob("*") if (p / "input_map.yaml").is_file())


@pytest.mark.skipif(not _real_maps(), reason="no frozen input map under data/derived/input_map")
def test_real_frozen_map_loads_and_matches_its_vpn_interface():
    for path in _real_maps():
        m = im.load(path)
        rec = m.components["vpn_interface"].record
        man = yaml.safe_load(
            (im.DATA_ROOT / "derived" / "vpn_interface" / rec["directory_hash"] / "manifest.yaml").read_text()
        )
        assert rec["interface_content_sha256"] == man["interface_content_sha256"]
        assert len(m.table("vpn_neurons")) == man["counts"]["vpn_neurons"]
        assert m.placeholders()["receptive_field_bins"]["status"] == "placeholder"


def test_frontend_exports_stay_light():
    """flybrain.frontend exports the chain's pieces without importing torch or flyvis."""
    code = (
        "import sys, flybrain.frontend as f; "
        "assert all(hasattr(f, n) for n in f.__all__ if n not in ('FlyvisFrontEnd', 'load_interface')); "
        "assert 'torch' not in sys.modules and 'flyvis' not in sys.modules; "
        "assert callable(f.load_interface)"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).resolve().parents[2])
