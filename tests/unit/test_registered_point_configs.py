"""The configs at the decided operating point (docs/decisions/wp1-registered-point-configs.md): each parses
under its script's config class and sits at its point. The regime check and the gates moved to g_fe 0.05
under the relaxed criterion of PI decision 20 (docs/decisions/wp1-relaxed-point.md); the pilot, the seed
sweep and the closed loop stay at decision 1's g_fe 0.0125 until they are moved."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from flybrain.core.criteria import REGIME_MAX_FRAC_ABOVE, REGIME_MIN_FRAC_IN_BAND
from flybrain.frontend.stimuli import ThroughSamplerConfig
from scripts import gpu_step_shape_spread as shape_spread
from scripts import run_d1_gates, run_regime_check
from scripts import run_openloop_pilot as openloop
from sim.tasks import controller as ctl

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
G_FE, GAIN_MV, RATE_HZ = 0.0125, 0.06875, 1.0  # decision 1
G_FE_20, BAND_20 = 0.05, (0.5, 10.0)  # decision 20: the regime check and the gates
REGIME = EXP / "E1_engine_gate" / "regime_registered_19.yaml"
GATES = EXP / "D1_gates" / "gates_abcd_30_registered.yaml"
GATE_A = EXP / "D1_gates" / "through_sampler_registered.yaml"
PILOT = EXP / "E3_openloop" / "pilot_k19_ego.yaml"
SPREAD = EXP / "E1_engine_gate" / "gpu_step_seed_spread_registered.yaml"
BUNDLE = EXP / "E3_closedloop" / "closed_loop_k5_registered.yaml"
DIRECTIONAL = EXP / "E3_closedloop" / "directional_k5_registered.yaml"
DECISION_1 = (GATE_A, PILOT, SPREAD, BUNDLE, DIRECTIONAL)
DECISION_20 = (REGIME, GATES)
WORDS_1 = ("PI decision 1 of 2026-10-12", "wp1-operating-point-sweep.md", "smoke until the registration note",
           "drive-alone pass", "VPNs about 5 Hz")  # fmt: skip
WORDS_20 = ("PI decision 20 of 2026-10-13", "wp1-relaxed-point.md", "smoke until the registration note",
            "relaxed regime criterion", "drive-alone pass", "VPNs about 18 Hz")  # fmt: skip


def _head(path: Path) -> str:
    head = "".join(line for line in path.read_text().splitlines(keepends=True) if line.startswith("#"))
    return " ".join(head.replace("#", " ").split())


@pytest.mark.parametrize(
    "path, words",
    [(p, WORDS_1) for p in DECISION_1] + [(p, WORDS_20) for p in DECISION_20],
    ids=lambda x: x.name if isinstance(x, Path) else "",
)
def test_header_names_the_decision_and_the_caveats(path, words):
    head = _head(path)
    for w in words:
        assert w in head, (path.name, w)
    if path in DECISION_20:
        assert "VPNs about 5 Hz" not in head and "PI decision 1 of" not in head


def test_relaxed_criterion():
    """Decision 20: under 2% of core neurons above 100 Hz, 80% of superclasses in band kept; the band is in
    the configs, and the regime check's notes name the decision, not a placeholder."""
    assert (REGIME_MAX_FRAC_ABOVE, REGIME_MIN_FRAC_IN_BAND) == (0.02, 0.80)
    assert run_regime_check.DECISION_20_BAND_HZ == BAND_20
    note = run_regime_check.band_note(BAND_20)
    assert note == "band 0.5 to 10 Hz (PI decision 20), bar 2% above 100 Hz" and "placeholder" not in note
    assert run_regime_check.band_note((0.5, 5.0)) == "band 0.5 to 5 Hz, bar 2% above 100 Hz"
    assert run_regime_check.band_label(BAND_20) == "band 0.5 to 10 Hz (PI decision 20)"
    assert run_regime_check.band_label((0.5, 5.0)) == "band 0.5 to 5 Hz"


def test_drive_only_band_is_labelled(tmp_path):
    """The drive-only grid's in-band shares carry the band they were scored at, and the best-shift figure
    says when that band is not the front-end run's."""
    best = {"gain_mv": 0.06875, "drive": 1.0, "n_in_band": 19, "frac_in_band": 0.76}
    best |= {"frac_above_100hz": 0.01, "mean_rate_hz": 3.0}
    net = {"best": best, "echo_state": {"dn_rate_hz": 2.0, "passes": True}}
    doc = {"band_hz": [0.5, 5.0], "grid": {"poisson": {"a": net}}}
    path = tmp_path / "results.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    off = run_regime_check.drive_only_best(path)
    assert off["a"]["band_hz"] == [0.5, 5.0] and off["a"]["frac_in_band"] == 0.76
    on = {"best": best, "drive_only": off["a"], "passes": False, "echo_state": {"passes": True}}
    for band, warned in ((BAND_20, True), ((0.5, 5.0), False)):
        fig = run_regime_check.best_shift({"a": on}, {"rung": ["a"]}, band=band, theme="light")
        title = " ".join(fig.axes[0].get_title(loc=loc) for loc in ("left", "center", "right"))
        assert "open: drive only (band 0.5 to 5 Hz)" in title
        assert ("not comparable" in title) is warned


def test_regime_check_at_the_point():
    cfg = run_regime_check.load_config("frontend", REGIME)
    assert cfg.g_fe == G_FE_20 and cfg.band_hz == BAND_20 and cfg.step == "deterministic"
    assert GAIN_MV in cfg.gains_mv and RATE_HZ in cfg.rates_hz  # the 24-point grid stays
    assert len(cfg.gains_mv) * len(cfg.rates_hz) == 24
    assert cfg.instances.rungs == ["identity", "N5", "N1", "N3c"] and cfg.instances.seeds == list(range(19))
    assert "band 0.5 to 10 Hz (PI decision 20)" in run_regime_check.fe_stand_ins(cfg)


def test_gates_at_the_point():
    cfg = run_d1_gates.GatesConfig.from_yaml(GATES)
    assert cfg.g_fe_grid == [G_FE_20]  # a one-point grid fixes g_fe whatever the target
    assert (cfg.gain_mv, cfg.drive, cfg.drive_hz) == (GAIN_MV, "poisson", RATE_HZ)
    assert cfg.step == "deterministic" and cfg.device == "cuda" and cfg.trials == 30
    assert not cfg.unit_multiples
    assert ThroughSamplerConfig.from_yaml(GATE_A).run_id == "d1-sampler-registered-smoke"


def test_pilot_spread_and_closed_loop_share_the_point():
    pilot = openloop.PilotConfig.from_yaml(PILOT)
    assert pilot.g_fe_grid == [G_FE] and (pilot.gain_mv, pilot.drive_hz) == (GAIN_MV, RATE_HZ)
    assert pilot.step == "deterministic" and pilot.device == "cuda"
    rungs = [Path(p).parent.name for p in pilot.instances]
    assert rungs[0] == "identity" and [rungs.count(r) for r in ("N5", "N1", "N3c")] == [19, 19, 19]
    assert len(pilot.ego) == len(pilot.episodes) == 16

    spread = shape_spread.SpreadConfig.from_yaml(SPREAD)
    assert (EXP.parent / spread.material).resolve() == PILOT
    assert {spread.instance, *spread.networks.values()} <= set(pilot.instances)
    offsets = {}
    for a in spread.arms.values():
        offsets.setdefault(a.network, set()).add(a.seed_offset)
    assert sorted(offsets) == ["N1-8b236d", "N3c-8a1dad", "N5-a9f549", "connectome"]
    assert all(len(v) == 9 for v in offsets.values())

    bundle = ctl.load_config(BUNDLE)
    assert (bundle.gain_mv, bundle.drive_hz, bundle.step) == (GAIN_MV, RATE_HZ, "deterministic")
    arms = ctl.arms_of(bundle.arms)  # the goal arm joins every bundle (PI decision 6)
    assert ctl.instances(arms) <= set(pilot.instances) and arms[ctl.GOAL][1] is None
    assert [Path(p).parent.name for p in ctl.instances(arms)].count("N5") == 5  # sprint 30a
    assert {a: v for a, v in arms.items() if v[0] == ctl.N6} == {"N6": ("n6", "N6-s0", 0)}
    run = yaml.safe_load(DIRECTIONAL.read_text())
    assert (EXP.parent / run["closed_loop"]).resolve() == BUNDLE
    assert ctl.GOAL in run["arms"] and set(run["arms"]) <= set(arms)
    assert set(run["conditions"]) <= set(bundle.conditions)
    assert (run["step"], run["poisson_seed"]) == ("deterministic", 0)


def test_stand_in_lists_follow_the_config():
    """The drive and g_fe stand-ins come from the config: unchanged at the old point, the decided one at
    the new point (a one-point grid named as fixed, not calibrated)."""
    old = openloop.PilotConfig.from_yaml(EXP / "E3_openloop" / "pilot_k5_ego.yaml")
    assert openloop.stand_ins(old) == openloop.STAND_INS
    new = openloop.stand_ins(openloop.PilotConfig.from_yaml(PILOT))
    assert new[:2] == ["Poisson background 1 Hz at gain 0.06875 mV (regime drive and band open)",
                       "g_fe 0.0125 fixed by the config"]  # fmt: skip
    assert (
        "g_fe calibrated on the first episode" not in new
        and new[2:] == openloop.STAND_INS[2:-2] + openloop.STAND_INS[-1:]
    )

    assert shape_spread.stand_ins(old, 0.05) == shape_spread.STAND_INS
    got = shape_spread.stand_ins(openloop.PilotConfig.from_yaml(PILOT), G_FE)
    assert "Poisson background 1 Hz at gain 0.06875 mV" in got and "g_fe 0.0125" in got
    assert not {"g_fe 0.05", "Poisson background 2 Hz at gain 0.06875 mV"} & set(got)
