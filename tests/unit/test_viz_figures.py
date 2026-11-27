"""flybrain.viz figures: each builder renders from synthetic data in both themes and the files land."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from flybrain.core.criteria import QRTF_MAX
from flybrain.viz import figures as F
from flybrain.viz import style

RNG = np.random.default_rng(0)


def _events(n: int = 40, t_ms: float = 200.0) -> tuple[np.ndarray, np.ndarray]:
    k = RNG.poisson(3, n)
    t = np.concatenate([RNG.uniform(0, t_ms, c) for c in k])
    i = np.repeat(np.arange(n), k)
    return t, i


def _title(fig: Figure) -> str:
    return fig.axes[0].get_title(loc="left")


CASES = {
    "raster": (F.raster, (_events(), np.arange(40)), {}),
    "rates_by_group": (
        F.rates_by_group,
        (
            pd.DataFrame(
                {"mean": [3.0, 1.0, 8.0], "lo": [2.0, 0.5, 6.0], "hi": [4.0, 1.5, 9.0], "n": [10, 200, 30]},
                index=["sensory", "central", "descending"],
            ),
        ),
        {"band": (0.5, 5.0)},
    ),
    "parity": (F.parity_scatter, (RNG.gamma(1, 5, 300), RNG.gamma(1, 5, 300)), {}),
    "qrtf": (
        F.qrtf_vs_size,
        ([1e3, 1e4, 1e5], {"brian2": [0.05, 0.5, 5.0], "torch": [0.01, 0.03, np.nan]}),
        {},
    ),
    "outcome": (
        F.condition_outcome,
        ({"sugar": RNG.normal(90, 3, 5), "water": RNG.normal(20, 3, 5)}, {"sugar": 93.0}),
        {"readout": "MN9"},
    ),
    "hist": (F.rate_histogram, (np.concatenate([RNG.lognormal(0, 1, 500), [0.0, 0.0, 150.0]]),), {}),
}


@pytest.mark.parametrize("name", list(CASES))
def test_builders_write_light_and_dark(tmp_path: Path, name: str) -> None:
    builder, args, kwargs = CASES[name]
    paths = F.save_themed(builder, *args, experiment="E1", run="test", name=name, root=tmp_path, **kwargs)
    expected = {f"{name}.png", f"{name}.svg", f"{name}.dark.png", f"{name}.dark.svg"}
    assert {p.name for p in paths} == expected
    for p in paths:
        assert p.parent == tmp_path / "E1" / "test"
        assert p.stat().st_size > 1000
    assert paths[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_dark_variant_uses_dark_surface() -> None:
    builder, args, kwargs = CASES["hist"]
    light = builder(*args, theme="light", **kwargs)
    dark = builder(*args, theme="dark", **kwargs)
    assert light.get_facecolor()[0] > 0.9
    assert dark.get_facecolor()[0] < 0.2


def test_titles_carry_the_docs04_verdicts() -> None:
    ref = RNG.gamma(1, 5, 400)
    good = F.parity_scatter(ref, ref * 1.01)
    bad = F.parity_scatter(ref, RNG.permutation(ref))
    assert "PASS" in _title(good) and "pass ≥ 0.95" in _title(good) and "pass ≥ 90%" in _title(good)
    assert "FAIL" in _title(bad)
    hot = F.rate_histogram(np.r_[np.ones(95), np.full(5, 200.0)])
    assert "FAIL" in _title(hot) and "5.00% of 100 neurons above 100 Hz" in _title(hot)
    band = F.rates_by_group({"a": 1.0, "b": 50.0}, band=(0.5, 10.0))
    assert "1/2 in band" in _title(band) and "FAIL" in _title(band)


def test_reference_lines_drawn_at_thresholds() -> None:
    q = F.qrtf_vs_size([1e3, 1e4], {"x": [0.01, 0.2]})
    ys = [ln.get_ydata()[0] for ln in q.axes[0].get_lines() if ln.get_linestyle() == "--"]
    assert ys == [pytest.approx(QRTF_MAX)]
    h = F.rate_histogram(np.ones(10))
    xs = [ln.get_xdata()[0] for ln in h.axes[0].get_lines() if ln.get_linestyle() == "--"]
    assert xs == [pytest.approx(100.0)]


def test_raster_accepts_dataframe_and_drops_unknown_neurons() -> None:
    df = pd.DataFrame({"t": [1.0, 2.0, 3.0], "flywire_id": [10, 20, 99]})
    fig = F.raster(df, [10, 20])
    assert "2 neurons, 2 spikes" in _title(fig)
    with pytest.raises(ValueError):
        F.raster(df, [10, 10])


def test_save_rejects_unsafe_names(tmp_path: Path) -> None:
    fig = F.rate_histogram(np.ones(5))
    with pytest.raises(ValueError):
        F.save_figure(fig, "../E1", "run", "x", root=tmp_path)
    with pytest.raises(ValueError):
        F.save_figure(fig, "E1", "run", "a/b", root=tmp_path)


def test_save_figure_dpi_150(tmp_path: Path) -> None:
    fig = F.rate_histogram(np.ones(5))
    (png,) = F.save_figure(fig, "E1", "run", "h", root=tmp_path, formats=("png",))
    w = int.from_bytes(png.read_bytes()[16:20], "big")
    assert w == round(fig.get_figwidth() * 150)


def test_log_figures_uses_client(tmp_path: Path) -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, str]] = []

        def log_artifact(self, run_id: str, path: str, artifact_path: str) -> None:
            self.calls.append((run_id, path, artifact_path))

    paths = F.save_figure(F.rate_histogram(np.ones(5)), "E1", "run", "h", root=tmp_path)
    client = FakeClient()
    assert F.log_figures(paths, "abc", client=client, artifact_path="figures/E1") == 2
    assert client.calls == [("abc", str(p), "figures/E1") for p in paths]


def test_palette_has_eight_fixed_slots() -> None:
    for theme in style.THEMES:
        assert len(style.palette(theme).series) == 8
    with pytest.raises(ValueError):
        style.series_color(8)
    with pytest.raises(ValueError):
        style.palette("sepia")  # type: ignore[arg-type]


def test_reference_only_switch_writes_no_verdict() -> None:
    rates = np.r_[np.ones(95), np.full(5, 200.0)]
    h = F.rate_histogram(rates, criterion=False)
    assert "PASS" not in _title(h) and "FAIL" not in _title(h)
    assert "reference only" in _title(h) and "D1 gain-drive grid" in _title(h)
    xs = [ln.get_xdata()[0] for ln in h.axes[0].get_lines() if ln.get_linestyle() == "--"]
    assert xs == [pytest.approx(100.0)]  # the line stays
    b = F.rates_by_group({"a": 1.0, "b": 50.0}, band=(0.5, 10.0), criterion=False)
    assert "1/2 in band" in _title(b) and "PASS" not in _title(b) and "FAIL" not in _title(b)


def test_driven_neurons_are_left_out_of_the_share_above_100hz() -> None:
    rates = np.r_[np.ones(95), np.full(5, 200.0)]
    driven = np.zeros(100, dtype=bool)
    driven[95:] = True
    h = F.rate_histogram(rates, driven=driven, driven_label="GRN")
    t = _title(h)
    assert "0.00% of 95 neurons not driven above 100 Hz" in t and "PASS" in t
    assert "5 driven left out (5 of them above 100 Hz)" in t
    assert F.rate_histogram(rates, driven=np.arange(95, 100)).axes[0].get_title(
        loc="left"
    ) == F.rate_histogram(rates, driven=driven).axes[0].get_title(loc="left")
    with pytest.raises(ValueError, match="one entry per neuron"):
        F.rate_histogram(rates, driven=np.ones(3, dtype=bool))


def test_unknown_group_is_not_counted_in_band() -> None:
    b = F.rates_by_group({"a": 1.0, "b": 2.0, "unknown": 50.0}, band=(0.5, 10.0))
    assert "2/2 in band" in _title(b) and "unknown not counted" in _title(b) and "PASS" in _title(b)
    kept = F.rates_by_group({"a": 1.0, "unknown": 50.0}, band=(0.5, 10.0), band_exclude=())
    assert "1/2 in band" in _title(kept)


def test_wrap_label_breaks_at_underscores() -> None:
    assert F.wrap_label("sugarR_200Hz_loader") == "sugarR_200Hz_\nloader"
    assert F.wrap_label("short") == "short"
    assert max(len(x) for x in F.wrap_label("a_b_c_d_e_f_g_h_i_j_k_l_m", 6).split("\n")) <= 6


def test_outcome_draws_reference_interval_and_widens_for_long_names() -> None:
    trials = {"sugarR_200Hz_loader": RNG.normal(89, 3, 30), "sugarR_200Hz_shiu": RNG.normal(89, 3, 30)}
    ref_tr = {k: RNG.normal(93, 3, 30) for k in trials}
    fig = F.condition_outcome(trials, None, reference_trials=ref_tr, reference_label="repo example")
    ax = fig.axes[0]
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["sugarR_200Hz_\nloader", "sugarR_200Hz_\nshiu"]
    assert fig.get_figwidth() > 4.5
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("repo example" in x and "30 trials" in x for x in legend)
    assert len(ax.collections) >= 4  # trial points, own intervals and reference intervals
