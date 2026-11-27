"""Smoke test of the PI figures' shared style: a page carries its title, verdict stamp, smoke stamp and
source, and the --only flag reports a missing source (no stored data needed)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "pi_figures.py"
spec = importlib.util.spec_from_file_location("pi_figures", SCRIPT)
pf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pf)


def texts(fig) -> list[str]:
    out = [t.get_text() for t in fig.texts]
    for ax in fig.axes:
        out += [t.get_text() for t in ax.texts]
    return out


@pytest.mark.parametrize("verdict", sorted(pf.VERDICTS))
def test_page_carries_title_stamps_and_source(tmp_path, verdict):
    fig = pf.page(5.0, "A finding stated in one sentence", "How to read it.", verdict, "docs/decisions/x.md")
    ax = fig.add_subplot(fig.add_gridspec(1, 1)[0, 0])
    ax.bar([0, 1], [0.4, 0.9])
    pf.criterion(ax, 0.8, "bar 80%")
    pf.stamp(ax, "FAIL", 1.0, 1.0, "panel")
    found = texts(fig)
    assert "A finding stated in one sentence" in [t.replace("\n", " ") for t in found]
    assert verdict in found
    assert pf.SMOKE in found
    assert "docs/decisions/x.md" in found
    assert "bar 80%" in found and "FAIL  panel" in found
    paths = pf.save(fig, "probe", tmp_path)
    assert [p.name for p in paths] == ["probe.png", "probe.svg"]
    assert all(p.stat().st_size > 0 for p in paths)


def test_long_title_wraps_inside_the_page():
    fig = pf.page(5.0, " ".join(["word"] * 60), "", "PASS", "src")
    title = next(t for t in fig.texts if t.get_text().startswith("word"))
    r = fig.canvas.get_renderer()
    assert "\n" in title.get_text()
    assert title.get_window_extent(r).x1 < fig.get_figwidth() * fig.dpi


def test_missing_source_is_named(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pf, "DERIVED", tmp_path / "nowhere")
    assert pf.main(["--only", "closed_loop_setaside", "--out", str(tmp_path)]) == 1
    assert "closed_loop_scores" in capsys.readouterr().err


def test_teacher_steps_are_in_order_and_counts_in_range():
    t = pf.TEACHER
    assert list(t["step"]) == ["Old", "28b", "28c", "28d", "29a", "29b", "29d", "29e"]
    assert (t["train"] <= t["n_train"]).all() and (t["eval"] <= t["n_eval"]).all()
    assert t.filter(like="p5_").gt(0).all().all()
