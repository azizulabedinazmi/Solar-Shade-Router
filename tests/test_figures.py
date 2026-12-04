"""The figure overlap check must catch overlaps and pass clean figures."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("scipy")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def mf():
    spec = importlib.util.spec_from_file_location("mf", ROOT / "scripts" / "make_figures.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_overlap_check_catches_text_on_text_and_legend_on_data(mf):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1], [0, 1], "o-", label="line")
    ax.text(0.5, 0.5, "label A")
    ax.text(0.5, 0.5, "label B")
    fig.tight_layout()
    with pytest.raises(SystemExit, match="overlaps"):
        mf.check_no_overlap(fig, "t")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 0.5, 1], [0, 1, 1], "o-", label="a long legend entry")
    ax.legend(loc="upper right")  # sits on the markers at (0.5, 1) and (1, 1)
    fig.tight_layout()
    with pytest.raises(SystemExit, match="covers plotted data"):
        mf.check_no_overlap(fig, "t")
    plt.close(fig)


def test_overlap_check_passes_clean_figure(mf):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot([0, 1], [0, 1], "o-", label="line")
    ax.legend(loc="upper left")
    ax.set(xlabel="x", ylabel="y", title="clean")
    fig.tight_layout()
    mf.check_no_overlap(fig, "t")
    plt.close(fig)


def test_readme_has_results_markers():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "<!-- results:start -->" in text and "<!-- results:end -->" in text
    table = (ROOT / "figures" / "results_table.md").read_text(encoding="utf-8")
    assert table in text  # README table is the generated one
