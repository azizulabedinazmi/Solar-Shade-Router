import networkx as nx
import numpy as np
import pytest

from solar_shade_router.routing import (
    edge_cost,
    path_metrics,
    sample_sunlit_fraction,
    shade_route,
)
from solar_shade_router.weather import heat_index_c, weather_multiplier


def test_heat_index_simple_branch_hand_computed():
    # T = 70 F, RH = 50 %: simple = 0.5*(70 + 61 + 2*1.2 + 4.7) = 69.05; averaged with T -> 69.525 F
    t_c = (70 - 32) * 5 / 9
    assert float(heat_index_c(t_c, 50)) == pytest.approx((69.525 - 32) * 5 / 9, abs=1e-6)


def test_heat_index_rises_with_humidity_when_hot():
    hi = heat_index_c(np.full(5, 35.0), np.array([20, 40, 60, 80, 95]))
    assert np.all(np.diff(hi) > 0)
    assert hi[-1] > 35.0


def test_weather_multiplier_bounds():
    assert float(weather_multiplier(20.0, 50, 0)) == 0.0  # cool: shortest path
    assert float(weather_multiplier(40.0, 80, 0)) == 1.0  # very hot, clear
    assert float(weather_multiplier(40.0, 80, 100)) == pytest.approx(0.4)  # overcast halves care


def test_edge_cost_never_rewards_sun():
    for w in [0.0, 0.1, 0.5, 1.0]:
        assert edge_cost(10, 1.0, 3.0, w) >= edge_cost(10, 0.0, 3.0, w)
    with pytest.raises(ValueError):
        edge_cost(10, 0.5, 0.5, 1.0)


def two_route_graph():
    """A->B direct is 100 m in full sun; A->C->B is 120 m in full shade."""
    G = nx.Graph()
    G.add_edge("A", "B", length=100.0, s=1.0)
    G.add_edge("A", "C", length=60.0, s=0.0)
    G.add_edge("C", "B", length=60.0, s=0.0)
    return G


def test_router_switches_with_aversion_and_weather():
    G = two_route_graph()
    assert shade_route(G, "A", "B", "s", aversion=1.0, w=1.0) == ["A", "B"]
    assert shade_route(G, "A", "B", "s", aversion=3.0, w=1.0) == ["A", "C", "B"]
    assert shade_route(G, "A", "B", "s", aversion=3.0, w=0.0) == ["A", "B"]  # cool day
    m = path_metrics(G, ["A", "C", "B"], "s")
    assert m == {"length_m": 120.0, "sunlit_m": 0.0}


def test_sample_sunlit_fraction():
    shade = np.zeros((10, 10))
    shade[:, 5:] = 1.0  # right half shaded
    line = np.array([[5, 0], [5, 9]])
    assert sample_sunlit_fraction(line, shade, spacing_px=1, buffer_px=0) == pytest.approx(0.5)


def test_sample_ignores_roof_pixels_when_open_ground_given():
    shade = np.zeros((5, 5))
    shade[:, 3:] = 1.0  # roof columns: "shaded" at head height
    open_ground = np.ones((5, 5), bool)
    open_ground[:, 3:] = False
    line = np.array([[2, 2], [2, 2]])  # a point next to the roof
    assert sample_sunlit_fraction(line, shade, 1, buffer_px=1) == pytest.approx(2 / 3)
    assert sample_sunlit_fraction(line, shade, 1, 1, open_ground) == pytest.approx(1.0)
