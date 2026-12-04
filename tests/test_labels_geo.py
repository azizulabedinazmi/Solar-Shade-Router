import numpy as np
import pytest

pytest.importorskip("rasterio")

from solar_shade_router.geo import Grid, block_mean  # noqa: E402
from solar_shade_router.labels import make_soft_labels  # noqa: E402


def test_grid_snaps_and_scales():
    g = Grid.from_lonlat_bbox((90.38, 23.70, 90.42, 23.74), res=10.0)
    assert g.left % 10 == 0 and g.top % 10 == 0
    g2 = g.scaled(2.0)
    assert (g2.width, g2.height) == (g.width * 5, g.height * 5)
    assert g2.bounds == g.bounds
    # about 4 km wide at this latitude
    assert 3500 < g.width * g.res < 4500


def test_block_mean_ignores_nan():
    a = np.array([[1.0, np.nan], [3.0, 5.0]])
    assert block_mean(a, 2)[0, 0] == pytest.approx(3.0)


def test_soft_labels_sum_to_one_and_follow_rules():
    f = 5
    pres = np.zeros((10, 10), np.float32)
    chm = np.zeros((10, 10), np.float32)
    water = np.zeros((10, 10), np.float32)
    pres[:5, :5] = 0.9  # top-left 10 m pixel: all building
    chm[:5, 5:] = 10.0  # top-right: all tree
    water[5:, :5] = 1  # bottom-left: all water
    nd = np.array([[0.1, 0.1], [0.1, 0.1]], np.float32)  # bottom-right: bare
    lab, valid = make_soft_labels(pres, chm, water, nd, factor=f)
    assert valid.all()
    np.testing.assert_allclose(lab.sum(0), 1.0, atol=1e-6)
    assert lab[:, 0, 0].argmax() == 1  # building
    assert lab[:, 0, 1].argmax() == 0  # tree
    assert lab[:, 1, 0].argmax() == 3  # water
    assert lab[:, 1, 1].argmax() == 2  # impervious / bare


def test_green_leftover_goes_to_low_vegetation_and_nan_is_invalid():
    pres = np.zeros((5, 5), np.float32)
    chm = np.zeros((5, 5), np.float32)
    lab, valid = make_soft_labels(pres, chm, np.zeros((5, 5)), np.array([[0.6]]), factor=5)
    assert lab[3, 0, 0] == pytest.approx(1.0)
    chm[0, 0] = np.nan
    _, valid = make_soft_labels(pres, chm, np.zeros((5, 5)), np.array([[0.6]]), factor=5)
    assert not valid[0, 0]


def test_building_wins_over_tree_and_water():
    pres = np.full((5, 5), 0.9, np.float32)
    chm = np.full((5, 5), 12.0, np.float32)
    water = np.ones((5, 5), np.float32)
    lab, _ = make_soft_labels(pres, chm, water, np.array([[0.5]]), factor=5)
    assert lab[1, 0, 0] == pytest.approx(1.0)


def test_attach_sunlit_on_toy_multigraph():
    import networkx as nx

    from solar_shade_router.network import attach_sunlit, xy_to_rc

    g = Grid("EPSG:32646", left=0.0, top=100.0, res=2.0, width=50, height=50)
    rc = xy_to_rc(np.array([[1.0, 99.0]]), g)
    np.testing.assert_allclose(rc, [[0.5, 0.5]])
    shade = np.zeros((50, 50), np.float32)
    shade[:, 25:] = 1.0  # east half shaded
    G = nx.MultiDiGraph()
    G.add_node(1, x=10.0, y=50.0)
    G.add_node(2, x=40.0, y=50.0)  # west half, sunny
    G.add_node(3, x=70.0, y=50.0)
    G.add_node(4, x=95.0, y=50.0)  # east half, shaded
    G.add_edge(1, 2, length=30.0)
    G.add_edge(3, 4, length=25.0)
    attach_sunlit(G, shade, g, "s12", buffer_m=0.0)
    assert G.edges[1, 2, 0]["s12"] == pytest.approx(1.0)
    assert G.edges[3, 4, 0]["s12"] == pytest.approx(0.0)


def test_street_mask_marks_corridor_only():
    import networkx as nx

    from solar_shade_router.network import street_mask

    g = Grid("EPSG:32646", left=0.0, top=40.0, res=2.0, width=20, height=20)
    G = nx.MultiDiGraph()
    G.add_node(1, x=0.0, y=21.0)
    G.add_node(2, x=40.0, y=21.0)  # horizontal street at y = 21 m
    G.add_edge(1, 2)
    G.add_edge(2, 1)
    m = street_mask(G, g, width_m=3.0)
    rows = np.where(m.any(axis=1))[0]
    assert 1 <= len(rows) <= 2  # a 3 m corridor covers 1-2 rows of 2 m pixels
    assert m[rows[0]].all()  # spans the full width
    assert m.sum() <= 2 * 20


def test_tile_dataset_normalises_and_augments(tmp_path):
    torch = pytest.importorskip("torch")
    import json

    from solar_shade_router.data import TileDataset

    img = np.full((11, 8, 8), 2.0, np.float16)
    tgt = np.zeros((4, 8, 8), np.float16)
    tgt[0, :, :4] = 1
    tgt[2, :, 4:] = 1
    valid = np.ones((8, 8), bool)
    valid[0, 0] = False
    np.savez_compressed(tmp_path / "a.npz", image=img, target=tgt, valid=valid)
    (tmp_path / "s.json").write_text(json.dumps({"mean": [1.0] * 11, "std": [0.5] * 11}))
    x, y, v = TileDataset(tmp_path, norm_stats=tmp_path / "s.json")[0]
    assert x.dtype == torch.float32 and float(x[0, 1, 1]) == pytest.approx(2.0)
    assert float(x[0, 0, 0]) == 0.0  # invalid pixel zeroed
    x2, y2, v2 = TileDataset(tmp_path, augment=True)[0]
    assert torch.allclose(y2.sum(0), torch.ones(8, 8))  # labels stay consistent
    assert int(v2.sum()) == 63


def test_distributed_weighted_sampler_shards_and_weights():
    torch = pytest.importorskip("torch")
    from solar_shade_router.data import DistributedWeightedSampler

    w = [1.0] * 90 + [9.0] * 10  # last 10 items carry half of the weight
    r0 = DistributedWeightedSampler(w, num_replicas=2, rank=0, num_samples=2000, seed=1)
    r1 = DistributedWeightedSampler(w, num_replicas=2, rank=1, num_samples=2000, seed=1)
    a, b = list(r0), list(r1)
    assert len(a) == len(b) == len(r0) == 1000
    both = a + b
    heavy = sum(i >= 90 for i in both) / len(both)
    assert 0.4 < heavy < 0.6  # about half the draws come from the heavy items
    r0.set_epoch(1)
    assert list(r0) != a  # a new epoch draws a new sequence
    r0.set_epoch(0)
    assert list(r0) == a  # and the same epoch is reproducible
    with pytest.raises(ValueError):
        DistributedWeightedSampler([0.0, 0.0])
    assert torch.is_tensor(r0.weights)


def test_shared_class_mapping_tables():
    from solar_shade_router.evaluation import (
        EXCLUDED,
        OURS_TO_SHARED,
        REF_TO_SHARED,
        confusion,
        iou_scores,
    )

    assert OURS_TO_SHARED.tolist() == [0, 1, 1, 2]  # building + impervious merge
    wc, io_ = REF_TO_SHARED["worldcover_2021"], REF_TO_SHARED["io_lulc_2023"]
    assert (wc[10], wc[95], wc[50], wc[60], wc[40], wc[80]) == (0, 0, 1, 1, 2, 2)
    assert wc[0] == EXCLUDED and wc[70] == EXCLUDED
    assert (io_[2], io_[7], io_[8], io_[5], io_[1], io_[11]) == (0, 1, 1, 2, 2, 2)
    assert io_[0] == EXCLUDED and io_[10] == EXCLUDED and io_[9] == EXCLUDED
    s = iou_scores(confusion(np.array([0, 1, 2, 2]), np.array([0, 1, 2, 1]), 3))
    assert s["per_class_iou"] == pytest.approx([1.0, 0.5, 0.5])


def test_edge_sampler_matches_definition_and_ignores_roofs():
    import networkx as nx

    from solar_shade_router.network import EdgeSampler

    g = Grid("EPSG:32646", left=0.0, top=100.0, res=2.0, width=50, height=50)
    shade = np.zeros((50, 50), np.float32)
    shade[:, 25:] = 1.0  # east half shaded
    G = nx.MultiDiGraph()
    for n, x in [(1, 10.0), (2, 40.0), (3, 70.0), (4, 95.0), (5, 30.0)]:
        G.add_node(n, x=x, y=50.0)
    G.add_edge(1, 2)  # sunny half
    G.add_edge(3, 4)  # shaded half
    G.add_edge(5, 3)  # crosses: 30 m to 70 m -> half sunny
    es = EdgeSampler(G, g, buffer_m=0.0)
    s = dict(zip(es.keys, es.sunlit(shade), strict=True))
    assert s[(1, 2, 0)] == pytest.approx(1.0)
    assert s[(3, 4, 0)] == pytest.approx(0.0)
    assert 0.35 < s[(5, 3, 0)] < 0.65
    # a roof (not open ground) next to the street is ignored
    roof = np.ones((50, 50), bool)
    roof[23:26, :] = False  # row 25 (y = 50 m) street with 2 rows of roof around
    open_ground = ~roof
    open_ground[24, :] = True
    es2 = EdgeSampler(G, g, open_ground=open_ground, buffer_m=2.0)
    s2 = dict(zip(es2.keys, es2.sunlit(shade), strict=True))
    assert s2[(1, 2, 0)] == pytest.approx(1.0)
    es2.attach(G, shade, "sun_x")
    assert G.edges[1, 2, 0]["sun_x"] == pytest.approx(1.0)


def test_h2_building_counts_and_scores():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_h2.py"
    spec = importlib.util.spec_from_file_location("eh2", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    truth = np.array([[1, 1], [0, 0]], bool)
    pred = np.array([[1, 0], [1, 0]], bool)
    mask = np.array([[1, 1], [1, 0]], bool)
    c = m.counts(pred, truth, mask)
    assert c.tolist() == [1, 1, 1]  # tp, fp, fn
    s = m.scores(c)
    assert s["iou"] == pytest.approx(1 / 3) and s["precision"] == pytest.approx(0.5)
