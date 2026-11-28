"""End-to-end smoke test on the synthetic city. Must run in under a minute on CPU."""

import time

from solar_shade_router.demo import run_demo


def test_smoke_demo(tmp_path):
    t0 = time.time()
    out = run_demo(results_dir=tmp_path, log=True)
    assert time.time() - t0 < 60
    assert set(out["hours"]) == {9, 12, 15}
    for h in out["hours"].values():
        # Shade-aware route is never sunnier than the shortest route, and never shorter
        assert h["shade_aware"]["sunlit_m"] <= h["shortest"]["sunlit_m"] + 1e-9
        assert h["shade_aware"]["length_m"] >= h["shortest"]["length_m"] - 1e-9
    assert (tmp_path / "smoke_demo").exists()
