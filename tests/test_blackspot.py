import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blackspot import (Crash, eb_expected, poisson_sf, rank_blackspots, scan,
                       spf_predicted)


def test_spf_scales_with_length_and_years():
    base = spf_predicted(10000, 0.5, 3)
    assert math.isclose(spf_predicted(10000, 1.0, 3), 2 * base)
    assert math.isclose(spf_predicted(10000, 0.5, 6), 2 * base)
    assert spf_predicted(20000, 0.5, 3) > base  # more traffic, more crashes


def test_eb_shrinks_toward_prediction():
    # observed far above predicted -> EB sits strictly between the two
    eb = eb_expected(observed=20, predicted=4.0, k=0.35)
    assert 4.0 < eb < 20.0
    # k = 0 means full trust in the SPF
    assert eb_expected(20, 4.0, k=0.0) == 4.0
    # a site exactly at prediction stays there
    assert math.isclose(eb_expected(4, 4.0), 4.0)


def test_poisson_sf_known_values():
    # P(X >= 1 | lam=1) = 1 - e^-1
    assert math.isclose(poisson_sf(1, 1.0), 1 - math.exp(-1), rel_tol=1e-9)
    # P(X >= 0) = 1; far-tail event is rare
    assert poisson_sf(0, 3.0) == 1.0
    assert poisson_sf(15, 3.0) < 0.001
    assert poisson_sf(2, 3.0) > poisson_sf(8, 3.0)


def _cluster(centre, n, severity="minor"):
    return [Crash(centre + (i - n / 2) * 0.01, severity) for i in range(n)]


def test_scan_finds_planted_cluster():
    crashes = _cluster(4.25, 14) + [Crash(0.3), Crash(9.8), Crash(12.1)]
    windows = scan(crashes, corridor_km=15, aadt=12000)
    best = max(windows, key=lambda w: w.observed)
    assert best.observed >= 12
    assert best.start_km <= 4.25 < best.end_km
    assert best.p_value < 0.01


def test_severity_weighting_and_peak_suppression():
    # fatal cluster vs larger PDO cluster: fatal window must rank first,
    # and overlapping windows of the same cluster must not repeat.
    crashes = _cluster(3.25, 6, "fatal") + _cluster(10.25, 12, "pdo")
    windows = scan(crashes, corridor_km=15, aadt=12000)
    ranked = rank_blackspots(windows, top_n=5)
    assert ranked[0].start_km <= 3.25 < ranked[0].end_km
    for i, a in enumerate(ranked):
        for b in ranked[i + 1:]:
            assert a.end_km <= b.start_km or b.end_km <= a.start_km


def test_empty_corridor_ranks_nothing():
    windows = scan([], corridor_km=10, aadt=8000)
    assert all(w.observed == 0 for w in windows)
    assert rank_blackspots(windows) == []


def test_invalid_inputs_raise():
    for bad in (lambda: Crash(-1), lambda: Crash(1, "deadly"),
                lambda: spf_predicted(0, 0.5, 3),
                lambda: scan([], corridor_km=0, aadt=1000)):
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")
