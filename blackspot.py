"""Road crash blackspot screening for a single corridor (chainage based).

Method
------
1. Sliding-window scan along the corridor chainage: every window of a fixed
   length (default 0.5 km, stepped by 0.1 km) collects the crashes inside it.
2. Severity weighting (EPDO-style): fatal / serious / minor / PDO crashes get
   configurable weights, so a window with a few fatal crashes can outrank a
   window with many property-damage-only crashes.
3. Empirical Bayes (EB) correction for regression-to-the-mean: the observed
   count in a window is shrunk toward the count predicted by a safety
   performance function (SPF),

       predicted = a * (AADT / 1000) ** b * window_km * years
       w         = 1 / (1 + k * predicted)          (k = overdispersion)
       EB        = w * predicted + (1 - w) * observed

   This is the standard EB form used in the Highway Safety Manual. The SPF
   coefficients a, b and k must come from a locally calibrated model; the
   defaults here are illustrative only and are labelled as such.
4. Poisson tail probability P(X >= observed | predicted) as a simple
   significance flag for each window.
5. Greedy non-overlapping peak selection, so the ranked list reports distinct
   blackspots instead of ten overlapping copies of the same cluster.

Educational / screening tool only. It does not replace a road safety audit,
site investigation, or locally calibrated safety analysis.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field

SEVERITIES = ("fatal", "serious", "minor", "pdo")
DEFAULT_WEIGHTS = {"fatal": 10.0, "serious": 5.0, "minor": 2.0, "pdo": 1.0}


@dataclass
class Crash:
    chainage_km: float
    severity: str = "pdo"
    year: int | None = None

    def __post_init__(self):
        if self.chainage_km < 0:
            raise ValueError("chainage_km must be >= 0")
        self.severity = self.severity.strip().lower()
        if self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}")


@dataclass
class Window:
    start_km: float
    end_km: float
    observed: int = 0
    weighted: float = 0.0
    by_severity: dict = field(default_factory=lambda: {s: 0 for s in SEVERITIES})
    predicted: float = 0.0
    eb_expected: float = 0.0
    excess: float = 0.0          # EB expected - predicted (potential for improvement)
    p_value: float = 1.0


def load_crashes_csv(path: str) -> list[Crash]:
    """CSV with header: chainage_km,severity[,year]. Severity optional."""
    crashes = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            crashes.append(Crash(
                chainage_km=float(row["chainage_km"]),
                severity=(row.get("severity") or "pdo"),
                year=int(row["year"]) if row.get("year") else None,
            ))
    return crashes


def spf_predicted(aadt: float, window_km: float, years: float,
                  a: float = 0.35, b: float = 0.85) -> float:
    """Illustrative SPF. Calibrate a, b locally before any real use."""
    if aadt <= 0 or window_km <= 0 or years <= 0:
        raise ValueError("aadt, window_km and years must be positive")
    return a * (aadt / 1000.0) ** b * window_km * years


def eb_expected(observed: float, predicted: float, k: float = 0.35) -> float:
    if k < 0:
        raise ValueError("overdispersion k must be >= 0")
    w = 1.0 / (1.0 + k * predicted)
    return w * predicted + (1.0 - w) * observed


def poisson_sf(observed: int, lam: float) -> float:
    """P(X >= observed) for X ~ Poisson(lam), via the regularised gamma."""
    if observed <= 0:
        return 1.0
    if lam <= 0:
        return 0.0
    # P(X >= n) = gammainc(n, lam) / Gamma(n)  (lower regularised)
    return _gammainc_lower_reg(float(observed), lam)


def _gammainc_lower_reg(a: float, x: float) -> float:
    """Regularised lower incomplete gamma P(a, x), series / continued fraction
    (Numerical Recipes gammp)."""
    if x < 0 or a <= 0:
        raise ValueError("bad arguments")
    if x == 0:
        return 0.0
    gln = math.lgamma(a)
    if x < a + 1.0:  # series representation
        ap, total, delta = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap += 1.0
            delta *= x / ap
            total += delta
            if abs(delta) < abs(total) * 1e-14:
                break
        return total * math.exp(-x + a * math.log(x) - gln)
    # continued fraction for Q(a, x), then P = 1 - Q
    tiny = 1e-300
    b, c, d = x + 1.0 - a, 1.0 / tiny, 1.0 / (x + 1.0 - a)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    q = math.exp(-x + a * math.log(x) - gln) * h
    return 1.0 - q


def scan(crashes: list[Crash], corridor_km: float, aadt: float, years: float = 3.0,
         window_km: float = 0.5, step_km: float = 0.1,
         weights: dict | None = None, spf_a: float = 0.35, spf_b: float = 0.85,
         k: float = 0.35) -> list[Window]:
    if corridor_km <= 0 or window_km <= 0 or step_km <= 0:
        raise ValueError("corridor_km, window_km, step_km must be positive")
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    predicted = spf_predicted(aadt, window_km, years, spf_a, spf_b)
    windows, start = [], 0.0
    while start + window_km <= corridor_km + 1e-9:
        w = Window(start_km=round(start, 6), end_km=round(start + window_km, 6),
                    predicted=predicted)
        for c in crashes:
            if w.start_km <= c.chainage_km < w.end_km or (
                    c.chainage_km == corridor_km == w.end_km):
                w.observed += 1
                w.weighted += weights[c.severity]
                w.by_severity[c.severity] += 1
        w.eb_expected = eb_expected(w.observed, predicted, k)
        w.excess = w.eb_expected - predicted
        w.p_value = poisson_sf(w.observed, predicted)
        windows.append(w)
        start += step_km
    return windows


def rank_blackspots(windows: list[Window], top_n: int = 10,
                    min_observed: int = 3) -> list[Window]:
    """Greedy peak picking: highest severity-weighted EB excess first, then
    suppress any window overlapping an already-chosen blackspot."""
    def score(w: Window) -> float:
        # severity-weighted excess: scale EB excess by mean severity weight
        mean_w = w.weighted / w.observed if w.observed else 0.0
        return w.excess * mean_w

    candidates = sorted((w for w in windows
                         if w.observed >= min_observed and w.excess > 0),
                        key=score, reverse=True)
    chosen: list[Window] = []
    for w in candidates:
        if any(w.start_km < c.end_km and c.start_km < w.end_km for c in chosen):
            continue
        chosen.append(w)
        if len(chosen) >= top_n:
            break
    return chosen


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csv", help="crash CSV: chainage_km,severity[,year]")
    p.add_argument("--corridor-km", type=float, required=True)
    p.add_argument("--aadt", type=float, required=True)
    p.add_argument("--years", type=float, default=3.0)
    p.add_argument("--window-km", type=float, default=0.5)
    args = p.parse_args()

    crashes = load_crashes_csv(args.csv)
    windows = scan(crashes, args.corridor_km, args.aadt, args.years, args.window_km)
    print(f"{len(crashes)} crashes on {args.corridor_km} km; "
          f"predicted/window = {windows[0].predicted:.2f} (illustrative SPF)")
    print(f"{'rank':<5}{'chainage (km)':<16}{'obs':<6}{'fatal':<7}"
          f"{'weighted':<10}{'EB':<8}{'excess':<8}{'p':<8}")
    for i, w in enumerate(rank_blackspots(windows), 1):
        print(f"{i:<5}{w.start_km:.1f}-{w.end_km:.1f}      {w.observed:<6}"
              f"{w.by_severity['fatal']:<7}{w.weighted:<10.0f}"
              f"{w.eb_expected:<8.2f}{w.excess:<8.2f}{w.p_value:<8.4f}")
