# BD Road Crash Blackspot Screener

Rank crash **blackspots** along a Bangladeshi highway corridor properly — not by
raw crash counts, which mostly reward random spikes, but by combining three
standard road-safety ideas:

1. **Sliding-window scan** — every 0.5 km window (stepped by 0.1 km) along the
   corridor chainage collects the crashes inside it, so a cluster that straddles
   a fixed segment boundary is still found.
2. **Severity weighting (EPDO-style)** — fatal / serious / minor / PDO crashes
   carry configurable weights (default 10 / 5 / 2 / 1), so a short stretch with
   repeated fatal crashes can outrank a longer stretch of fender-benders.
3. **Empirical Bayes (EB) correction** — the observed count is shrunk toward
   the count predicted by a safety performance function (SPF),

   ```
   predicted = a · (AADT/1000)^b · window_km · years
   w         = 1 / (1 + k · predicted)        (k = overdispersion)
   EB        = w · predicted + (1 − w) · observed
   ```

   This is the EB form used in the Highway Safety Manual and directly counters
   **regression-to-the-mean**: a site that looks terrible this year partly by
   luck is pulled back toward what its traffic volume predicts. Windows are
   ranked by severity-weighted **excess** (EB − predicted, i.e. potential for
   improvement), with a Poisson tail probability as a significance flag, and
   overlapping copies of the same cluster are suppressed so the ranked list
   shows distinct blackspots.

**Live demo:** https://heijahid.github.io/bd-road-crash-blackspot/
(paste your own `chainage_km,severity` lines, or explore the built-in sample)

## Why this framing

Bangladesh highway safety work often starts from lists of "accident-prone
spots" based on raw counts over one year. That is exactly the setting where
regression-to-the-mean bites: treat the worst-looking spot, crashes fall next
year even if the treatment did nothing, and the next real blackspot is missed.
This tool makes the EB correction, severity weighting and window scan explicit
and inspectable in ~200 lines, in both Python and the browser.

## Data honesty

- The bundled sample (`data/sample_crashes_synthetic.csv`, and the demo's
  pre-filled data) is **synthetic**: 93 crashes generated with a fixed seed,
  background crashes plus planted clusters near km 4.2, 11.7 and 16.9 on a
  fictional 20 km corridor. It demonstrates the method; it describes no real road.
- The default SPF coefficients (`a = 0.35`, `b = 0.85`, `k = 0.35`) and severity
  weights are **illustrative**, not calibrated to Bangladesh data. For real use,
  calibrate the SPF on comparable corridors and use verified crash records
  (police / RHD), then confirm candidate sites with a road safety audit.
- Chainage-only screening ignores geometry, junction type, speed, roadside
  hazards and exposure differences within the corridor. It is a screening step,
  not a diagnosis and not a substitute for professional judgement.

## Usage

Python (no dependencies):

```bash
python3 blackspot.py data/sample_crashes_synthetic.csv \
    --corridor-km 20 --aadt 14000 --years 3
```

```
93 crashes on 20.0 km; predicted/window = 4.95 (illustrative SPF)
rank chainage (km)   obs   fatal  weighted  EB      excess  p
1    4.1-4.6         19    4      75        13.86   8.91    0.0000
2    11.6-12.1       15    5      82        11.32   6.37    0.0002
3    16.7-17.2       10    1      34        8.15    3.20    0.0300
```

The three planted clusters are recovered as the top three, in severity order.
Your own data: a CSV with header `chainage_km,severity,year`
(severity ∈ fatal / serious / minor / pdo; year optional), or import the module:

```python
from blackspot import load_crashes_csv, scan, rank_blackspots
crashes = load_crashes_csv("my_corridor.csv")
windows = scan(crashes, corridor_km=42.5, aadt=18500, years=3)
for w in rank_blackspots(windows, top_n=10):
    print(w.start_km, w.end_km, w.observed, round(w.eb_expected, 2), round(w.p_value, 4))
```

## Tests

```bash
python3 -m pytest tests/ -q
```

7 tests: SPF scaling, EB shrinkage bounds (including k = 0), Poisson tail
against known values, planted-cluster recovery, severity ranking with
non-overlapping peak suppression, empty corridor, and input validation.

## Limitations

- Illustrative SPF/weights until locally calibrated (see Data honesty).
- One AADT for the whole corridor; segment-wise exposure is future work.
- Under-reporting of minor/PDO crashes in real records biases severity mixes.

Educational screening tool — not a substitute for a road safety audit or
professional design judgement.

## License

MIT
