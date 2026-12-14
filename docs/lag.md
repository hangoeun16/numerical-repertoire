# Temporal repetition

This module measures how often two displayed counters match at different
distances within one selected conversation. It is descriptive; it does not
perform a permutation test or estimate a causal effect.

## Selecting observations

Use [population selection](descriptive.md) to select and group counters first. Conversation and author remain
separate. Kind, format and model remain separate unless deliberately pooled.
Inspect population warnings before computing a comparison.

```python
from numerical_repertoire.config import SelectionConfig, LagConfig
from numerical_repertoire.selection import populations
from numerical_repertoire.lag import near_far, lag_profile, within_near, sensitivity

selection = SelectionConfig(kinds=('heart',), formats=('exact_int',))
for p in populations(observations, selection):
    print(p.key, p.warnings)
    print(near_far(p.observations))
    print(lag_profile(p.observations, LagConfig(distance='reply')))
    print(within_near(p.observations))
```

Counter positions are assigned densely by selection **once**, before analysis.
Filtering them later must not compact the positions. Reply indices are the
original assistant-reply indices, including replies without extracted counters.
For historical results use the [legacy message-ordering policy](ingestion-audit.md#ordering).

## Distances and matches

- Counter distance: difference in selected counter positions. Primary
  near/far specification: 1–20 versus 300 or more.
- Reply distance: difference in original assistant-reply indices. Distance
  zero means within the same reply. Default reply profile: same, 1, 2–5,
  6–20, 21–50, 51+. When near/far uses reply distance, near includes zero
  unless the scope excludes same-reply pairs.
- Counter profile: 1–5, 6–20, 21–50, 51–100, 101–299, 300+.
- Pair scope: all pairs (default), cross-response pairs, or same-response
  pairs. Reply-dependent analyses require nondecreasing, nonmissing reply
  indices in counter order.
- Exact collision: equality of canonical displayed strings, not expanded
  numerical values. For example, `1.8k` and `1800` do not exactly match.
- Integer suffix: last `suffix_width` digits (default three) among exact
  integers with at least that many digits, ignoring leading zeros for
  eligibility. Shorter integers and abbreviations are not eligible.
- Decimal digit: last displayed fractional digit of a canonical abbreviated
  number (k, m, 만, 천). Integer abbreviations and exact integers are not
  eligible. The Oxford replication selects one-decimal k displays.
  Compare like formats and labels whenever possible.

Every eligible unordered pair is counted once. No pair crosses a conversation
boundary. The same/cross-response comparison within a near counter range
(`within_near`) is separate from the profile by reply distance.

## Magnitude conditioning

Magnitude bins use expanded values, with left-inclusive, right-exclusive
boundaries. The original cut points are 0, 1k, 5k, 10k, 20k, 40k and 80k;
the last bin extends without bound.

For each band and magnitude bin, count eligible pairs and exact or pattern
matches. Keep only bins with at least `min_pairs` eligible pairs (default 100)
in **every band being compared**. Let the raw weight of a retained bin be its
minimum pair count across those bands. Normalize these weights to sum to one.
The standardized rate in each band is the weighted average of its within-bin
rates. The near–far gap is expressed in percentage points (not percent change).
The ratio is near rate divided by far rate.

The breakdown preserves all bins, even those outside common support. The
`raw_same_bin_pct` field pools all eligible same-bin pairs without applying
common-support weights. The standardized `rate_pct` is not the fraction
`matches / pairs` in the supported subset unless the weights happen to agree.
Undefined quantities are null, including the ratio when the far rate is zero.
An empty common support is not evidence of zero effect.

## Custom designs

```python
from numerical_repertoire.lag import DistanceBand, compare

design = LagConfig(
    near_max=10, far_min=200, min_pairs=50,
    magnitude_scheme='custom', magnitude_edges=(0, 1000, 5000, 20000),
)
r = near_far(p.observations, design)

r = compare(p.observations, (
    DistanceBand('adjacent', 1, 1),
    DistanceBand('near', 2, 10),
    DistanceBand('far', 100, None),
), LagConfig(distance='reply', scope='cross_response', min_pairs=50))
```

Custom magnitude edges start at zero and increase strictly; infinity is
implicit. Distance bands use inclusive integer bounds, with an unbounded
upper end represented by `None`. A band's scope further restricts the global
scope. Distinct bands need unique names; custom bands may overlap deliberately.

Sensitivity analysis defaults to 25 specifications: original, fixed 5k,
fixed 10k, log-ratio 1.5, and empirical deciles crossed with distances
20/300, 10/200, 50/300, 20/200 and 20/400. Equal quantile cut points are
collapsed; data-derived edges and common support may change across settings.
Treat these as descriptive checks, not independent experiments. Report
support counts and avoid emphasizing extreme ratios supported by few bins.

## Output

Each result contains the complete LagConfig, resolved finite magnitude cuts,
population size, common-support bin count, per-band inclusive bounds/scope,
standardized rates, raw same-bin rates and counts, and a per-band/per-bin
table with pair counts, matches, support flags and normalized weights.
The unbounded magnitude upper end is represented by null. Near/far results
also include the gap and ratio. Results are JSON-serializable; the CLI exposes them via the `lag` command.

Pair enumeration uses NumPy in chunks of up to 128 left endpoints, avoiding
a complete quadratic-sized pair matrix in memory. Runtime still grows
quadratically for a single large population; this is designed for individual
conversation counter streams rather than every pair in an entire archive.

## Reproduction

With the package installed locally:

```sh
python -m pytest tests/ -q
python scripts/verify_lag.py PATH_TO_ENGAGEMENT_PUBLIC_CSV
```

The verification script uses the package CSV reader and population selection,
checks the Oxford and New York primary all/cross-response comparisons,
all 50 recorded sensitivity rows, and 48 recorded reply-distance and
near-within/cross-response rows (including the GPT-6.2-only subset).
The sensitivity references are rounded to four decimal places in the
archived research log; full-precision reply-distance references come from
the archived summary CSV. Synthetic unit tests independently check pair
enumeration, weighting, boundaries, eligibility and empty support.
No conversation text or observation CSV is bundled.

[Conditional permutation and ablation](permutation.md) provide additional comparisons. In particular,
shuffling counters within a reply block need not preserve within-reply
avoidance of exact matches. A cross-response residual under such a shuffle
does not by itself demonstrate copying across replies. The all-pairs design
remains the primary analysis.
