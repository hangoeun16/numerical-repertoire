# Conditional permutation and ablation

The primary statistic is the magnitude-conditioned near–far collision gap
from [temporal repetition](lag.md), measured in percentage points. The
permutation test compares that statistic with conditional label shuffles.
Ablation compares the statistic
before and after removing frequent exact displayed values or integer suffix
families. These are observational comparisons, not causal experiments.

## Conditional permutation

```python
from numerical_repertoire.config import SelectionConfig, LagConfig, PermutationConfig
from numerical_repertoire.selection import populations
from numerical_repertoire.permutation import permutation_test

settings = PermutationConfig(iterations=999, seed=42, blocks=(0, 25, 50, 100, 200))
design = LagConfig(near_max=20, far_min=300, min_pairs=100)
for p in populations(observations, SelectionConfig(kinds=('heart',))):
    print(p.key, p.warnings)
    result = permutation_test(p.observations, design, settings)
    print(result['tests'])
```

The default test uses counter distance and all pairs. Each shuffle permutes
the **labels** of eligible counters, not their positions or magnitude-bin
memberships. It leaves the magnitude interval, pair masks, support and
normalized weights unchanged.

- Block zero: shuffle labels within magnitude intervals only.
- Block B > 0: shuffle within the intersection of magnitude interval and
  `reply_index // B`. Blocks are anchored at reply index zero, not at the
  first observed counter. Replies without eligible counters still count
  toward distance and block boundaries.
- Strata containing one observation or only a single label are unchanged.
  For suffix/decimal metrics, ineligible observations remain ineligible;
  the permutation is conditional on that eligibility as well.
- Reply-dependent analyses require reply indices. Counter-distance analyses
  with block zero can also operate on user observations lacking reply indices.

For R shuffled gaps, the one-sided Monte Carlo p-value is

    (1 + number of shuffled gaps >= observed gap) / (R + 1)

up to a floating-point tolerance of 1e-10 percentage points. With 999
permutations the minimum reportable p-value is 0.001. The residual is observed
gap minus the mean of the shuffled gaps. The central 95% null interval is
an empirical reference interval, **not** a confidence interval for an
underlying population effect. An empty common support returns null statistics
and zero completed permutations. When no labels can move and support exists,
the null is degenerate at the observed gap and p = 1.

The seed is combined with the block size to initialize a NumPy RNG independently
for each block. Reordering or adding block sizes does not change an existing
block's result. This design differs from the original study's sequential random-number streams:
observed gaps reproduce exactly, but archived Monte Carlo estimates need not
be bit-for-bit identical. Exact reproducibility assumes the same data, design,
settings and compatible NumPy version.

Set `include_null=True` to retain every simulated gap, or leave it false to
keep the output compact. Results include the observed near and far rates,
pair counts, support and normalized weights, resolved magnitude boundaries,
both configs, movable-counter count, null mean, null standard deviation,
null interval, residual, and p-value for each block. The pair arrays are
constructed once per population/condition and reused for all simulations.
Temporary enumeration is chunked, but memory for stored eligible pairs and
runtime can grow quadratically for large conversations.

## Top-k removal

```python
from numerical_repertoire.ablation import topk_ablation, suffix_ablation

p = populations(observations, SelectionConfig(kinds=('upvote',)))[0]
r = topk_ablation(p.observations, ks=(0, 1, 3, 5, 10, 20),
                 lag_config=design, config=settings)
```

Rank exact displayed strings by descending global frequency, breaking ties
lexicographically. Rank once on the baseline population. Remove nested sets
of the first k labels, including every occurrence of each selected label.
The baseline (k=0) is included automatically. Choose k below the number
of distinct values; use smaller k for small samples. Each removal retains
original counter positions and original reply indices. A removed position
is a gap, not an invitation to reindex.

Two weighting modes:

- `fixed_support_weights` (default): intersect eligible magnitude intervals
  across all requested removal conditions, including the baseline. Use the
  baseline minimum-pair weights restricted to the intersection. These weights
  are identical in every condition.
- `adaptive`: recompute common support and weights in each condition separately;
  comparisons are less directly comparable because support may differ.

Both modes resolve the magnitude edges on the baseline population, even for
quantile-derived/custom schemes. Removing a value never changes a remaining
counter's magnitude interval. No eligible shared support means the fixed
comparison is undefined; the module does not silently switch to adaptive mode.

## Suffix-family removal

```python
r = suffix_ablation(p.observations, '827', lag_config=design, config=settings)
```

The suffix must be an ASCII digit string, preserving leading zeros such as
'007'. Only exact integer displays long enough to have the specified suffix
are removed; abbreviated displays are not removed based on expanded values.
The function evaluates baseline and remaining samples with the same fixed
support and baseline weights by default.

**Historical model-filter detail.** The New York GPT-6.2 suffix experiment
first assigned positions to all exact hearts, then retained GPT-6.2 rows
without reindexing. To reproduce it, explicitly pool the models first and
filter the existing observations, passing the resulting subsequence directly
to this module. Selecting a fresh GPT-6.2 population instead compacts its
counter positions and changes the estimand. The verification script preserves
the historical positions. This distinction should be recorded when reporting
results.

## Inference and limitations

Magnitude-only shuffling assumes conditional exchangeability of labels within
the magnitude interval; block shuffling further conditions on local counts.
Neither assumes a uniform distribution of numbers. Smaller blocks preserve
more local frequency structure; a smaller residual does not imply a precise
turnover timescale or a proven absence of local dependence.

A shuffle of individual counters generally does not preserve within-reply
avoidance of exact matches. Counting only cross-response pairs can therefore
produce a positive residual even without copying between replies. Treat the
all-pairs test as primary for the original study; cross-response tests are
diagnostic. Top-k and suffix removal are descriptive sensitivity analyses,
not estimates of the causal effect of the removed values. The remaining
samples and power differ. Multiple block sizes and removal conditions are
exploratory; p-values are not multiplicity-adjusted.

## Verification

```sh
python -m pytest tests/ -q
python scripts/verify_permutation.py PATH_TO_ENGAGEMENT_PUBLIC_CSV
```

The reference regression checks deterministic observed gaps, support and
sample/pair counts where archived, against the full top-k tables and the
primary/suffix records. It also compares new null means with historical
means using a numerical tolerance for Monte Carlo variation (at least 0.15
percentage points, increased for noisier runs). This is a regression guard,
not a hypothesis test. It does not demand equal p-values across independent
random streams. The full default run performs 999 shuffles per primary and
suffix test and fresh 999-shuffle all-pairs checks at k=0 and k=20 for Oxford
and New York at block 25. The other top-k checks test observed quantities
with a one-draw smoke test; their p-values are not reported. Synthetic tests
cover exact small-sample null enumeration, seeded reproducibility, scopes,
strata, p-value calculation, empty support, and ablation invariants.

Passing the regression confirms reproducibility on the anonymized reference
CSV, not extraction validity on unseen chats.
