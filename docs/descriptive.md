# Descriptive analysis

The default population is one conversation, one author, one counter kind, one display format and one model. `SelectionConfig` accepts sequences of filter values; selection does not imply pooling. `group_by` defines grouping axes and `pool` explicitly removes axes from that grouping. Conversation and author are always separate. Selection is restricted to observations on the active conversation path. Platform is an optional grouping/filter axis; unknown labels are not inferred. Mixed kinds, formats, models or platforms are recorded in each population's `warnings`. Inspect those before interpreting results. The CLI exposes these settings through the `summary` command.

```python
from numerical_repertoire.config import SelectionConfig, DescribeConfig
from numerical_repertoire.selection import populations
from numerical_repertoire.describe import summary, suffix_counts, rarefaction

# observations: the original sequence emitted by extract_engagement
config = SelectionConfig(kinds=('heart', 'like'), pool=('kind',))
for population in populations(observations, config):
    print(population.key, population.warnings)
    print(summary(population.observations))
    print(suffix_counts(population.observations, width=3))
    print(config.to_dict())
```

The selected population is assigned dense counter positions once, in original extraction order. Preserve those positions for subsequent removal experiments: do not call `populations` on an ablated sample. Reply indices never change. Do not pass separately reindexed populations back to selection as if they were one original extraction stream. Use the legacy parser policy to reproduce the published ordering.

## Measures

- Exact displayed value frequency, all tied modes, distinct values, repeated-value share (including the first occurrence of a repeated value), Shannon entropy in bits, and pair collision percentage (without replacement).
- Expanded numerical minimum, maximum, median and linear-interpolated quartiles.
- Displayed digits, optionally excluding the first digit of each number. Abbreviations are not expanded for digit counting. Canonical display preserves decimal zeros even where the reference spreadsheet lost them.
- `ending_counts`: integer last digits or last displayed decimal digit for fractional abbreviations; integer abbreviations have no decimal ending. Widths above one apply only to exact integers. `suffix_counts` always restricts to exact integers with at least the requested width. For mixed formats, prefer separate ending summaries.
- `summary` includes the legacy decimal-8 percentage among decimal-bearing observations; this denominator differs from the published `.8k` proportion among all abbreviated upvotes when integer abbreviations are present. For that proportion, count displays ending in `.8k` and divide by all selected abbreviated upvotes.
- `matched_windows`: first, central and last equal-sized slices. `rarefaction`: independent samples without replacement within each draw, using NumPy default_rng and configurable seed. Its central 95% resampling interval is not a population confidence interval.
- `rolling`: complete windows only, with configurable width and stride. Windows overlap and are descriptive, not independent experiments.
- `suffix_progression`: reply-index portions using the full reply count as denominator for boundaries; only eligible exact integers contribute. Empty portions have null rates. The supplied reply count must include replies without counters.

Undefined percentages and entropy return `None` rather than zero. Distinct counts, repeated-value shares and empirical entropy depend on sample size. Neither uniform digit frequencies nor independent generation are assumed as normative baselines. These measures are descriptive; use [conditional permutation](permutation.md) for null comparisons.

## Reproduction

`python scripts/verify_descriptive.py PATH_TO_ENGAGEMENT_PUBLIC_CSV` checks published case-study values. Study labels and expected numbers appear only in this verification script, not in package analysis functions. The CSV is not bundled. Unit tests use synthetic records. `SelectionConfig` and `DescribeConfig` expose serialisable settings via `to_dict()`; the CLI persists them with analysis results. Random resampling uses the explicit seed and NumPy's default generator; exact cross-version reproducibility may depend on the NumPy version.
