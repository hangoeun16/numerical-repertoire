# numerical-repertoire

Measuring numerical repetition in long LLM conversations.

A small, local-first Python package for extracting fictional social-media
engagement counters from ChatGPT conversation exports and studying how
their displayed values recur over time. It accompanies the essays
[*The Curious Case of 827*](https://hangoeun16.github.io/blog/2026/the-curious-case-of-827/) and
[*Numbers Have Neighbours*](https://hangoeun16.github.io/blog/2026/numbers-have-neighbours/).

The package separates archive parsing, counter extraction, population
selection, descriptive analysis, temporal comparison and conditional
randomisation. It is intended for exploratory behavioural analysis, not
general-purpose model evaluation or automatic interpretation of arbitrary
numbers.

## Research findings

- **Local repetition.** In two long fictional social-media conversations,
  same-magnitude counters matched 2.22× (Oxford) and 2.64× (New York) as
  often at distances of 1–20 counters as at distances of 300 or more.
- **Local frequency structure.** Shuffling within 25-reply blocks left no
  significant positive near–far residual in either conversation, whereas
  50-reply blocks did. This does not identify an exact reuse timescale.
- **Repetition beyond a favourite ending.** Removing the 827 suffix family
  from New York's GPT-6.2 sample barely changed the near–far gap (6.47 to
  6.30 percentage points, on fixed magnitude support).

## Install

Python 3.10 or later.

From a local checkout:

```sh
python -m pip install -e .
numerical-repertoire --help
```

For development and package builds:

```sh
python -m pip install -e ".[dev]"
ruff check src tests scripts
ruff format --check src tests scripts
python -m pytest -q
```

## Quickstart

Try the synthetic example included in the repository. It contains no real
user conversations. Use the `--pool model` option intentionally here because
the example contains two synthetic model labels.

```sh
numerical-repertoire extract examples/synthetic-conversation.json -o counters.csv

numerical-repertoire summary counters.csv --kind heart --pool model

numerical-repertoire lag counters.csv --kind heart --pool model \
  --near 3 --far 12 --min-pairs 1

numerical-repertoire permute counters.csv --kind heart --pool model \
  --near 3 --far 12 --min-pairs 1 --blocks 0,4,8 --iterations 199

numerical-repertoire ablate counters.csv --kind heart --pool model \
  --mode suffix --suffix 200 --near 3 --far 12 --min-pairs 1 \
  --blocks 0,4,8 --iterations 199
```

The small sample deliberately uses different distance thresholds and fewer
shuffles than the original study. For reporting, the package defaults to
999 permutations and a near/far comparison of 1–20 versus 300+ counters,
subject to common magnitude support. For the original research, see
[reproduction](#reproduction).

## Working with your own export

```sh
numerical-repertoire extract path/to/export.zip --title "Conversation title" \
  --rules v3 -o counters.csv

numerical-repertoire summary counters.csv --kinds heart,upvote -o summary.json

numerical-repertoire lag counters.csv --kind upvote --model gpt-6-2 \
  --format abbr_1dp --mode profile --distance reply -o reply-profile.json

numerical-repertoire permute counters.csv --kind heart --pool model \
  --near 20 --far 300 --blocks 0,25,50,100,200 \
  --iterations 999 --seed 42 -o permutation.json

numerical-repertoire ablate counters.csv --kind heart --pool model \
  --mode topk --ks 0,3,10,20 --blocks 0,25,100 -o topk.json
```

The extractor accepts an explicit ChatGPT JSON file, a directory containing
named `conversations*.json` shards (nonrecursive), or a ZIP containing such
shards. It follows the active conversation path and defaults to graph order.
Use `--policy legacy` when reproducing the original timestamp-ordered study.
Extraction rules are independent of ordering: `--rules v2` retains the
original matching behaviour (the default), while `--rules v3` handles
terminal periods and commas. Prefer v3 for new analyses; use v2 with
legacy ordering for study reproduction. The CLI exports counter candidates
rather than all messages.

Analyses are separated by conversation, author, kind, display format and
model by default. Use comma-separated filters and explicit pooling when
appropriate. The tools report mixed populations, settings and support counts,
rather than silently combining distinct formats or models.

- `extract`: candidate engagement counters; supports title/ID filters, broad
  extraction, graph/legacy ordering and author selection.
- `summary`: value frequency, entropy, digit/ending counts, matched windows,
  rarefaction, rolling summaries or suffix progression.
- `lag`: near/far or distance profiles, within/cross-response comparisons,
  same-magnitude collision rates and sensitivity analysis.
- `permute`: magnitude-only or magnitude-and-reply-block label shuffles.
- `ablate`: top-k or integer suffix-family removal, with adaptive or fixed
  support and weights.

Analysis commands emit JSON to stdout, or to the specified `-o` path.
Use `--help` on any command for its parameters. Output files are not overwritten
without `--force`. The same interface is accessible as
`python -m numerical_repertoire`.

See [CLI and data format](docs/cli.md) for the schema, configuration options,
position policy and privacy considerations.

## Python API

```python
from numerical_repertoire.io.counters import read_counters
from numerical_repertoire.config import SelectionConfig, LagConfig, PermutationConfig
from numerical_repertoire.selection import populations
from numerical_repertoire.lag import near_far
from numerical_repertoire.permutation import permutation_test

rows = read_counters("counters.csv")
for population in populations(rows, SelectionConfig(kinds=("heart",))):
    print(population.key, population.warnings)
    print(near_far(population.observations))
    print(permutation_test(
        population.observations,
        LagConfig(),
        PermutationConfig(iterations=999, seed=42),
    ))
```

## Methods

- [Export ingestion and archive audit](docs/ingestion-audit.md)
- [Counter extraction](docs/extraction.md)
- [Descriptive measures](docs/descriptive.md)
- [Temporal repetition and common support](docs/lag.md)
- [Conditional permutation and ablation](docs/permutation.md)

The exact collision key is the canonical displayed string, not the expanded
numeric value. Magnitude conditioning compares only pairs from the same
specified magnitude interval. The counter-distance near–far statistic
standardises over shared intervals using minimum-pair weights. Removal tests
preserve original positions. The package provides conditional null comparisons;
it does not establish causation or a precise timescale of numerical reuse.

## Reproduction

The repository includes synthetic tests and regression scripts. The anonymised
reference CSV from the study is separate and is not bundled with the software.
With your own copy of that CSV, run the following from the repository root:

```sh
python scripts/verify_descriptive.py path/to/engagement_public.csv
python scripts/verify_lag.py path/to/engagement_public.csv
python scripts/verify_permutation.py path/to/engagement_public.csv
```

The regression scripts check 15 descriptive measures, 105 temporal reference
quantities, and 173 permutation/ablation reference checks, respectively.
For the original archive-to-counter comparison:

```sh
python scripts/verify_extraction.py path/to/archive path/to/engagement_public.csv
```

These are checks against the specific archived study, not universal
performance measures. The original reference was reproduced across 11
conversations and 4,077 counters; the extractor also returned additional
unverified candidates. The synthetic tests and CI do not access the private
archive or reference CSV.

### Extraction-rule audit

Comparing v2 and v3 across 75,950 assistant text messages in 4,062 valid
conversations yielded 4,227 and 4,248 candidates, respectively (+0.497%).
Only seven messages in three conversations changed. A contextual review
of all 31 differing candidate records identified five incorrect magnitudes
corrected and 21 previously missed counters recovered, with no new false
positives identified among the changed candidates. Heart and upvote
candidates were unchanged. See the [rule comparison](docs/extraction.md#archive-wide-rule-sensitivity)
for the breakdown. This targeted review is not an independent human
annotation study or an estimate of overall precision or recall.

## Privacy and limitations

All analysis runs locally. No API key, LLM inference or network service is
needed. The extract command emits sequential study labels rather than source
conversation IDs, and does not export titles, message IDs, timestamps or raw
message text. Counter values, model labels, reply indices, and sequential
study labels may still be sensitive or linkable. Review any generated file
before sharing it; this is not a guarantee of anonymisation.

The extraction rules identify candidates rather than verified fictional
counters. Results depend on archive format, extraction, chosen population and
design. Shared magnitude support may be sparse; a smaller permutation
residual under temporal blocking does not establish causal copying or a
precise turnover period. P-values are exploratory and not adjusted for
multiple comparisons. See the methods documents for details.

## License

MIT.
