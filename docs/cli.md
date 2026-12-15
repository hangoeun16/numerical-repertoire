# Command-line interface

The CLI exposes the analysis modules without requiring Python scripting.
All commands run locally. Use `numerical-repertoire <command> --help`
for a full list of options.

## Extraction

```sh
numerical-repertoire extract export.zip -o counters.csv
numerical-repertoire extract directory-of-shards --title "Exact title" --policy legacy -o selected.csv
```

`--title` and `--conversation-id` select exact source strings, can be repeated,
and are never written into the output. They may be visible in your shell
history. Omit them to scan all valid records. `--author` selects either
assistant or user, and `--broad` uses the broader legacy matching rules.
Graph order is the default. It follows the active parent chain and excludes
explicitly hidden messages and unsupported content types. Legacy order
selects active-path user and assistant string text and sorts it by creation
time, reproducing the original study. The independent option
`--rules v2|v3` selects extraction rules. v2 is the default for reproduction;
v3 handles terminal periods and commas and is recommended for new analyses.
Both retain the same conservative context filters. See
[ordering](ingestion-audit.md#ordering) and [rule versions](extraction.md#rule-versions).
The extraction report on stderr includes counts of archive records, selected
conversations, malformed selected paths and counter candidates.
`--strict` fails on invalid selected active paths rather than skipping them.
An archive with no matching candidates exits with an error and writes no
file. The archive is read one shard at a time; only extracted candidates are
accumulated for CSV output.

## CSV schema

The extracted CSV is compatible with the earlier anonymised study CSV.
The first 12 columns are required for input; the last three are optional for
older CSVs and inferred/defaulted by the reader.

| Field | Meaning |
|---|---|
| study_id | Sequential study label for the source conversation |
| row_index | Counter position in that conversation/author extraction stream |
| assistant_index | Original zero-based assistant reply index; blank for user rows |
| role | assistant or user |
| main | Active-path flag |
| model | Model label from archive metadata |
| kind | Counter type, e.g. heart, upvote, like |
| value | Expanded numerical magnitude |
| exact | Exact integer flag |
| number_text | Matched number token, not surrounding text |
| unit | Abbreviation or Korean magnitude unit, if present |
| display | Canonical displayed-value match key |
| format | exact_int, abbr_int, abbr_Ndp, or ko_unit |
| platform | Platform grouping label; unknown by default |
| platform_source | Provenance of platform label; unknown by default |

Extraction labels C0001, C0002, etc. follow the valid conversation record
order independently of title filters for a given input. They are not stable
across different exports, shard arrangements, or modified archives. They
are local study labels, not cryptographic anonymisation. Do not combine
multiple extracts without explicitly assigning independent conversation labels.
For older study CSVs, the reader preserves canonical `display` even if
spreadsheet software changed the redundant number token.

Analysis output includes package version, command, serialized settings,
population keys, warnings, counts and results. Output paths and source
titles/IDs are not added to reports. JSON represents undefined rates with
null. A counter CSV supplied by the user must itself already use appropriate
study labels. The reader does not automatically anonymise arbitrary labels.

## Population selection

Use comma-separated values for:

- `--conversations C0001,C0002`, `--kinds heart,like`, `--models model-a,model-b`,
  `--formats exact_int,abbr_1dp`, `--platforms unknown`.
- `--pool model` explicitly pools models. `--pool kind,format,model` pools all
  three default axes, although conversation and author are always separate.
- `--group-by kind,format,model,platform` adds platform separation.
- `--min-value`, `--max-value`, and `--author` further restrict the sample.

The extraction position is compacted once after selecting a population.
Subsequent ablations preserve those positions. Reply indices are not
compacted. The historical GPT-6.2 suffix experiment first selected all exact
hearts and assigned counter positions, then kept GPT-6.2 observations:

```sh
numerical-repertoire ablate counters.csv --kind heart --format exact_int \
  --models gpt-6-2 --pool model --preserve-model-positions \
  --mode suffix --suffix 827 --blocks 0,25,50,100,200
```

The explicit position-policy flag requires both a model filter and model
pooling; it retains gaps left by the model filter. All other filters are
applied before assigning positions. On a multi-conversation CSV, specify
a study label with `--conversation` as necessary. Independently reselecting
the filtered data without this flag produces a different counter coordinate
system, not a faithful replay of that historical comparison.

## Analysis settings

`summary` defaults to frequencies, entropy, digit and suffix counts.
Choose `--mode windows`, `rolling`, `rarefaction`, or `suffix-progression`
for a specific output. Use `--sample-size`, `--resamples`, `--seed`,
`--window`, `--stride`, and `--exclude-leading-digit` as appropriate.
Suffix progression requires both `--suffix` and `--total-replies`, because
replies without counters cannot be recovered from a counter CSV; the total
must apply to the selected conversation and extraction policy. Small samples
may require smaller matching windows or top-k values. Rarefaction returns
aggregate summaries by default; use `--include-samples` to retain each draw.
The Python API continues to return both samples and aggregates.

`lag`, `permute`, and `ablate` share configuration:

- `--distance counter|reply`; `--scope all_pairs|cross_response|same_response`.
- `--metric exact|integer_suffix|decimal_digit`; `--suffix-width 3`.
- `--near 20 --far 300 --min-pairs 100`.
- `--magnitude-scheme original|narrow_5k|wide_10k|log_1.5|quantile_10|custom`.
- For custom cuts, `--magnitude-scheme custom --magnitude-edges 0,1000,5000,20000`.
  Infinity is implicit.

`lag --mode profile` uses the predefined intervals for the chosen distance
axis. `--mode within-near` compares same-response and cross-response pairs
within the near counter range. `--mode sensitivity` uses the existing 25
scheme/distance specifications, rather than custom near/far thresholds;
use individual near-far commands or the Python API for custom sweeps.

`permute` and `ablate` accept `--blocks 0,25,50,100,200`,
`--iterations 999`, `--seed 42`, and `--include-null`.
Block zero conditions on magnitude alone. For user counters without assistant
reply indices, use `--author user --distance counter --scope all_pairs --blocks 0`
with permutation or ablation. Reply-distance analysis retains the same numerical
near/far defaults as counter distance for reproducibility, but these thresholds
are measured in replies. Set suitable thresholds (e.g. `--near 5 --far 50`)
or use `lag --distance reply --mode profile`. A warning in the report identifies
near/far designs whose far threshold exceeds the observed reply span. `ablate --mode topk --ks 0,3,10,20`
removes frequent exact values; `--mode suffix --suffix 827` removes an integer
suffix family. `--weight-mode fixed_support_weights` is the default;
`--weight-mode adaptive` recomputes support and weights per condition.

## Publishing data and code

The package never needs the original archive in the repository. Keep it in a
separate private directory and write generated outputs outside the archive.
The ignore rules exclude common archive/output formats and private
directories. They are a guardrail only: ignored files already tracked by Git
remain tracked, and prior commits may contain deleted files.

Before making a repository public, inspect the staged changes, the complete
tracked file inventory, and historical file names and contents. Do not share
exports, source IDs, source titles, timestamps, real message samples, token
values tied to private contexts, API keys, or local environment configuration
without deliberate review. The sole bundled JSON example is synthetic.
