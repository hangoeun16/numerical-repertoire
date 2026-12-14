# Engagement extraction

The default extraction rules (v2) reproduce the rule order, overlap suppression, display normalisation and broad mode used in the published study. The extractor identifies candidates, not verified fictional engagement counters. False positives, quotation, repeated representations of one post and false negatives remain possible. No precision or recall estimate has been established.

```python
from numerical_repertoire.io import iter_conversations, messages
from numerical_repertoire.extract import extract_engagement, select_population

for conversation in iter_conversations("local-export-directory"):
    observations = extract_engagement(messages(conversation, policy="graph"))
    hearts = select_population(observations, kind="heart", format="exact_int")
```

Use `policy="legacy"` (timestamp ordering of active-path messages) and `rules="v2"` for published study reproduction. The message ordering policy and extraction rule version are independent. `select_population` defines a fresh counter sequence BEFORE lag analysis; never use it to reindex after ablation. During ablation retain original positions by filtering the selected sequence directly. Never join separate conversations or user and assistant streams. `reply_index` retains the original assistant reply index even when a reply contains no counter. `number_text` preserves the source token; `display` is the legacy normalised collision key. `unit` is the matched unit or empty string. Platform is unknown by default. Legacy abbreviated numeric expansion uses integer truncation; fractional unscaled numbers are not included. Formats distinguish integer, abbreviated decimal-place counts, and Korean units. The legacy rules include views and other engagement labels for reproducibility; new studies can restrict `kinds` explicitly.

## Rule versions

| Version | Numeric right boundary | Purpose |
|---|---|---|
| v2 (default) | `(?![\d,.])` | Reproduce the original study |
| v3 (opt-in) | `(?!\d\|[,.]\d)` | Allow terminal periods and commas without matching a prefix of a fractional or grouped number |

For example, `♡ 827.`, `Likes: 827.`, and `❤️ 1.2k.` were missed by v2
but are recovered by v3. In other cases v2 can drop a magnitude unit
through regex backtracking: `Likes: 40k.` becomes 40 rather than 40,000.
v3 recovers the complete token. An unscaled fractional number such as `1.5` or an
invalid grouping such as `1,20` is not reduced to an integer prefix.
This revision changes only the numeric right boundary. Context filters,
supported counter labels, rule precedence, and numeric normalization remain
unchanged. Accordingly, `♡ 1,204, 💬 38` still fails the conservative context
filter by default; broad mode (or an existing social cue) recovers the heart
count in v3, but the comment symbol is not supported by either version.

```python
observations = extract_engagement(messages(conversation, policy="graph"), rules="v3")
```

```sh
numerical-repertoire extract export.zip --rules v3 -o counters-v3.csv
```

The default remains v2 for study reproducibility. Prefer v3 for new analyses.
Record the rule version alongside
analysis outputs; the extraction CLI includes it in its stderr summary.
The counter CSV format is unchanged for compatibility.

## Archive-wide rule sensitivity

```sh
python scripts/compare_extraction_rules.py path/to/archive
```

By default, the script runs both rules on assistant text under the same
legacy ordering and conservative context filters. It compares **all**
selected messages, reports count changes by kind and model, and separately
reports the number of conversations and candidates meeting the historical
minimum of three counters under each rule. The minimum is configurable;
it affects only the threshold summary, not the all-message comparison.

Candidates are compared as multisets within each message, using kind,
canonical displayed value, expanded magnitude and format. Identical
occurrences at different positions are counted with multiplicity; the
comparison does not claim to align exact text spans. Both v3-only and
v2-only counts are reported, since overlap resolution can affect outputs.
No message text, counter values, source IDs or titles are emitted. Model and
kind labels are included. The difference measures sensitivity to the boundary
rule; it is not a recall/precision estimate or a count of validated true
positives. A separately annotated sample is necessary for overall extraction
quality estimates.

### Results on the study archive

With legacy ordering, assistant-only selection and conservative context
filters, the comparison covered 4,062 valid conversations and 75,950
assistant text messages. Seven messages in three conversations differed.

| Counter kind | v2 | v3 | v2-only | v3-only |
|---|---:|---:|---:|---:|
| Comment | 503 | 513 | 0 | 10 |
| Heart | 1,532 | 1,532 | 0 | 0 |
| Like | 341 | 352 | 4 | 15 |
| Share | 3 | 3 | 0 | 0 |
| Upvote | 1,755 | 1,755 | 0 | 0 |
| View | 93 | 93 | 1 | 1 |
| **Total** | **4,227** | **4,248** | **5** | **26** |

The two rules shared 4,222 candidate records. Both retained the same
27 conversations at the minimum of three candidates per conversation;
their candidate totals were 4,157 and 4,178.

Contextual inspection of all 31 differing candidate records identified
two error types:

- **Incorrect magnitude (five corrections).** v2 matched an integer
  prefix while omitting a trailing magnitude unit. v3 recovered the
  complete number and unit.
- **Omitted counter (21 recoveries).** One abbreviated count followed by
  a period and 20 engagement fields in structured fictional social-media
  content (ten likes and ten comments followed by commas) were recovered.

No new false positives were identified among the changed candidates.
This is a targeted contextual review, not independent human annotation
of all outputs. Unchanged candidates and counters missed by both rules
were not adjudicated; overall precision and recall remain unknown.
The heart and upvote candidate multisets were unchanged on this
archive under the specified settings.

Only aggregate counts are reported here. The private conversation text
and contextual review file are not included.

## Regression

Run `python scripts/verify_extraction.py ARCHIVE REFERENCE_CSV`. The script compares complete ordered per-conversation signatures without needing a private title mapping. Default minimum of three counters matches the original v2 default; `--broad` enables its optional broad rules. It reports unmatched or additional conversations instead of discarding them. Reference `number_text` is compared with grouping commas removed because the public CSV passed through Excel. This does not restore lost formatting. All other included signature fields are compared as recorded. It does not export raw text or identifiers. A later local archive run matched all 11 reference conversations and 4,077 counters, with 80 additional unverified candidates across 16 conversations. Redundant reference tokens lost to spreadsheet formatting were repaired from preserved displays for comparison only.

The CLI provides a counter-only export with sequential study labels. Python API observations may still contain internal source conversation keys: do not publish them directly. See [CLI privacy considerations](cli.md).
