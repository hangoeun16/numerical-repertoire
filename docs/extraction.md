# Engagement extraction (Phase 2)

The extractor ports the matching rules of engagement_numbers_v2.py unchanged, including rule order, overlap suppression, display normalisation and broad mode. It extracts candidates, not verified fictional engagement counters. False positives, quotation, repeated representations of one post and false negatives remain possible. No precision or recall estimate has been established.

```python
from numerical_repertoire.io import iter_conversations, messages
from numerical_repertoire.extract import extract_engagement, select_population

for conversation in iter_conversations("local-export-directory"):
    observations = extract_engagement(messages(conversation, policy="graph"))
    hearts = select_population(observations, kind="heart", format="exact_int")
```

Use `policy="legacy"` for published study reproduction. `select_population` defines a fresh counter sequence BEFORE lag analysis; never use it to reindex after ablation. During ablation retain original positions by filtering the selected sequence directly. Never join separate conversations or user and assistant streams. `reply_index` retains the original assistant reply index even when a reply contains no counter. `number_text` preserves the source token; `display` is the legacy normalised collision key. `unit` is the matched unit or empty string. Platform is unknown by default. Legacy abbreviated numeric expansion uses integer truncation; fractional unscaled numbers are not included. Formats distinguish integer, abbreviated decimal-place counts, and Korean units. The legacy rules include views and other engagement labels for reproducibility; new studies can restrict `kinds` explicitly.

## Regression

Run `python scripts/verify_extraction.py ARCHIVE REFERENCE_CSV`. The example compares complete ordered per-conversation signatures without needing a private title mapping. Default minimum of three counters matches the original v2 default; `--broad` enables its optional broad rules. It reports unmatched or additional conversations instead of discarding them. Reference `number_text` is compared with grouping commas removed because the public CSV passed through Excel. This does not restore lost formatting. All other included signature fields are compared as recorded. It does not export raw text or identifiers. A later local archive run matched all 11 reference conversations and 4,077 counters, with 80 additional unverified candidates across 16 conversations. Redundant reference tokens lost to spreadsheet formatting were repaired from preserved displays for comparison only.

The current CLI provides a counter-only export with sequential study labels. Python API observations may still contain internal source conversation keys: do not publish them directly. See [CLI privacy considerations](cli.md).
