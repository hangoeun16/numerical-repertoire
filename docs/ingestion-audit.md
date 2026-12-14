# Ingestion audit

## Parsing the active conversation

ChatGPT JSON exports represent conversations as trees. Each conversation
record contains a `mapping` of node IDs to node records and a
`current_node` identifying the selected endpoint.

1. Start with the conversation-level `current_node`. Follow each node's
   `parent` in `mapping` to the root, rejecting broken or cyclic chains.
2. Reverse that chain to obtain root-to-end active-path order. Alternate
   branches are excluded.
3. Read non-empty string parts from `message.content.parts` for user and
   assistant roles. Graph policy also excludes explicitly hidden records and
   accepts only text or multimodal-text content types. Legacy policy instead
   sorts eligible messages by `create_time` (missing times sort as zero),
   retaining mapping order for ties.

Assistant reply indices are assigned to retained assistant messages before
counter extraction, so replies without counters remain part of reply distance.
The two policies can select or order messages differently on other exports.

## Archive counts

Local archive audit, 14 December 2026 (41 original conversation JSON shards).

| Metric | Count |
|---|---:|
| Raw records | 4,063 |
| Valid conversations | 4,062 |
| Invalid records | 1 |
| Duplicate IDs | 0 |
| Mapping nodes | 205,825 |
| Null or empty message nodes | 4,062 |
| Non-null message records | 201,763 |
| Alternative-branch message records | 22,771 |
| Active-path message records | 178,992 |
| Active-path records without non-empty string text | 29,809 |
| Active-path user text messages | 73,233 |
| Active-path assistant text messages | 75,950 |
| Active-path text messages | 149,183 |
| All-branch text messages | 170,189 |
| Alternative-branch text messages | 21,006 |

The single unidentified record lacks a valid mapping and ordinary conversation fields. Its exact nature is unknown. The historical count of 170,190 differs by one user message; the source of that discrepancy remains unverified.

## Ordering

Both policies selected the same nodes in all 4,062 valid conversations. Graph traversal and legacy timestamp sorting agreed in 4,001 and differed in 61: 59 timestamp inversions, one tie, one missing timestamp. In total, 1,804 message positions moved; 43 conversations had changed relative assistant ordering and 10 had changed relative user ordering. Reversed pairs: 2,543 total, 79 assistant-only.

Use graph order for new analyses; use legacy order to reproduce the published engagement study. Neither policy proves historical UI visibility. The audited hidden metadata field was missing from all 201,763 message records. Active content types: text 149,122; multimodal_text 1,133; reasoning_recap 18,580; thoughts 10,157. Content type and non-empty string content are distinct criteria.

No private conversation identifiers or raw text are included in this report. These aggregate counts were provided by local audit runs, not a rerun in the packaging environment.
