"""Compare legacy-mode extraction to an anonymised reference CSV, without printing IDs/text."""

import argparse
import csv
import json
from collections import Counter, defaultdict

from numerical_repertoire.extract import extract_engagement
from numerical_repertoire.io import iter_conversations, messages


def reference_number_text(row):
    """Recover redundant number token from preserved display if Excel removed .0."""
    token = row["number_text"].replace(",", "")
    unit = (row["unit"] or "").lower()
    display = row["display"]
    if unit and display.endswith(unit):
        shown = display[: -len(unit)]
        if shown == token + ".0":
            return shown
    return token


def signature(rows):
    return tuple(
        (
            int(r["assistant_index"]),
            r["model"],
            r["kind"],
            int(float(r["value"])),
            r["display"],
            reference_number_text(r),
            r["unit"] or "",
            str(r["exact"]).lower(),
        )
        for r in rows
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive")
    ap.add_argument("reference")
    ap.add_argument("--min-numbers", type=int, default=3)
    ap.add_argument("--broad", action="store_true")
    args = ap.parse_args()
    groups = defaultdict(list)
    with open(args.reference, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            groups[row["study_id"]].append(row)
    expected = {
        key: signature(sorted(rows, key=lambda r: int(r["row_index"])))
        for key, rows in groups.items()
    }
    actual = Counter()
    invalid = 0
    for conv in iter_conversations(args.archive):
        try:
            rows = extract_engagement(messages(conv, policy="legacy"), broad=args.broad, rules="v2")
        except ValueError:
            invalid += 1
            continue
        if len(rows) < args.min_numbers:
            continue
        sig = tuple(
            (
                r.reply_index,
                r.model,
                r.kind,
                int(r.value),
                r.display,
                r.number_text.replace(",", ""),
                r.unit,
                str(not r.unit).lower(),
            )
            for r in rows
        )
        actual[sig] += 1
    matched = []
    for key, sig in expected.items():
        if actual[sig]:
            matched.append(key)
            actual[sig] -= 1
    print(
        json.dumps(
            {
                "reference_tokens_repaired": sum(
                    reference_number_text(r) != r["number_text"].replace(",", "")
                    for rows in groups.values()
                    for r in rows
                ),
                "expected_conversations": len(expected),
                "expected_counters": sum(map(len, expected.values())),
                "matched_studies": sorted(matched),
                "matched_counters": sum(len(expected[k]) for k in matched),
                "unmatched_studies": sorted(set(expected) - set(matched)),
                "additional_conversations": sum(actual.values()),
                "additional_counters": sum(len(s) * n for s, n in actual.items()),
                "invalid_paths": invalid,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
