"""Compare v2 and v3 extraction candidates on the same local archive.

Output is aggregate counts only: no source IDs, titles, text, or counter values.
This is a rule sensitivity analysis, not a measurement of precision or recall.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from numerical_repertoire.extract import extract_engagement
from numerical_repertoire.io import ArchiveAudit, iter_conversations, messages


def _signature(rows):
    # Match within the same message, without relying on shifted counter positions.
    return tuple((r.kind, r.display, r.value, r.format) for r in rows)


def _accumulate(target, old, new):
    target["v2"] += sum(old.values())
    target["v3"] += sum(new.values())
    target["matched"] += sum((old & new).values())
    target["added"] += sum((new - old).values())
    target["removed"] += sum((old - new).values())


def _result(counts):
    old = counts["v2"]
    new = counts["v3"]
    return {
        "v2": old,
        "v3": new,
        "matched": counts["matched"],
        "v3_only": counts["added"],
        "v2_only": counts["removed"],
        "net_change": new - old,
        "net_change_pct": 100 * (new - old) / old if old else None,
    }


def compare_archive(
    path, *, policy="legacy", author="assistant", broad=False, min_counters=3, progress_every=0
):
    if not isinstance(min_counters, int) or isinstance(min_counters, bool) or min_counters < 1:
        raise ValueError("min_counters must be a positive integer")
    if author not in ("assistant", "user") or policy not in ("graph", "legacy"):
        raise ValueError("Invalid author or policy")
    if not isinstance(progress_every, int) or progress_every < 0:
        raise ValueError("progress_every must be a nonnegative integer")

    audit = ArchiveAudit()
    totals = Counter()
    by_kind = defaultdict(Counter)
    by_model = defaultdict(Counter)
    threshold = Counter()
    valid = invalid = selected_messages = changed_messages = changed_conversations = 0

    for conv in iter_conversations(path, audit):
        try:
            sequence = messages(conv, policy=policy)
        except (ValueError, KeyError, TypeError, AttributeError):
            invalid += 1
            continue
        valid += 1
        old_n = new_n = 0
        changed = False
        for message in sequence:
            if message.role != author:
                continue
            selected_messages += 1
            old_sequence = _signature(
                extract_engagement((message,), author=author, broad=broad, rules="v2")
            )
            new_sequence = _signature(
                extract_engagement((message,), author=author, broad=broad, rules="v3")
            )
            if old_sequence != new_sequence:
                changed_messages += 1
                changed = True
            old_n += len(old_sequence)
            new_n += len(new_sequence)
            old = Counter(old_sequence)
            new = Counter(new_sequence)
            _accumulate(totals, old, new)
            if old or new:
                _accumulate(by_model[message.model], old, new)
                kinds = {x[0] for x in old} | {x[0] for x in new}
                for kind in kinds:
                    _accumulate(
                        by_kind[kind],
                        Counter({x: n for x, n in old.items() if x[0] == kind}),
                        Counter({x: n for x, n in new.items() if x[0] == kind}),
                    )
        changed_conversations += int(changed)
        for rule, n in (("v2", old_n), ("v3", new_n)):
            if n >= min_counters:
                threshold[f"{rule}_conversations"] += 1
                threshold[f"{rule}_counters"] += n
        if old_n < min_counters <= new_n:
            threshold["v3_entrants"] += 1
        if new_n < min_counters <= old_n:
            threshold["v3_leavers"] += 1
        if old_n >= min_counters and new_n >= min_counters:
            threshold["both_conversations"] += 1
        if progress_every and valid % progress_every == 0:
            print(f"Compared {valid} valid conversations", file=sys.stderr, flush=True)

    threshold_keys = (
        "v2_conversations",
        "v3_conversations",
        "both_conversations",
        "v3_entrants",
        "v3_leavers",
        "v2_counters",
        "v3_counters",
    )
    return {
        "settings": {
            "policy": policy,
            "author": author,
            "broad": broad,
            "min_counters_for_threshold": min_counters,
            "rules": ["v2", "v3"],
        },
        "archive": asdict(audit),
        "valid_conversations": valid,
        "invalid_paths_or_messages": invalid,
        "selected_messages": selected_messages,
        "changed_messages": changed_messages,
        "changed_conversations": changed_conversations,
        "all_selected_candidates": _result(totals),
        "threshold_summary": {key: threshold[key] for key in threshold_keys},
        "by_kind": {key: _result(value) for key, value in sorted(by_kind.items())},
        "by_model": {key: _result(value) for key, value in sorted(by_model.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--policy", choices=("legacy", "graph"), default="legacy")
    parser.add_argument("--author", choices=("assistant", "user"), default="assistant")
    parser.add_argument("--broad", action="store_true")
    parser.add_argument("--min-counters", type=int, default=3)
    parser.add_argument("--progress-every", type=int, default=250)
    args = parser.parse_args()
    result = compare_archive(
        args.archive,
        policy=args.policy,
        author=args.author,
        broad=args.broad,
        min_counters=args.min_counters,
        progress_every=args.progress_every,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
