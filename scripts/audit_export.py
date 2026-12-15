"""Audit archive ingestion; output aggregate counts only, never private text or IDs."""

import argparse
import json
from collections import Counter
from dataclasses import asdict

from numerical_repertoire.io import ArchiveAudit, audit_messages, iter_conversations
from numerical_repertoire.io.chatgpt import active_path, messages

HISTORICAL = {"user": 83564, "assistant": 86626}


def audit_detail(conversation):
    path = set(active_path(conversation.raw))
    detail = Counter()
    hidden_flags = Counter()
    for key, entry in conversation.raw["mapping"].items():
        msg = entry.get("message")
        if not msg:
            continue
        branch = "active" if key in path else "alternative"
        role = (msg.get("author") or {}).get("role", "unknown")
        content = msg.get("content") or {}
        meta = msg.get("metadata") or {}
        parts = content.get("parts")
        text = "\n".join(p for p in parts if isinstance(p, str)) if isinstance(parts, list) else ""
        detail[f"{branch}_content_type_{content.get('content_type') or 'unknown'}"] += 1
        flag = "is_visually_hidden_from_conversation"
        status = (
            "missing"
            if flag not in meta
            else "true"
            if meta[flag] is True
            else "false"
            if meta[flag] is False
            else "other"
        )
        hidden_flags[f"{branch}_{status}"] += 1
        if status == "true" and text.strip() and role in HISTORICAL:
            detail[f"{branch}_hidden_with_string_text_{role}"] += 1
        if role in HISTORICAL and text.strip():
            detail[f"all_branches_string_text_{role}"] += 1
            detail[f"{branch}_string_text_{role}"] += 1
            if content.get("content_type") in ("text", "multimodal_text"):
                detail[f"all_branches_text_type_{role}"] += 1
    graph = messages(conversation, policy="graph")
    legacy = messages(conversation, policy="legacy")
    g = [m.node_id for m in graph]
    legacy_ids = [m.node_id for m in legacy]
    gs, ls = set(g), set(legacy_ids)
    seq = Counter(
        {
            "conversations_compared": 1,
            "same_membership": int(gs == ls),
            "same_order": int(g == legacy_ids),
            "different_membership": int(gs != ls),
            "same_membership_different_order": int(gs == ls and g != legacy_ids),
            "graph_only_nodes": len(gs - ls),
            "legacy_only_nodes": len(ls - gs),
            "same_full_message_records": int(graph == legacy),
        }
    )
    return detail, hidden_flags, seq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    args = parser.parse_args()
    audit = ArchiveAudit()
    totals, detail, flags, seq = Counter(), Counter(), Counter(), Counter()
    valid = invalid = 0
    for conversation in iter_conversations(args.path, audit):
        try:
            basic = audit_messages(conversation)
            d, f, s = audit_detail(conversation)
        except (ValueError, KeyError, TypeError, AttributeError):
            invalid += 1
            continue
        totals.update(basic)
        detail.update(d)
        flags.update(f)
        seq.update(s)
        valid += 1
    hidden = {
        f"{branch}_{status}": flags[f"{branch}_{status}"]
        for branch in ("active", "alternative")
        for status in ("true", "false", "missing", "other")
    }
    reconciliation = {}
    for role, old in HISTORICAL.items():
        new = detail[f"all_branches_string_text_{role}"]
        reconciliation[role] = {
            "historical": old,
            "all_branches_string_text": new,
            "difference_from_historical": new - old,
            "all_branches_text_type": detail[f"all_branches_text_type_{role}"],
            "active_string_text": detail[f"active_string_text_{role}"],
            "alternative_string_text": detail[f"alternative_string_text_{role}"],
        }
    reconciliation["total"] = {
        k: sum(reconciliation[r][k] for r in HISTORICAL) for k in reconciliation["user"]
    }
    print(
        json.dumps(
            {
                "archive": asdict(audit),
                "valid_active_paths": valid,
                "invalid_active_paths_or_messages": invalid,
                "messages": dict(sorted(totals.items())),
                "sequence_equivalence": dict(seq),
                "hidden_metadata": hidden,
                "content_and_text_breakdown": dict(sorted(detail.items())),
                "historical_reconciliation": reconciliation,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
