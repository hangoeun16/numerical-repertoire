"""Diagnose graph/legacy ordering and rejected records; aggregate output only."""

import argparse
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

from numerical_repertoire.io.chatgpt import Conversation, messages

SHARD = re.compile(r"conversations(?:-\d+)?\.json")


def raw_records(path):
    path = Path(path).expanduser()

    def unpack(data):
        yield from data if isinstance(data, list) else [data]

    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and SHARD.fullmatch(p.name))
        if not files:
            raise ValueError("No conversation shards found")
        for f in files:
            with f.open(encoding="utf-8") as stream:
                yield from unpack(json.load(stream))
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            entries = sorted(
                (
                    x
                    for x in z.infolist()
                    if not x.is_dir() and SHARD.fullmatch(Path(x.filename).name)
                ),
                key=lambda x: x.filename,
            )
            if not entries:
                raise ValueError("No conversation shards found")
            for entry in entries:
                with z.open(entry) as stream:
                    yield from unpack(json.load(stream))
    else:
        with path.open(encoding="utf-8") as stream:
            yield from unpack(json.load(stream))


def order_diagnosis(graph, legacy):
    g, legacy_ids = [m.node_id for m in graph], [m.node_id for m in legacy]
    if set(g) != set(legacy_ids):
        return Counter({"different_membership": 1})
    if g == legacy_ids:
        return Counter({"same_order": 1})
    out = Counter({"different_order": 1})
    rank = {node: i for i, node in enumerate(legacy_ids)}
    out["moved_message_positions"] = sum(a != b for a, b in zip(g, legacy_ids))
    out["assistant_order_changed"] = int(
        [m.node_id for m in graph if m.role == "assistant"]
        != [m.node_id for m in legacy if m.role == "assistant"]
    )
    out["user_order_changed"] = int(
        [m.node_id for m in graph if m.role == "user"]
        != [m.node_id for m in legacy if m.role == "user"]
    )
    causes = set()
    # Only inspect reversed pairs in conversations with a known mismatch.
    for i, a in enumerate(graph):
        for b in graph[i + 1 :]:
            if rank[a.node_id] < rank[b.node_id]:
                continue
            if a.timestamp is None or b.timestamp is None:
                cause = "missing_timestamp"
            elif a.timestamp == b.timestamp:
                cause = "equal_timestamp"
            elif a.timestamp > b.timestamp:
                cause = "timestamp_inversion"
            else:
                cause = "other"  # unexpected for normal numeric timestamps
            causes.add(cause)
            out["reversed_pairs_" + cause] += 1
            if a.role == b.role == "assistant":
                out["reversed_assistant_pairs_" + cause] += 1
    for cause in causes:
        out["conversations_with_" + cause] += 1
    if len(causes) > 1:
        out["conversations_with_multiple_causes"] += 1
    return out


def inspect_invalid(raw, out):
    out["records_inspected"] += 1
    if not isinstance(raw, dict):
        out["non_object_records"] += 1
        return
    out["object_records"] += 1
    # Do not output keys/values beyond counts of known schema fields.
    for key in (
        "conversation_id",
        "id",
        "title",
        "mapping",
        "current_node",
        "author",
        "content",
        "message",
        "messages",
    ):
        out["has_field_" + key] += int(key in raw)
    mapping = raw.get("mapping")
    if not isinstance(mapping, dict):
        out["missing_or_invalid_mapping"] += 1
        return
    out["mapping_nodes"] += len(mapping)
    for entry in mapping.values():
        if not isinstance(entry, dict):
            continue
        msg = entry.get("message")
        if not isinstance(msg, dict):
            continue
        role = (msg.get("author") or {}).get("role")
        parts = (msg.get("content") or {}).get("parts")
        if (
            role in ("user", "assistant")
            and isinstance(parts, list)
            and any(isinstance(p, str) and p.strip() for p in parts)
        ):
            out["string_text_" + role] += 1


def audit(path):
    counts, order, invalid = Counter(), Counter(), Counter()
    seen = set()
    for raw in raw_records(path):
        counts["records"] += 1
        if not isinstance(raw, dict):
            counts["invalid_records"] += 1
            inspect_invalid(raw, invalid)
            continue
        cid = raw.get("conversation_id") or raw.get("id")
        has_id = isinstance(cid, str) and bool(cid)
        if not has_id:
            counts["missing_ids"] += 1
        elif cid in seen:
            counts["duplicates"] += 1
            continue
        else:
            seen.add(cid)
        if not isinstance(raw.get("mapping"), dict):
            counts["invalid_records"] += 1
            inspect_invalid(raw, invalid)
            continue
        if not has_id:
            inspect_invalid(raw, invalid)
        conv = Conversation("diagnostic", raw)
        try:
            graph, legacy = messages(conv, policy="graph"), messages(conv, policy="legacy")
        except (ValueError, TypeError, KeyError, AttributeError):
            counts["invalid_paths_or_messages"] += 1
            continue
        counts["compared"] += 1
        order.update(order_diagnosis(graph, legacy))
    counts["unique_ids"] = len(seen)
    for k in (
        "same_order",
        "different_order",
        "different_membership",
        "assistant_order_changed",
        "user_order_changed",
        "conversations_with_multiple_causes",
    ):
        order.setdefault(k, 0)
    for cause in ("missing_timestamp", "equal_timestamp", "timestamp_inversion", "other"):
        for prefix in ("conversations_with_", "reversed_pairs_", "reversed_assistant_pairs_"):
            order.setdefault(prefix + cause, 0)
    return {
        "archive": dict(counts),
        "ordering": dict(order),
        "rejected_or_unidentified_records": dict(invalid),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    args = p.parse_args()
    print(json.dumps(audit(args.path), indent=2, sort_keys=True))
