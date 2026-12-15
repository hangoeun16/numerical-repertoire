"""Read ChatGPT exports locally, one shard at a time."""

import json
import re
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Literal

from ..models import Message

Policy = Literal["graph", "legacy"]
_SHARD = re.compile(r"conversations(?:-\d+)?\.json")


@dataclass
class ArchiveAudit:
    records: int = 0
    unique_ids: int = 0
    duplicates: int = 0
    missing_ids: int = 0
    invalid_records: int = 0


@dataclass(frozen=True)
class Conversation:
    key: str
    raw: dict = field(repr=False)


def iter_conversations(
    path: str | Path, audit: ArchiveAudit | None = None
) -> Iterator[Conversation]:
    """Deduplicate identified records; retain unidentified records separately.

    Directory scans are nonrecursive and accept only named conversation shards.
    Explicit JSON files may contain either one object or an array. ZIP files
    are read without extraction. The audit is final only after exhaustion.
    """
    audit = audit if audit is not None else ArchiveAudit()
    path = Path(path).expanduser()
    seen = set()

    def unpack(data):
        for raw in data if isinstance(data, list) else [data]:
            audit.records += 1
            if not isinstance(raw, dict):
                audit.invalid_records += 1
                continue
            cid = raw.get("conversation_id") or raw.get("id")
            if isinstance(cid, str) and cid:
                if cid in seen:
                    audit.duplicates += 1
                    continue
                seen.add(cid)
                audit.unique_ids += 1
                key = "id:" + cid
            else:
                audit.missing_ids += 1
                key = f"unidentified:{audit.records}"
            if not isinstance(raw.get("mapping"), dict):
                audit.invalid_records += 1
                continue
            yield Conversation(key, raw)

    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and _SHARD.fullmatch(p.name))
        if not files:
            raise ValueError("No conversation shards found")
        for file in files:
            with file.open(encoding="utf-8") as stream:
                yield from unpack(json.load(stream))
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = sorted(
                (
                    i
                    for i in archive.infolist()
                    if not i.is_dir() and _SHARD.fullmatch(Path(i.filename).name)
                ),
                key=lambda i: i.filename,
            )
            if not members:
                raise ValueError("No conversation shards found in ZIP")
            for member in members:
                with archive.open(member) as stream:
                    yield from unpack(json.load(stream))
    else:
        with path.open(encoding="utf-8") as stream:
            yield from unpack(json.load(stream))


def active_path(raw: dict) -> list[str]:
    """Return root-to-end node IDs, rejecting broken or cyclic active chains."""
    mapping = raw["mapping"]
    node = raw.get("current_node")
    if not isinstance(node, str) or node not in mapping:
        raise ValueError("Missing or invalid current_node")
    path, seen = [], set()
    while node is not None:
        if not isinstance(node, str) or node in seen or node not in mapping:
            raise ValueError("Broken or cyclic active path")
        entry = mapping[node]
        if not isinstance(entry, dict) or "parent" not in entry:
            raise ValueError("Invalid node or missing parent field")
        seen.add(node)
        path.append(node)
        node = entry["parent"]
    return path[::-1]


def _fields(entry):
    msg = entry.get("message") or {}
    author = (msg.get("author") or {}).get("role")
    content = msg.get("content") or {}
    parts = content.get("parts")
    text = "\n".join(p for p in parts if isinstance(p, str)) if isinstance(parts, list) else ""
    metadata = msg.get("metadata") or {}
    hidden = metadata.get("is_visually_hidden_from_conversation") is True
    return msg, author, content, text, metadata, hidden


def messages(conversation: Conversation, *, policy: Policy = "graph") -> list[Message]:
    """Extract active-path text messages. Legacy reproduces v2 ordering/filter.

    Graph policy additionally excludes explicitly hidden records and requires
    text or multimodal_text content type (string parts only). Neither policy
    guarantees that every retained message was actually displayed in the UI.
    """
    if policy not in ("graph", "legacy"):
        raise ValueError("Unknown message policy")
    raw = conversation.raw
    path = active_path(raw)
    mapping = raw["mapping"]
    main = set(path)
    order = path if policy == "graph" else [k for k in mapping if k in main]
    records = []
    for node in order:
        msg, role, content, text, meta, hidden = _fields(mapping[node])
        if role not in ("user", "assistant") or not text.strip():
            continue
        if policy == "graph" and (
            hidden or content.get("content_type") not in ("text", "multimodal_text")
        ):
            continue
        records.append((node, msg, role, content, text, meta, hidden))
    if policy == "legacy":
        records.sort(key=lambda r: r[1].get("create_time") or 0)
    result = []
    assistant_index = 0
    for i, (node, msg, role, content, text, meta, hidden) in enumerate(records):
        result.append(
            Message(
                conversation.key,
                node,
                role,
                text,
                i,
                assistant_index if role == "assistant" else None,
                meta.get("resolved_model_slug") or meta.get("model_slug") or "unknown",
                msg.get("create_time"),
                content.get("content_type") or "unknown",
                hidden,
            )
        )
        assistant_index += role == "assistant"
    return result


def audit_messages(conversation: Conversation) -> Counter:
    """Counts only, with no text, IDs, titles or timestamps in output."""
    path = set(active_path(conversation.raw))
    counts = Counter()
    for key, entry in conversation.raw["mapping"].items():
        msg, role, content, text, meta, hidden = _fields(entry)
        counts["mapping_nodes"] += 1
        if not msg:
            counts["null_or_empty_message"] += 1
            continue
        branch = "active" if key in path else "alternative"
        counts[f"{branch}_messages"] += 1
        counts[f"{branch}_role_{role or 'unknown'}"] += 1
        if hidden:
            counts[f"{branch}_explicitly_hidden"] += 1
        if msg.get("create_time") is None:
            counts[f"{branch}_missing_timestamp"] += 1
        if not text.strip():
            counts[f"{branch}_no_string_text"] += 1
    for policy in ("graph", "legacy"):
        for message in messages(conversation, policy=policy):
            counts[f"{policy}_{message.role}"] += 1
    return counts
