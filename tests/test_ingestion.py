import json
import zipfile
from dataclasses import FrozenInstanceError

import pytest

from numerical_repertoire.io import (
    ArchiveAudit,
    active_path,
    audit_messages,
    iter_conversations,
    messages,
)
from numerical_repertoire.models import Observation


def node(parent, role, parts, t, *, kind="text", metadata=None):
    return {
        "parent": parent,
        "message": {
            "author": {"role": role},
            "content": {"parts": parts, "content_type": kind},
            "create_time": t,
            "metadata": metadata or {},
        },
    }


@pytest.fixture
def raw():
    return {
        "id": "synthetic",
        "current_node": "end",
        "mapping": {
            "root": {"parent": None, "message": None},
            "u": node("root", "user", ["Prompt"], 1),
            "alt": node("u", "assistant", ["Discarded branch"], 2),
            "a": node(
                "u",
                "assistant",
                ["First", {"image": "fixture"}, "Second"],
                4,
                metadata={"model_slug": "raw", "resolved_model_slug": "resolved"},
            ),
            "hidden": node(
                "a",
                "assistant",
                ["Hidden"],
                5,
                metadata={"is_visually_hidden_from_conversation": True},
            ),
            "thought": node("hidden", "assistant", ["Internal"], 6, kind="thoughts"),
            "empty": node("thought", "assistant", ["  "], 7),
            "tool": node("empty", "tool", ["Tool output"], 8),
            "end": node("tool", "assistant", ["End"], 3, metadata={"model_slug": "fallback"}),
        },
    }


def test_graph_and_legacy(raw, tmp_path):
    file = tmp_path / "sample.json"
    file.write_text(json.dumps(raw))
    c = next(iter_conversations(file))
    assert active_path(raw) == ["root", "u", "a", "hidden", "thought", "empty", "tool", "end"]
    graph = messages(c)
    assert [m.node_id for m in graph] == ["u", "a", "end"]
    assert [m.reply_index for m in graph] == [None, 0, 1]
    assert graph[1].text == "First\nSecond"
    assert graph[1].model == "resolved" and graph[2].model == "fallback"
    assert [m.node_id for m in messages(c, policy="legacy")] == [
        "u",
        "end",
        "a",
        "hidden",
        "thought",
    ]
    audit = audit_messages(c)
    assert audit["alternative_messages"] == 1
    assert audit["active_explicitly_hidden"] == 1
    assert audit["graph_assistant"] == 2 and audit["legacy_assistant"] == 4


@pytest.mark.parametrize("parent", ["end", "missing", 42])
def test_bad_path(raw, parent):
    raw["mapping"]["end"]["parent"] = parent
    with pytest.raises(ValueError):
        active_path(raw)


def test_invalid_endpoint(raw):
    raw["current_node"] = None
    with pytest.raises(ValueError):
        active_path(raw)


@pytest.mark.parametrize("source", ["directory", "zip"])
def test_shards_and_deduplication(raw, tmp_path, source):
    records = [raw, raw, {k: v for k, v in raw.items() if k != "id"}, 3]
    if source == "directory":
        path = tmp_path
        (path / "conversations-000.json").write_text(json.dumps(records))
        (path / "irrelevant.json").write_text("invalid")
    else:
        path = tmp_path / "export.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("nested/conversations-000.json", json.dumps(records))
            z.writestr("irrelevant.json", "invalid")
    audit = ArchiveAudit()
    rows = list(iter_conversations(path, audit))
    assert len(rows) == 2 and rows[0].key != rows[1].key
    assert (
        audit.records,
        audit.unique_ids,
        audit.duplicates,
        audit.missing_ids,
        audit.invalid_records,
    ) == (4, 1, 1, 1, 1)


def test_observation():
    o = Observation("A", 1, 3, "model", True, "assistant", "heart", "exact_int", "827", 827)
    with pytest.raises(FrozenInstanceError):
        o.position = 4
    with pytest.raises(ValueError):
        Observation("A", None, 3, "model", True, "assistant", "heart", "exact_int", "827", 827)
