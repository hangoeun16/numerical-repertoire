"""Boundary-rule regression, including legacy behaviour and context gating."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from numerical_repertoire.extract import extract_engagement
from numerical_repertoire.extract.engagement import extract
from numerical_repertoire.models import Message


def message(text):
    return Message("synthetic", "node", "assistant", text, 0, 0, "demo-model", None, "text", False)


def displays(text, *, rules="v2", broad=False):
    return [
        (r.kind, r.display, r.value)
        for r in extract_engagement([message(text)], rules=rules, broad=broad)
    ]


def synthetic_export(texts):
    mapping = {"root": {"parent": None, "message": None}}
    parent = "root"
    for i, text in enumerate(texts):
        node = f"r{i}"
        mapping[node] = {
            "parent": parent,
            "message": {
                "author": {"role": "assistant"},
                "content": {"content_type": "text", "parts": [text]},
                "metadata": {"model_slug": "demo-model"},
                "create_time": i + 1,
            },
        }
        parent = node
    return [
        {
            "id": "synthetic-private-marker",
            "title": "synthetic-private-title",
            "mapping": mapping,
            "current_node": parent,
        }
    ]


class ExtractionRulesTests(unittest.TestCase):
    def test_punctuation_regression_examples(self):
        cases = [
            ("♡ 827", [("heart", "827", 827)], [("heart", "827", 827)]),
            ("♡ 827.", [], [("heart", "827", 827)]),
            ("Likes: 827.", [], [("like", "827", 827)]),
            ("❤️ 1.2k.", [], [("heart", "1.2k", 1200)]),
            ("♡ 1,204,", [], [("heart", "1204", 1204)]),
            ("레딧 글, 추천 827, 댓글 41.", [], [("upvote", "827", 827), ("comment", "41", 41)]),
        ]
        for text, old, new in cases:
            with self.subTest(text=text):
                self.assertEqual(displays(text), old)
                self.assertEqual(displays(text, rules="v3"), new)

    def test_reply_label_compatibility(self):
        for rules in ("v2", "v3"):
            self.assertEqual(displays("Replies: 827", rules=rules), [("comment", "827", 827)])
            self.assertEqual(displays("Reply: 827", rules=rules), [])
            self.assertEqual(displays("Replie: 827", rules=rules), [])

    def test_context_filter_unchanged(self):
        # Boundary alone does not bypass the existing conservative context gate.
        text = "♡ 1,204, 💬 38"
        self.assertEqual(displays(text), [])
        self.assertEqual(displays(text, rules="v3"), [])
        self.assertEqual(displays(text, broad=True), [])
        self.assertEqual(displays(text, rules="v3", broad=True), [("heart", "1204", 1204)])
        self.assertEqual(displays("Reddit: " + text, rules="v3"), [("heart", "1204", 1204)])
        for text in ("💬 38", "🔁 12", "👁 100"):
            self.assertEqual(displays(text, rules="v3", broad=True), [])

    def test_no_partial_numeric_token(self):
        for rules in ("v2", "v3"):
            for text in (
                "♡ 1.5",
                "♡ 1.5.",
                "♡ 1,20",
                "♡ 827,38",
                "Likes: 827.0",
                "♡ 1,204.5",
                "♡ 827.129.2",
            ):
                with self.subTest(rules=rules, text=text):
                    self.assertEqual(displays(text, rules=rules), [])
                    self.assertEqual(displays(text, rules=rules, broad=True), [])

    def test_valid_grouping_and_abbreviation(self):
        for rules in ("v2", "v3"):
            self.assertEqual(
                displays("♡ 1,204\n♡ 12.5k\n추천 2만", rules=rules),
                [("heart", "1204", 1204), ("heart", "12.5k", 12500), ("upvote", "2만", 20000)],
            )
        self.assertEqual(
            displays("♡ 12.5k,\n추천 2만.", rules="v3"),
            [("heart", "12.5k", 12500), ("upvote", "2만", 20000)],
        )

    def test_v2_is_default(self):
        text = "♡ 827\n♡ 827.\nLikes: 827.\n24.8k upvotes"
        self.assertEqual(extract(text), extract(text, rules="v2"))
        self.assertEqual(
            extract_engagement([message(text)]), extract_engagement([message(text)], rules="v2")
        )
        r = extract_engagement([message(text)], rules="v3")
        self.assertEqual([x.position for x in r], list(range(4)))

    def test_unknown_rule_rejected_even_for_empty_stream(self):
        with self.assertRaises(ValueError):
            extract("", rules="v4")
        with self.assertRaises(ValueError):
            extract_engagement([], rules="v4")

    def test_cli_and_archive_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "fixture.json"
            archive.write_text(
                json.dumps(synthetic_export(["♡ 827", "♡ 827.", "Likes: 221.", "ordinary text"])),
                encoding="utf-8",
            )
            old = root / "old.csv"
            new = root / "new.csv"
            for output, args in ((old, ()), (new, ("--rules", "v3"))):
                p = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "numerical_repertoire",
                        "extract",
                        str(archive),
                        "-o",
                        str(output),
                        *args,
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(json.loads(p.stderr)["rules"], "v2" if output == old else "v3")
            from numerical_repertoire.io.counters import read_counters

            self.assertEqual(len(read_counters(old)), 1)
            self.assertEqual(len(read_counters(new)), 3)
            script = Path(__file__).resolve().parents[1] / "scripts" / "compare_extraction_rules.py"
            p = subprocess.run(
                [sys.executable, str(script), str(archive), "--progress-every", "0"],
                capture_output=True,
                text=True,
                check=True,
            )
            r = json.loads(p.stdout)
            self.assertEqual(
                r["all_selected_candidates"],
                {
                    "v2": 1,
                    "v3": 3,
                    "matched": 1,
                    "v3_only": 2,
                    "v2_only": 0,
                    "net_change": 2,
                    "net_change_pct": 200.0,
                },
            )
            self.assertEqual(r["changed_messages"], 2)
            self.assertEqual(r["changed_conversations"], 1)
            self.assertEqual(r["threshold_summary"]["v3_entrants"], 1)
            self.assertEqual(r["threshold_summary"]["v2_counters"], 0)
            self.assertEqual(r["threshold_summary"]["v3_counters"], 3)
            self.assertNotIn("synthetic-private", p.stdout)
            self.assertNotIn("827", p.stdout)
            self.assertNotIn("221", p.stdout)


if __name__ == "__main__":
    unittest.main()
