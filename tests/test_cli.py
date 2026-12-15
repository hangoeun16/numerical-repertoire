import csv
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from numerical_repertoire.io.counters import read_counters, write_counters
from numerical_repertoire.models import Observation

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "synthetic-conversation.json"


class CLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        self.csv = self.dir / "counters.csv"

    def run_cli(self, *args, ok=True):
        p = subprocess.run(
            [sys.executable, "-m", "numerical_repertoire", *map(str, args)],
            capture_output=True,
            text=True,
        )
        if ok:
            self.assertEqual(p.returncode, 0, p.stderr)
        else:
            self.assertNotEqual(p.returncode, 0, p.stdout)
        return p

    def extract(self):
        self.run_cli("extract", EXAMPLE, "-o", self.csv)

    def test_version_and_help(self):
        self.assertEqual(self.run_cli("--version").stdout.strip(), "0.1.0")
        self.assertIn("permute", self.run_cli("--help").stdout)

    def test_extract_privacy_and_active_branch(self):
        p = self.run_cli("extract", EXAMPLE, "-o", self.csv)
        self.assertEqual(json.loads(p.stderr)["invalid_selected_paths"], 0)
        text = self.csv.read_text()
        rows = read_counters(self.csv)
        self.assertEqual(len([r for r in rows if r.kind == "heart"]), 44)
        self.assertEqual({r.conversation_key for r in rows}, {"C0001"})
        for private in (
            "synthetic-conversation",
            "Synthetic discussion",
            "999999",
            "create_time",
            "message_id",
            "conversation_id",
        ):
            self.assertNotIn(private, text)
        self.assertNotIn(4, {r.reply_index for r in rows})
        self.assertNotIn(14, {r.reply_index for r in rows})
        self.assertEqual([r.position for r in rows], list(range(len(rows))))

    def test_zip_and_exact_title_selection(self):
        data = json.loads(EXAMPLE.read_text())
        other = dict(data[0], id="other-synthetic", title="Other synthetic discussion")
        path = self.dir / "export.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("nested/conversations-000.json", json.dumps([other, *data]))
        self.run_cli("extract", path, "--title", "Synthetic discussion", "-o", self.csv)
        self.assertEqual({r.conversation_key for r in read_counters(self.csv)}, {"C0002"})

    def test_no_match_and_overwrite(self):
        self.run_cli("extract", EXAMPLE, "--title", "no match", "-o", self.csv, ok=False)
        self.assertFalse(self.csv.exists())
        self.extract()
        original = self.csv.read_bytes()
        self.run_cli("extract", EXAMPLE, "-o", self.csv, ok=False)
        self.assertEqual(self.csv.read_bytes(), original)
        self.run_cli("summary", self.csv, "-o", self.csv, "--force", ok=False)
        self.assertEqual(self.csv.read_bytes(), original)

    def test_default_groups_and_explicit_pool(self):
        self.extract()
        r = json.loads(self.run_cli("summary", self.csv, "--kind", "heart").stdout)
        self.assertEqual(len(r["populations"]), 2)
        r = json.loads(
            self.run_cli("summary", self.csv, "--kind", "heart", "--pool", "model").stdout
        )
        self.assertEqual(r["populations"][0]["n"], 44)
        self.assertEqual(len(r["populations"]), 1)
        self.assertIn("Mixed model:", r["populations"][0]["warnings"][0])

    def test_old_csv_schema(self):
        self.extract()
        original = read_counters(self.csv)
        with self.csv.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        legacy = self.dir / "legacy.csv"
        fields = [k for k in rows[0] if k not in ("format", "platform", "platform_source")]
        with legacy.open("w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        self.assertEqual(read_counters(legacy), original)

    def test_lag_profile_and_settings(self):
        self.extract()
        r = json.loads(
            self.run_cli(
                "lag",
                self.csv,
                "--kind",
                "heart",
                "--pool",
                "model",
                "--near",
                "3",
                "--far",
                "12",
                "--min-pairs",
                "1",
            ).stdout
        )
        self.assertEqual(r["settings"]["lag"]["near_max"], 3)
        self.assertEqual(r["populations"][0]["result"]["bins"], 1)
        r = json.loads(
            self.run_cli(
                "lag",
                self.csv,
                "--kind",
                "heart",
                "--pool",
                "model",
                "--distance",
                "reply",
                "--mode",
                "profile",
                "--min-pairs",
                "1",
            ).stdout
        )
        self.assertEqual(r["populations"][0]["result"]["bands"][0]["distance"], "same")

    def test_model_position_policy(self):
        rows = [
            Observation(
                "C1",
                i,
                i,
                "v1" if i % 2 == 0 else "v2",
                True,
                "assistant",
                "heart",
                "exact_int",
                "1200",
                1200,
            )
            for i in range(8)
        ]
        with self.csv.open("w", newline="") as stream:
            write_counters(stream, rows)
        args = (
            "lag",
            self.csv,
            "--model",
            "v1",
            "--pool",
            "model",
            "--near",
            "1",
            "--far",
            "3",
            "--min-pairs",
            "1",
        )
        default = json.loads(self.run_cli(*args).stdout)["populations"][0]["result"]
        preserved = json.loads(self.run_cli(*args, "--preserve-model-positions").stdout)[
            "populations"
        ][0]["result"]
        self.assertEqual(default["bins"], 1)
        self.assertEqual(preserved["bins"], 0)
        self.run_cli("lag", self.csv, "--model", "v1", "--preserve-model-positions", ok=False)

    def test_permutation_seed_and_suffix_ablation(self):
        self.extract()
        args = (
            "--kind",
            "heart",
            "--pool",
            "model",
            "--near",
            "3",
            "--far",
            "12",
            "--min-pairs",
            "1",
            "--blocks",
            "0,4",
            "--iterations",
            "11",
            "--seed",
            "7",
        )
        a = self.run_cli("permute", self.csv, *args).stdout
        self.assertEqual(a, self.run_cli("permute", self.csv, *args).stdout)
        tests = json.loads(a)["populations"][0]["result"]["tests"]
        self.assertEqual([t["permutations"] for t in tests], [11, 11])
        a = self.run_cli("ablate", self.csv, *args, "--mode", "suffix", "--suffix", "200").stdout
        r = json.loads(a)["populations"][0]["result"]
        self.assertGreater(r["conditions"][1]["removed_n"], 0)

    def test_topk_and_json_file_output(self):
        self.extract()
        output = self.dir / "result.json"
        self.run_cli(
            "ablate",
            self.csv,
            "--mode",
            "topk",
            "--ks",
            "0,1",
            "--kind",
            "heart",
            "--pool",
            "model",
            "--near",
            "3",
            "--far",
            "12",
            "--min-pairs",
            "1",
            "--blocks",
            "0",
            "--iterations",
            "3",
            "-o",
            output,
        )
        r = json.loads(output.read_text())["populations"][0]["result"]
        self.assertEqual([c["condition"] for c in r["conditions"]], [0, 1])

    def test_user_permutation_requires_magnitude_only_when_no_reply_indices(self):
        rows = [
            Observation(
                "C1",
                None,
                i,
                "v1",
                True,
                "user",
                "heart",
                "exact_int",
                str(1200 + i % 2),
                1200 + i % 2,
            )
            for i in range(8)
        ]
        with self.csv.open("w", newline="") as stream:
            write_counters(stream, rows)
        args = (
            "permute",
            self.csv,
            "--author",
            "user",
            "--near",
            "1",
            "--far",
            "3",
            "--min-pairs",
            "1",
            "--iterations",
            "3",
        )
        p = self.run_cli(*args, ok=False)
        self.assertIn("--blocks 0", p.stderr)
        result = json.loads(self.run_cli(*args, "--blocks", "0").stdout)
        self.assertEqual(result["populations"][0]["result"]["tests"][0]["permutations"], 3)

    def test_rarefaction_cli_compact_by_default(self):
        self.extract()
        args = (
            "summary",
            self.csv,
            "--kind",
            "heart",
            "--pool",
            "model",
            "--mode",
            "rarefaction",
            "--sample-size",
            "5",
            "--resamples",
            "4",
        )
        compact = json.loads(self.run_cli(*args).stdout)
        full = json.loads(self.run_cli(*args, "--include-samples").stdout)
        a = compact["populations"][0]["result"]
        b = full["populations"][0]["result"]
        self.assertNotIn("samples", a)
        self.assertEqual(len(b.pop("samples")), 4)
        self.assertEqual(a, b)

    def test_reply_distance_far_threshold_warning(self):
        self.extract()
        args = (
            "lag",
            self.csv,
            "--kind",
            "heart",
            "--pool",
            "model",
            "--distance",
            "reply",
            "--min-pairs",
            "1",
        )
        r = json.loads(self.run_cli(*args).stdout)
        self.assertTrue(any("Far threshold exceeds" in w for w in r["populations"][0]["warnings"]))
        r = json.loads(self.run_cli(*args, "--mode", "profile").stdout)
        self.assertFalse(any("Far threshold exceeds" in w for w in r["populations"][0]["warnings"]))

    def test_invalid_csv_and_bad_settings(self):
        self.csv.write_text("not,a,counter,csv\n")
        self.assertIn("missing required columns", self.run_cli("lag", self.csv, ok=False).stderr)
        self.csv.unlink()
        self.extract()
        self.assertIn("disjoint", self.run_cli("lag", self.csv, "--near", "300", ok=False).stderr)
        self.run_cli("summary", self.csv, "--kind", "not-a-counter", ok=False)


if __name__ == "__main__":
    unittest.main()
