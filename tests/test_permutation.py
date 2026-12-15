import itertools
import json
import unittest
from dataclasses import replace

import numpy as np

from numerical_repertoire.ablation import rank_values, suffix_ablation, topk_ablation
from numerical_repertoire.config import LagConfig, PermutationConfig
from numerical_repertoire.lag import near_far
from numerical_repertoire.models import Observation
from numerical_repertoire.permutation import _prepare, _score, _strata, permutation_test


def row(i, v, reply=None, *, display=None, fmt="exact_int"):
    return Observation(
        "synthetic",
        i if reply is None else reply,
        i,
        "model",
        True,
        "assistant",
        "heart",
        fmt,
        str(v) if display is None else display,
        v,
    )


LAG = LagConfig(near_max=1, far_min=3, min_pairs=1)
PERM = PermutationConfig(iterations=31, blocks=(0, 2), seed=7, include_null=True)


class PermutationTests(unittest.TestCase):
    def test_observed_matches_phase4(self):
        rows = [row(i, v) for i, v in enumerate([1, 1, 2, 1, 2, 1001, 1001, 1002, 1001, 1002])]
        for distance, scope in itertools.product(
            ("counter", "reply"), ("all_pairs", "cross_response")
        ):
            c = replace(LAG, distance=distance, scope=scope)
            actual = permutation_test(rows, c, PERM)
            expected = near_far(rows, c)
            self.assertAlmostEqual(actual["near_pct"], expected["near_pct"])
            self.assertAlmostEqual(actual["far_pct"], expected["far_pct"])
            self.assertEqual(actual["bins"], expected["bins"])

    def test_seed_and_block_order_independence(self):
        rows = [row(i, v) for i, v in enumerate([1, 1, 2, 1, 2, 2])]
        r = permutation_test(rows, LAG, PERM)
        self.assertEqual(r, permutation_test(rows, LAG, PERM))
        only = permutation_test(rows, LAG, replace(PERM, blocks=(2,)))
        self.assertEqual(r["tests"][1], only["tests"][0])
        changed = permutation_test(rows, LAG, replace(PERM, seed=99))
        self.assertNotEqual(r["tests"][0]["null_pp"], changed["tests"][0]["null_pp"])

    def test_one_sided_add_one(self):
        rows = [row(i, v) for i, v in enumerate([1, 1, 2, 1, 2, 2])]
        r = permutation_test(rows, LAG, PERM)
        for t in r["tests"]:
            expected = (1 + sum(x >= t["observed_pp"] - 1e-10 for x in t["null_pp"])) / 32
            self.assertEqual(t["p_one_sided"], expected)
            self.assertAlmostEqual(t["residual_pp"], t["observed_pp"] - t["null_mean_pp"])
            self.assertGreaterEqual(t["p_one_sided"], 1 / 32)
            self.assertLessEqual(t["p_one_sided"], 1)

    def test_exact_null_enumerated(self):
        # Four labels, six distinct assignments. Expected mean of unblocked gap is zero.
        rows = [row(i, v) for i, v in enumerate([1, 1, 2, 2])]
        p = _prepare(rows, LAG)
        scores = []
        for labels in set(itertools.permutations(p.codes)):
            n, f = _score(np.array(labels), p.groups, np.array([1.0]))
            scores.append(n - f)
        self.assertEqual(len(scores), 6)
        self.assertAlmostEqual(float(np.mean(scores)), 0)
        r = permutation_test(rows, LAG, replace(PERM, iterations=999, blocks=(0,)))
        self.assertLess(abs(r["tests"][0]["null_mean_pp"]), 5)

    def test_block_strata_keep_magnitude_and_original_reply_index(self):
        rows = [
            row(i, v, rep)
            for i, (v, rep) in enumerate(
                [(1, 24), (2, 24), (1, 25), (2, 25), (1001, 25), (1002, 25)]
            )
        ]
        p = _prepare(rows, LAG)
        strata = _strata(p, 25)
        self.assertEqual([s.tolist() for s in strata], [[0, 1], [2, 3], [4, 5]])
        self.assertEqual([s.tolist() for s in _strata(p, 0)], [[0, 1, 2, 3], [4, 5]])

    def test_constant_strata_and_no_support(self):
        rows = [row(i, 1) for i in range(8)]
        r = permutation_test(rows, LAG, PERM)
        for t in r["tests"]:
            self.assertEqual(t["movable_counters"], 0)
            self.assertEqual(t["null_pp"], [0.0] * 31)
            self.assertEqual(t["p_one_sided"], 1.0)
        r = permutation_test(rows[:1], LAG, PERM)
        self.assertEqual(r["bins"], 0)
        self.assertIsNone(r["difference_pp"])
        self.assertIsNone(r["tests"][0]["p_one_sided"])
        self.assertEqual(r["tests"][0]["permutations"], 0)
        json.dumps(r, allow_nan=False)

    def test_pattern_ineligible_not_shuffled(self):
        rows = [row(0, 1), row(1, 1827), row(2, 2827), row(4, 2828), row(6, 1827)]
        c = replace(LAG, metric="integer_suffix")
        p = _prepare(rows, c)
        self.assertEqual(p.codes[0], -1)
        self.assertNotIn(0, np.concatenate(_strata(p, 0)))
        r = permutation_test(rows, c, PERM)
        self.assertAlmostEqual(r["difference_pp"], near_far(rows, c)["difference_pp"])

    def test_reply_index_missing(self):
        r = Observation("synthetic", None, 0, "model", True, "user", "heart", "exact_int", "1", 1.0)
        with self.assertRaises(ValueError):
            permutation_test([r], LAG, PERM)
        self.assertEqual(permutation_test([r], LAG, replace(PERM, blocks=(0,)))["bins"], 0)

    def test_validation(self):
        for kw in (
            {"iterations": 0},
            {"seed": -1},
            {"blocks": (0, 0)},
            {"blocks": (-1,)},
            {"blocks": ()},
        ):
            with self.assertRaises(ValueError):
                PermutationConfig(**kw)


class AblationTests(unittest.TestCase):
    def test_rank_ties_lexicographic_and_nested(self):
        rows = [row(i, v) for i, v in enumerate([2, 10, 2, 10, 3, 3, 4])]
        self.assertEqual([r["display"] for r in rank_values(rows)], ["10", "2", "3", "4"])
        res = topk_ablation(rows, (2, 1), lag_config=LAG, config=PERM, weight_mode="adaptive")
        self.assertEqual([r["condition"] for r in res["conditions"]], [0, 1, 2])
        self.assertEqual([r["n"] for r in res["conditions"]], [7, 5, 3])

    def test_ablation_preserves_gaps(self):
        rows = [row(0, 2), row(1, 1), row(2, 1), row(3, 2), row(4, 3), row(8, 1)]
        res = topk_ablation(rows, (1,), lag_config=LAG, config=PERM, weight_mode="adaptive")
        r = res["conditions"][1]
        expected = near_far([x for x in rows if x.display != "1"], LAG)
        self.assertEqual(r["near_pairs"], expected["bands"][0]["pairs"])
        self.assertEqual(r["far_pairs"], expected["bands"][1]["pairs"])
        self.assertEqual(r["difference_pp"], expected["difference_pp"])

    def test_fixed_support_weights_and_edges(self):
        rows = [
            row(i, v)
            for i, v in enumerate([1, 1, 2, 3, 1, 2, 3, 1001, 1002, 1001, 1002, 1003, 1001, 1003])
        ]
        r = topk_ablation(rows, (1,), lag_config=LAG, config=PERM)
        a, b = r["conditions"]
        self.assertGreater(a["bins"], 0)
        self.assertEqual(
            [(d["bin"], d["weight"]) for d in a["details"]],
            [(d["bin"], d["weight"]) for d in b["details"]],
        )
        c = replace(LAG, magnitude_scheme="quantile_10")
        r = topk_ablation(rows, (1,), lag_config=c, config=PERM, weight_mode="adaptive")
        self.assertEqual(
            r["conditions"][0]["magnitude_edges"], r["conditions"][1]["magnitude_edges"]
        )

    def test_empty_fixed_support(self):
        rows = [row(i, v) for i, v in enumerate([1, 1, 1, 2, 3])]
        r = topk_ablation(rows, (1,), lag_config=LAG, config=PERM)
        self.assertEqual(r["common_bins"], [])
        self.assertTrue(all(x["difference_pp"] is None for x in r["conditions"]))

    def test_suffix_family_exact_integers_only(self):
        rows = [
            row(0, 827),
            row(1, 1827),
            row(2, 1000, display="1.827k", fmt="abbr_3dp"),
            row(3, 7),
            row(4, 1007),
            row(5, 8270),
        ]
        r = suffix_ablation(rows, "827", lag_config=LAG, config=PERM)
        self.assertEqual(r["conditions"][1]["removed_n"], 2)
        r = suffix_ablation(rows, "007", lag_config=LAG, config=PERM)
        self.assertEqual(r["conditions"][1]["removed_n"], 1)

    def test_ablation_validation(self):
        rows = [row(0, 1), row(1, 2)]
        for ks in ((2,), (-1,), (True,)):
            with self.assertRaises(ValueError):
                topk_ablation(rows, ks, lag_config=LAG, config=PERM)
        for suffix in (827, "", "a"):
            with self.assertRaises(ValueError):
                suffix_ablation(rows, suffix, lag_config=LAG, config=PERM)
        with self.assertRaises(ValueError):
            topk_ablation(rows, (0,), lag_config=LAG, config=PERM, weight_mode="bad")


if __name__ == "__main__":
    unittest.main()
