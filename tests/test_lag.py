import itertools
import json
import unittest
from dataclasses import replace

from numerical_repertoire.config import LagConfig
from numerical_repertoire.lag import (
    DistanceBand,
    compare,
    lag_profile,
    magnitude_edges,
    near_far,
    sensitivity,
    within_near,
)
from numerical_repertoire.models import Observation


def row(position, value=827, reply=None, *, display=None, fmt="exact_int", key="a"):
    return Observation(
        key,
        position if reply is None else reply,
        position,
        "m",
        True,
        "assistant",
        "heart",
        fmt,
        str(value) if display is None else display,
        value,
    )


def config(**kw):
    return replace(LagConfig(min_pairs=1), **kw)


class LagTests(unittest.TestCase):
    def test_common_support_and_weighting(self):
        # Bin 1 near 3 pairs/1 match, far 3 pairs/1 match;
        # bin 2 near 1 pair/1 match and no far pairs, so it is excluded.
        rows = [row(0, 1), row(1, 1), row(2, 2), row(10, 2), row(20, 1000), row(21, 1000)]
        r = near_far(rows, config(near_max=2, far_min=8))
        self.assertEqual(r["bins"], 1)
        self.assertEqual(r["bands"][0]["pairs"], 3)
        self.assertEqual(r["bands"][1]["pairs"], 3)
        self.assertAlmostEqual(r["near_pct"], 100 / 3)
        self.assertAlmostEqual(r["far_pct"], 100 / 3)
        self.assertAlmostEqual(r["difference_pp"], 0)
        self.assertAlmostEqual(r["ratio"], 1)
        self.assertEqual(r["bands"][0]["raw_same_bin_pairs"], 4)

    def test_min_weights_across_bins(self):
        # Independent manual pair enumeration, nonidentical bin weights.
        rows = [row(i, v) for i, v in enumerate([1, 1001, 1, 1002, 2, 1001, 1, 2, 1001, 2, 1])]
        c = config(near_max=3, far_min=5)
        r = near_far(rows, c)
        counts = [[0, 0], [0, 0]]
        hits = [[0, 0], [0, 0]]
        for a, b in itertools.combinations(rows, 2):
            if (a.value < 1000) != (b.value < 1000):
                continue
            d = b.position - a.position
            t = 0 if d <= 3 else 1 if d >= 5 else None
            if t is not None:
                k = int(a.value >= 1000)
                counts[t][k] += 1
                hits[t][k] += a.display == b.display
        weights = [min(counts[0][k], counts[1][k]) for k in (0, 1)]
        for t, summary in enumerate(r["bands"]):
            expected = (
                sum(w * hits[t][k] / counts[t][k] for k, w in enumerate(weights))
                / sum(weights)
                * 100
            )
            self.assertAlmostEqual(summary["rate_pct"], expected)
            self.assertEqual(summary["pairs"], sum(counts[t]))

    def test_position_gaps_preserved(self):
        rows = [row(0), row(20), row(300)]
        r = near_far(rows, config(near_max=5, far_min=200))
        self.assertEqual(r["bands"][0]["raw_same_bin_pairs"], 0)
        self.assertEqual(r["bands"][1]["raw_same_bin_pairs"], 2)
        self.assertIsNone(r["difference_pp"])

    def test_reply_distance_and_within_near(self):
        rows = [row(0, 827, 10), row(1, 827, 10), row(2, 828, 11)]
        bands = (DistanceBand("same", 0, 0), DistanceBand("next", 1, 1))
        r = lag_profile(rows, config(distance="reply"), bands=bands)
        self.assertEqual([b["pairs"] for b in r["bands"]], [1, 2])
        self.assertEqual([b["rate_pct"] for b in r["bands"]], [100, 0])
        r = within_near(rows, config())
        self.assertEqual([b["rate_pct"] for b in r["bands"]], [100, 0])
        r = compare(rows, (DistanceBand("all", 1, None),), config(scope="cross_response"))
        self.assertEqual(r["bands"][0]["pairs"], 2)

    def test_reply_indices_not_compacted(self):
        rows = [row(0, 827, 3), row(1, 827, 25)]
        r = compare(rows, (DistanceBand("gap", 21, 50),), config(distance="reply"))
        self.assertEqual(r["bands"][0]["pairs"], 1)

    def test_patterns_and_exact_not_expanded(self):
        rows = [row(0, 1827), row(1, 2827), row(2, 27)]
        r = compare(rows, (DistanceBand("all", 1, None),), config(metric="integer_suffix"))
        self.assertEqual(r["bands"][0]["pairs"], 1)
        self.assertEqual(r["bands"][0]["rate_pct"], 100)
        rows = [
            row(0, 1800, display="1.8k", fmt="abbr_1dp"),
            row(1, 2800, display="2.8k", fmt="abbr_1dp"),
            row(2, 1800, display="1800"),
            row(3, 2000, display="2k", fmt="abbr_int"),
        ]
        r = compare(rows, (DistanceBand("all", 1, None),), config(metric="decimal_digit"))
        self.assertEqual(r["bands"][0]["pairs"], 1)
        self.assertEqual(r["bands"][0]["rate_pct"], 100)
        r = compare(rows[:3], (DistanceBand("all", 1, None),), config())
        self.assertEqual(r["bands"][0]["rate_pct"], 0)

    def test_empty_support_and_serialisable(self):
        for rows in ([], [row(0)], [row(0), row(1)]):
            r = near_far(rows)
            self.assertEqual(r["bins"], 0)
            self.assertIsNone(r["near_pct"])
            self.assertIsNone(r["ratio"])
            self.assertEqual(r["bands"][0]["pairs"], 0)
            json.dumps(r, allow_nan=False)

    def test_zero_far_rate_ratio_undefined(self):
        r = near_far([row(0, 1), row(1, 1), row(100, 2)], config(near_max=2, far_min=10))
        self.assertEqual(r["near_pct"], 100)
        self.assertEqual(r["far_pct"], 0)
        self.assertIsNone(r["ratio"])

    def test_edges(self):
        r = compare(
            [row(0, 999), row(1, 1000), row(2, 1001)], (DistanceBand("all", 1, None),), config()
        )
        self.assertEqual(r["bands"][0]["pairs"], 1)
        self.assertEqual(r["details"][1]["pairs"], 1)
        self.assertEqual(
            magnitude_edges(
                [0, 1000], config(magnitude_scheme="custom", magnitude_edges=(0, 2000))
            ).tolist(),
            [0, 2000, float("inf")],
        )
        self.assertEqual(
            len(magnitude_edges([1000] * 5, config(magnitude_scheme="quantile_10"))), 3
        )

    def test_sensitivity_settings(self):
        r = sensitivity([row(0), row(1), row(300)], config())
        self.assertEqual(len(r), 25)
        self.assertEqual(
            len(
                {
                    (
                        v["config"]["magnitude_scheme"],
                        v["config"]["near_max"],
                        v["config"]["far_min"],
                    )
                    for v in r
                }
            ),
            25,
        )

    def test_validation(self):
        for kw in (
            {"distance": "time"},
            {"near_max": 300},
            {"min_pairs": 0},
            {"metric": "value"},
            {"magnitude_edges": (0, 100)},
            {"magnitude_scheme": "custom", "magnitude_edges": (0, 0)},
        ):
            with self.assertRaises(ValueError):
                LagConfig(**kw)
        with self.assertRaises(ValueError):
            near_far([row(0), row(0)])
        with self.assertRaises(ValueError):
            near_far([row(0), row(1, key="b")])
        with self.assertRaises(ValueError):
            lag_profile([row(0, reply=2), row(1, reply=1)], config(distance="reply"))
        with self.assertRaises(ValueError):
            compare([row(0)], (DistanceBand("a", 0, 0), DistanceBand("a", 1, 1)))
        with self.assertRaises(ValueError):
            DistanceBand("a", 2, 1)

    def test_chunk_boundaries_no_double_count(self):
        rows = [row(i) for i in range(300)]
        r = compare(rows, (DistanceBand("all", 1, None),), config())
        self.assertEqual(r["bands"][0]["pairs"], 300 * 299 // 2)
        self.assertEqual(r["bands"][0]["matches"], 300 * 299 // 2)


if __name__ == "__main__":
    unittest.main()
