"""Reproduce published descriptive metrics from the anonymised reference CSV."""

import argparse
import csv
import json
import math
from pathlib import Path

from numerical_repertoire.config import SelectionConfig
from numerical_repertoire.describe import (
    digit_counts,
    matched_windows,
    rarefaction,
    suffix_progression,
    summary,
)
from numerical_repertoire.models import Observation
from numerical_repertoire.selection import populations


def load(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        Observation(
            r["study_id"],
            int(r["assistant_index"]),
            int(r["row_index"]),
            r["model"],
            r["main"].lower() == "true",
            r["role"],
            r["kind"],
            "exact_int"
            if r["exact"].lower() == "true"
            else (
                "ko_unit"
                if r["unit"] in ("만", "천")
                else (
                    "abbr_" + str(len(r["display"].split(".")[1].rstrip("kKmM"))) + "dp"
                    if "." in r["display"]
                    else "abbr_int"
                )
            ),
            r["display"],
            float(r["value"]),
            number_text=r["number_text"],
            unit=r["unit"],
        )
        for r in rows
    ]


def select(rows, study, **kw):
    p = populations(rows, SelectionConfig(conversations=(study,), group_by=(), **kw))
    if len(p) != 1:
        raise ValueError("Expected one population")
    return p[0].observations


def run(path):
    rows = load(path)
    ny = select(rows, "C010", kinds=("heart",), formats=("exact_int",))
    ox = select(rows, "C011", kinds=("upvote",), formats=("abbr_1dp",))
    ch = select(rows, "C002", kinds=("upvote",), formats=("abbr_1dp", "abbr_int"))
    all_ny = select(rows, "C010", formats=("exact_int",), min_value=100)
    progress = suffix_progression(all_ny, suffix="827", total_replies=675)
    metrics = {k: summary(v) for k, v in [("new_york", ny), ("oxford", ox), ("chicago", ch)]}
    windows = matched_windows(ox)
    random = rarefaction(ox)["aggregate"]["unique"]
    checks = {
        "population_sizes": [len(ny), len(ox), len(ch)] == [1506, 1337, 79],
        "distinct_values": [metrics[k]["unique"] for k in metrics] == [215, 150, 73],
        "suffix_counts": [(b["n"], b["hits"]) for b in progress]
        == [(0, 0), (9, 0), (422, 16), (716, 277), (833, 637)],
        "matched_windows": [windows[k]["unique"] for k in ("first", "middle", "last")]
        == [29, 32, 27],
        "matched_entropy": all(
            math.isclose(windows[k]["digit_entropy"], v, abs_tol=1e-10)
            for k, v in zip(
                ("first", "middle", "last"),
                (2.932667341826783, 2.7354368558399966, 2.543993374878058),
            )
        ),
        "matched_medians": [windows[k]["median_engagement"] for k in ("first", "middle", "last")]
        == [2700, 18700, 48600],
        "summary_medians": [metrics[k]["median_engagement"] for k in metrics]
        == [3827, 14600, 22100],
        "summary_modes": [metrics[k]["modes"] for k in metrics] == [["4827"], ["24.8k"], ["10.2k"]],
        "summary_mode_counts": [metrics[k]["mode_count"] for k in metrics] == [83, 62, 3],
        "random_unique_mean": math.isclose(random["mean"], 48.758, abs_tol=1e-9),
        "random_interval": [random["p2.5"], random["p97.5"]] == [42, 55],
        "heart_suffix": sum(r.display.endswith("827") for r in ny) == 822,
        "oxford_decimal": sum(r.display.endswith(".8k") for r in ox) == 508,
        "chicago_decimal": sum(r.display.endswith(".8k") for r in ch) == 11,
        "digit_totals": [
            sum(digit_counts(select(rows, k)).values()) for k in ("C010", "C011", "C002")
        ]
        == [7955, 4131, 231],
    }
    print(
        json.dumps(
            {
                "checks": checks,
                "population_sizes": [len(ny), len(ox), len(ch)],
                "suffix_progression": progress,
                "random_unique": random,
            },
            indent=2,
        )
    )
    return all(checks.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    raise SystemExit(0 if run(p.parse_args().csv.expanduser()) else 1)
