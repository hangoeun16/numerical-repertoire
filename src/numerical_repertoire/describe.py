"""Descriptive statistics over displayed values, not expanded abbreviations."""

import re
from collections import Counter
from math import log2

import numpy as np

from ._pairing import ordered_rows
from .config import DescribeConfig


def entropy(counts):
    counts = list(counts)
    n = sum(counts)
    return -sum(c / n * log2(c / n) for c in counts if c) if n else None


def digits(row):
    # Display is canonical and preserves decimal zeros lost in some CSV imports.
    return re.sub(r"[^0-9]", "", row.display)


def digit_counts(rows, *, exclude_leading=False):
    c = Counter({str(i): 0 for i in range(10)})
    for r in ordered_rows(rows):
        d = digits(r)
        c.update(d[1:] if exclude_leading else d)
    return dict(c)


def ending_counts(rows, *, width=1):
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise ValueError("width must be a positive integer")
    c = Counter()
    for r in ordered_rows(rows):
        if r.format == "exact_int" and len(digits(r)) >= width:
            c[digits(r)[-width:]] += 1
        elif r.format != "exact_int" and width == 1:
            m = re.search(r"\.(\d+)", r.display)
            if m:
                c[m[1][-1]] += 1
    return dict(c)


def suffix_counts(rows, *, width=3):
    return ending_counts((r for r in rows if r.format == "exact_int"), width=width)


def summary(rows, config=None):
    config = config or DescribeConfig()
    rows = ordered_rows(rows)
    n = len(rows)
    c = Counter(r.display for r in rows)
    d = digit_counts(rows, exclude_leading=config.exclude_leading_digit)
    dn = sum(d.values())
    decimals = [re.search(r"\.(\d+)", r.display) for r in rows if r.format != "exact_int"]
    decimals = [m[1][-1] for m in decimals if m]

    def pct(a, b):
        return 100 * a / b if b else None

    values = [r.value for r in rows]
    q = np.quantile(values, [0, 0.25, 0.5, 0.75, 1]).tolist() if n else [None] * 5
    max_count = max(c.values(), default=0)
    return dict(
        n=n,
        unique=len(c),
        unique_pct=pct(len(c), n),
        repeated_pct=pct(sum(v for v in c.values() if v >= 2), n),
        display_entropy=entropy(c.values()),
        collision_pct=pct(sum(v * (v - 1) for v in c.values()), n * (n - 1)),
        dominant_pct=pct(max_count, n),
        modes=sorted(k for k, v in c.items() if v == max_count),
        mode_count=max_count,
        minimum=q[0],
        q1=q[1],
        median_engagement=q[2],
        q3=q[3],
        maximum=q[4],
        digit_entropy=entropy(d.values()),
        digit_278_pct=pct(sum(d[k] for k in "278"), dn),
        digit_05_pct=pct(d["0"] + d["5"], dn),
        decimal_8_pct=pct(decimals.count("8"), len(decimals)),
        digit_n=dn,
        decimal_n=len(decimals),
        digits=d,
    )


def matched_windows(rows, config=None):
    config = config or DescribeConfig()
    rows = ordered_rows(rows)
    n = config.sample_size
    if len(rows) < n:
        raise ValueError("Insufficient observations")
    mid = (len(rows) - n) // 2
    return {
        name: summary(rows[start : start + n], config)
        for name, start in [("first", 0), ("middle", mid), ("last", len(rows) - n)]
    }


def rarefaction(rows, config=None):
    config = config or DescribeConfig()
    rows = ordered_rows(rows)
    n = config.sample_size
    if len(rows) < n:
        raise ValueError("Insufficient observations")
    rng = np.random.default_rng(config.seed)
    samples = [
        summary([rows[i] for i in rng.choice(len(rows), n, replace=False)], config)
        for _ in range(config.resamples)
    ]
    aggregate = {}
    for key, val in samples[0].items():
        if isinstance(val, (int, float)) and all(s[key] is not None for s in samples):
            a = [s[key] for s in samples]
            lo, med, hi = np.quantile(a, [0.025, 0.5, 0.975])
            aggregate[key] = {
                "mean": float(np.mean(a)),
                "p2.5": float(lo),
                "median": float(med),
                "p97.5": float(hi),
            }
    return {"config": config.to_dict(), "samples": samples, "aggregate": aggregate}


def rolling(rows, config=None):
    config = config or DescribeConfig()
    rows = ordered_rows(rows)
    return [
        dict(start=i, end=i + config.window - 1, **summary(rows[i : i + config.window], config))
        for i in range(0, len(rows) - config.window + 1, config.stride)
    ]


def suffix_progression(rows, *, suffix, total_replies, portions=5):
    rows = ordered_rows(rows)
    if not isinstance(suffix, str) or not re.fullmatch(r"[0-9]+", suffix):
        raise ValueError("Invalid suffix")
    if any(
        isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in (total_replies, portions)
    ):
        raise ValueError("Invalid reply or portion count")
    out = [dict(portion=i, n=0, hits=0, pct=None) for i in range(portions)]
    for r in rows:
        if r.reply_index is None or r.reply_index >= total_replies:
            raise ValueError("Invalid reply index")
        if r.format != "exact_int" or len(digits(r)) < len(suffix):
            continue
        b = out[r.reply_index * portions // total_replies]
        b["n"] += 1
        b["hits"] += digits(r).endswith(suffix)
    for b in out:
        if b["n"]:
            b["pct"] = 100 * b["hits"] / b["n"]
    return out
