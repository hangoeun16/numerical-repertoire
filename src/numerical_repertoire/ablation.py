"""Remove exact values or integer suffix families without compressing positions."""

import re
from collections import Counter

from ._pairing import ordered_rows
from .config import LagConfig, PermutationConfig
from .lag import magnitude_edges
from .permutation import _evaluate, _prepare, _weights


def rank_values(rows):
    """Descending exact displayed-value frequency; lexicographic ties."""
    rows = ordered_rows(rows)
    counts = Counter(r.display for r in rows)
    return [
        dict(display=display, count=count, share_pct=100 * count / len(rows))
        for display, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]


def _compare(rows, conditions, lag_config, config, weight_mode):
    if weight_mode not in ("adaptive", "fixed_support_weights"):
        raise ValueError("Unknown weighting mode")
    # Even data-derived magnitude edges are resolved once on the baseline.
    edges = magnitude_edges([r.value for r in rows], lag_config)
    plans = [(label, _prepare(subset, lag_config, edges)) for label, subset in conditions]
    common = set.intersection(*(set(_weights(p)) for _, p in plans))
    fixed = {b: w for b, w in _weights(plans[0][1]).items() if b in common}
    results = []
    for label, plan in plans:
        r = _evaluate(plan, config, fixed if weight_mode == "fixed_support_weights" else None)
        r.update(
            condition=label,
            removed_n=len(rows) - r["n"],
            removed_pct=100 * (len(rows) - r["n"]) / len(rows) if rows else None,
        )
        results.append(r)
    return dict(
        weight_mode=weight_mode,
        baseline_n=len(rows),
        common_bins=sorted(common),
        magnitude_edges=edges[:-1].tolist(),
        conditions=results,
    )


def topk_ablation(
    rows,
    ks=(0, 1, 3, 5, 10, 20),
    *,
    lag_config=None,
    config=None,
    weight_mode="fixed_support_weights",
):
    """Rank once on the original population and remove nested top-k sets."""
    rows = ordered_rows(rows)
    ranking = rank_values(rows)
    ks = tuple(ks)
    if any(
        isinstance(k, bool) or not isinstance(k, int) or k < 0 or (k > 0 and k >= len(ranking))
        for k in ks
    ):
        raise ValueError("k must be nonnegative and below the number of distinct values")
    ks = sorted(set((0, *ks)))
    conditions = []
    for k in ks:
        removed = {r["display"] for r in ranking[:k]}
        conditions.append((k, tuple(r for r in rows if r.display not in removed)))
    result = _compare(
        rows, conditions, lag_config or LagConfig(), config or PermutationConfig(), weight_mode
    )
    result.update(mode="topk", ranking=ranking)
    return result


def suffix_ablation(
    rows, suffix, *, lag_config=None, config=None, weight_mode="fixed_support_weights"
):
    """Remove exact integers with a specified final digit string.

    Abbreviations never qualify; leading zeros do not make a short value
    eligible. Suffix is a string so that e.g. '007' remains three digits.
    """
    if not isinstance(suffix, str) or not re.fullmatch(r"[0-9]+", suffix):
        raise ValueError("suffix must be a nonempty ASCII digit string")
    rows = ordered_rows(rows)

    def hit(r):
        s = r.display.replace(",", "")
        return (
            r.format == "exact_int"
            and re.fullmatch(r"[0-9]+", s)
            and len(s.lstrip("0") or "0") >= len(suffix)
            and s.endswith(suffix)
        )

    after = tuple(r for r in rows if not hit(r))
    result = _compare(
        rows,
        [("full", rows), ("without_suffix", after)],
        lag_config or LagConfig(),
        config or PermutationConfig(),
        weight_mode,
    )
    result.update(mode="suffix", suffix=suffix)
    return result
