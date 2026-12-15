"""Conditional randomisation of counter labels within fixed magnitude/time strata."""

from dataclasses import dataclass

import numpy as np

from ._pairing import collision_codes, ordered_rows, scope_mask
from .config import LagConfig, PermutationConfig
from .lag import magnitude_edges


@dataclass(frozen=True)
class _Group:
    bin: int
    near_i: np.ndarray
    near_j: np.ndarray
    far_i: np.ndarray
    far_j: np.ndarray

    @property
    def weight(self):
        return min(len(self.near_i), len(self.far_i))


@dataclass(frozen=True)
class _Plan:
    rows: tuple
    codes: np.ndarray
    bins: np.ndarray
    replies: np.ndarray
    groups: tuple
    edges: np.ndarray
    config: LagConfig


def _prepare(rows, config, edges=None):
    rows = ordered_rows(rows)
    if config.distance == "reply" or config.scope != "all_pairs":
        if any(r.reply_index is None for r in rows):
            raise ValueError("Reply indices required for this design")
    pos = np.array([r.position for r in rows], dtype=np.int64)
    replies = np.array(
        [r.reply_index if r.reply_index is not None else -1 for r in rows], dtype=np.int64
    )
    if config.distance == "reply" or config.scope != "all_pairs":
        if (np.diff(replies) < 0).any():
            raise ValueError("Reply indices must be nondecreasing in counter order")
    axis = pos if config.distance == "counter" else replies
    edges = magnitude_edges([r.value for r in rows], config) if edges is None else edges
    bins = np.searchsorted(edges, [r.value for r in rows], side="right") - 1
    codes = collision_codes(rows, config)
    groups = []
    # Construct eligible near/far pairs once; no full dense pair matrix.
    for b in np.unique(bins):
        idx = np.flatnonzero((bins == b) & (codes >= 0))
        near_i, near_j, far_i, far_j = [], [], [], []
        right = idx[None, :]
        for start in range(0, len(idx), 128):
            left = idx[start : start + 128, None]
            valid = left < right
            if config.scope != "all_pairs":
                valid &= scope_mask(replies[left] == replies[right], config.scope)
            distance = axis[right] - axis[left]
            for condition, ai, aj in (
                (distance <= config.near_max, near_i, near_j),
                (distance >= config.far_min, far_i, far_j),
            ):
                ii, jj = np.nonzero(valid & condition)
                ai.append(left[ii, 0])
                aj.append(right[0, jj])
        if (
            near_i
            and sum(map(len, near_i)) >= config.min_pairs
            and sum(map(len, far_i)) >= config.min_pairs
        ):
            groups.append(
                _Group(int(b), *(np.concatenate(a) for a in (near_i, near_j, far_i, far_j)))
            )
    return _Plan(rows, codes, bins, replies, tuple(groups), edges, config)


def _weights(plan):
    return {g.bin: g.weight for g in plan.groups}


def _strata(plan, block):
    if block and (plan.replies < 0).any():
        raise ValueError(
            "Reply indices required for temporal block shuffling; use blocks=(0,) (CLI: --blocks 0) for magnitude-only shuffling"
        )
    blocks = plan.replies // block if block else np.zeros(len(plan.rows), dtype=np.int64)
    eligible = plan.codes >= 0
    keys = sorted(set(zip(plan.bins[eligible], blocks[eligible])))
    out = []
    for b, t in keys:
        s = np.flatnonzero(eligible & (plan.bins == b) & (blocks == t))
        if len(s) > 1 and np.unique(plan.codes[s]).size > 1:
            out.append(s)
    return out


def _score(codes, groups, weights):
    if not groups:
        return None, None
    near = np.array([(codes[g.near_i] == codes[g.near_j]).mean() for g in groups])
    far = np.array([(codes[g.far_i] == codes[g.far_j]).mean() for g in groups])
    return float(100 * (weights @ near)), float(100 * (weights @ far))


def _evaluate(plan, settings, raw_weights=None):
    """Use adaptive support or precomputed positive weights on a subset of bins."""
    if raw_weights is None:
        raw_weights = _weights(plan)
    if not set(raw_weights) <= set(_weights(plan)):
        raise ValueError("Fixed support must be eligible in every condition")
    groups = tuple(g for g in plan.groups if g.bin in raw_weights)
    weights = np.asarray([raw_weights[g.bin] for g in groups], dtype=float)
    if len(weights):
        weights /= weights.sum()
    near, far = _score(plan.codes, groups, weights)
    observed = near - far if near is not None else None
    details = []
    for g, w in zip(groups, weights):
        details.append(
            dict(
                bin=g.bin,
                bin_low=float(plan.edges[g.bin]),
                bin_high=float(plan.edges[g.bin + 1])
                if np.isfinite(plan.edges[g.bin + 1])
                else None,
                near_pairs=len(g.near_i),
                far_pairs=len(g.far_i),
                weight_raw=int(raw_weights[g.bin]),
                weight=float(w),
                near_pct=float(100 * (plan.codes[g.near_i] == plan.codes[g.near_j]).mean()),
                far_pct=float(100 * (plan.codes[g.far_i] == plan.codes[g.far_j]).mean()),
            )
        )
    tests = []
    for block in settings.blocks:
        strata = _strata(plan, block)
        row = dict(
            block=block,
            movable_counters=sum(map(len, strata)),
            observed_pp=observed,
            permutations=0,
            null_mean_pp=None,
            null_p025_pp=None,
            null_p975_pp=None,
            null_std_pp=None,
            residual_pp=None,
            p_one_sided=None,
        )
        if observed is not None:
            # Each block is reproducible independently of order or other blocks.
            rng = np.random.default_rng(np.random.SeedSequence([settings.seed, block]))
            null = np.empty(settings.iterations)
            if not strata:
                null.fill(observed)
            else:
                # Reuse buffers; shuffle original labels each iteration.
                y = plan.codes.copy()
                for i in range(settings.iterations):
                    for s in strata:
                        y[s] = rng.permutation(plan.codes[s])
                    n, f = _score(y, groups, weights)
                    null[i] = n - f
            mean = float(null.mean())
            lo, hi = np.quantile(null, [0.025, 0.975])
            row.update(
                permutations=settings.iterations,
                null_mean_pp=mean,
                null_p025_pp=float(lo),
                null_p975_pp=float(hi),
                null_std_pp=float(null.std(ddof=1)) if len(null) > 1 else None,
                residual_pp=observed - mean,
                p_one_sided=(1 + int(np.count_nonzero(null >= observed - 1e-10))) / (len(null) + 1),
            )
            if settings.include_null:
                row["null_pp"] = null.tolist()
        elif settings.include_null:
            row["null_pp"] = []
        tests.append(row)
    return dict(
        n=len(plan.rows),
        lag_config=plan.config.to_dict(),
        permutation_config=settings.to_dict(),
        magnitude_edges=plan.edges[:-1].tolist(),
        bins=len(groups),
        near_pct=near,
        far_pct=far,
        difference_pp=observed,
        ratio=near / far if far is not None and far > 0 else None,
        near_pairs=sum(len(g.near_i) for g in groups),
        far_pairs=sum(len(g.far_i) for g in groups),
        details=details,
        tests=tests,
    )


def permutation_test(rows, lag_config=None, config=None):
    """One-sided Monte Carlo test of the near–far difference.

    Block 0 shuffles within magnitude intervals; other blocks additionally
    condition on floor(reply_index / block). Only eligible labels are shuffled.
    """
    return _evaluate(_prepare(rows, lag_config or LagConfig()), config or PermutationConfig())
