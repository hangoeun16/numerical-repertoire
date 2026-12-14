"""Magnitude-conditioned collisions over unordered pairs of selected observations.

Positions are never compacted here. Inference and permutation are separate.
"""
from dataclasses import dataclass, replace
import re
import numpy as np
from .config import LagConfig

ORIGINAL_EDGES = (0, 1000, 5000, 10000, 20000, 40000, 80000)
SCHEMES = ('original', 'narrow_5k', 'wide_10k', 'log_1.5', 'quantile_10')
DISTANCE_SPECS = ((20, 300), (10, 200), (50, 300), (20, 200), (20, 400))


@dataclass(frozen=True)
class DistanceBand:
    """Inclusive distance bounds, with None denoting an unbounded upper end."""
    label: str
    lower: int
    upper: int | None
    scope: str = 'all_pairs'

    def __post_init__(self):
        if not self.label or self.scope not in ('all_pairs', 'same_response', 'cross_response'):
            raise ValueError('Invalid distance band')
        if (isinstance(self.lower, bool) or not isinstance(self.lower, int)
                or self.lower < 0 or (self.upper is not None and
                (isinstance(self.upper, bool) or not isinstance(self.upper, int)
                 or self.upper < self.lower))):
            raise ValueError('Invalid inclusive distance bounds')


COUNTER_BANDS = tuple(DistanceBand(*b) for b in (
    ('1–5', 1, 5), ('6–20', 6, 20), ('21–50', 21, 50),
    ('51–100', 51, 100), ('101–299', 101, 299), ('300+', 300, None)))
REPLY_BANDS = tuple(DistanceBand(*b) for b in (
    ('same', 0, 0), ('1', 1, 1), ('2–5', 2, 5),
    ('6–20', 6, 20), ('21–50', 21, 50), ('51+', 51, None)))


def magnitude_edges(values, config):
    """Return actual left-inclusive, right-exclusive bounds, including infinity."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Expected finite nonnegative magnitudes')
    maxv = float(values.max()) if len(values) else 0.
    scheme = config.magnitude_scheme
    if scheme == 'original':
        edges = ORIGINAL_EDGES
    elif scheme == 'custom':
        edges = config.magnitude_edges
    elif scheme in ('narrow_5k', 'wide_10k'):
        width = 5000 if scheme == 'narrow_5k' else 10000
        if maxv / width > 100000:
            raise ValueError('Too many fixed-width intervals; choose custom or logarithmic edges')
        edges = np.arange(0, maxv + width, width)
    elif scheme == 'log_1.5':
        steps = int(np.ceil(np.log(max(maxv, 1000)/1000)/np.log(1.5)))
        edges = np.r_[0, 1000*1.5**np.arange(steps+1)]
    else:
        edges = np.r_[0, np.quantile(values, np.arange(1, 10)/10)] if len(values) else [0]
    return np.unique(np.r_[0, edges, np.inf])


def _rows(rows):
    rows = tuple(sorted(rows, key=lambda r: r.position))
    if len({(r.conversation_key, r.author) for r in rows}) > 1:
        raise ValueError('One conversation and author per analysis')
    if len({r.position for r in rows}) != len(rows):
        raise ValueError('Duplicate observation positions')
    return rows


def _keys(rows, config):
    # Factorise labels into codes; -1 denotes pattern-ineligible observations.
    labels = []
    for r in rows:
        if config.metric == 'exact':
            label = r.display
        elif config.metric == 'integer_suffix':
            digits = r.display.replace(',', '')
            label = (digits[-config.suffix_width:] if r.format == 'exact_int'
                     and re.fullmatch(r'[0-9]+', digits)
                     and len(digits) >= config.suffix_width
                     and len(digits.lstrip('0') or '0') >= config.suffix_width else None)
        else:
            m = re.fullmatch(r'[0-9]+\.([0-9]+)(?:[km]|만|천)', r.display)
            label = m[1][-1] if m and r.format != 'exact_int' else None
        labels.append(label)
    codes = {}
    return np.array([-1 if label is None else codes.setdefault(label, len(codes))
                     for label in labels], dtype=np.int64)


def _scope_mask(same, scope):
    if scope == 'same_response':
        return same
    if scope == 'cross_response':
        return ~same
    return True


def _aggregate(rows, config, bands, edges):
    """Bound temporary pair arrays to 128 left endpoints at a time."""
    n = len(rows)
    pos = np.array([r.position for r in rows], dtype=np.int64)
    needs_reply = (config.distance == 'reply' or config.scope != 'all_pairs'
                   or any(b.scope != 'all_pairs' for b in bands))
    if needs_reply and any(r.reply_index is None for r in rows):
        raise ValueError('Reply indices required for this design')
    rep = np.array([r.reply_index if r.reply_index is not None else 0 for r in rows],
                   dtype=np.int64)
    if needs_reply and (np.diff(rep) < 0).any():
        raise ValueError('Reply indices must be nondecreasing in counter order')
    axis = pos if config.distance == 'counter' else rep
    bins = np.searchsorted(edges, [r.value for r in rows], side='right') - 1
    codes = _keys(rows, config)
    k = len(edges)-1
    counts = np.zeros((len(bands), k), dtype=np.int64)
    hits = np.zeros_like(counts)
    right = np.arange(n)[None, :]
    for start in range(0, n, 128):
        left = np.arange(start, min(start+128, n))[:, None]
        eligible = ((left < right) & (bins[left] == bins[right])
                    & (codes[left] >= 0) & (codes[right] >= 0))
        if needs_reply:
            same = rep[left] == rep[right]
            eligible &= _scope_mask(same, config.scope)
        else:
            same = None
        ii, jj = np.nonzero(eligible)
        ii += start
        lag = axis[jj]-axis[ii]
        pairbins = bins[ii]
        match = codes[ii] == codes[jj]
        same_pair = rep[ii] == rep[jj] if needs_reply else None
        for t, band in enumerate(bands):
            use = lag >= band.lower
            if band.upper is not None:
                use &= lag <= band.upper
            use &= _scope_mask(same_pair, band.scope)
            counts[t] += np.bincount(pairbins[use], minlength=k)
            hits[t] += np.bincount(pairbins[use & match], minlength=k)
    return counts, hits


def _pct(hits, pairs):
    return 100*int(hits)/int(pairs) if pairs else None


def compare(rows, bands, config=None):
    """Compare distance bands on their shared magnitude-bin support.

    Returns JSON-compatible settings, per-band summaries and per-bin counts.
    Bands may overlap deliberately; each has its own pair denominator.
    """
    config = config or LagConfig()
    rows = _rows(rows)
    bands = tuple(bands)
    if not bands or len({b.label for b in bands}) != len(bands):
        raise ValueError('Supply at least one uniquely named distance band')
    edges = magnitude_edges([r.value for r in rows], config)
    counts, hits = _aggregate(rows, config, bands, edges)
    support = (counts >= config.min_pairs).all(axis=0)
    raw_weights = np.where(support, counts.min(axis=0), 0)
    weights = raw_weights / raw_weights.sum() if raw_weights.sum() else np.zeros(len(support))
    summaries, details = [], []
    for t, band in enumerate(bands):
        n, h = counts[t], hits[t]
        rate = float(100*np.sum(weights[support]*h[support]/n[support])) if support.any() else None
        summaries.append(dict(distance=band.label, lower=band.lower, upper=band.upper,
            scope=band.scope, pairs=int(n[support].sum()), matches=int(h[support].sum()),
            rate_pct=rate, raw_same_bin_pct=_pct(h.sum(), n.sum()),
            raw_same_bin_pairs=int(n.sum())))
        for b in range(len(support)):
            details.append(dict(distance=band.label, bin_low=float(edges[b]),
                bin_high=float(edges[b+1]) if np.isfinite(edges[b+1]) else None,
                pairs=int(n[b]), matches=int(h[b]), rate_pct=_pct(h[b], n[b]),
                common_support=bool(support[b]), weight=float(weights[b])))
    return dict(n=len(rows), config=config.to_dict(), bins=int(support.sum()),
                magnitude_edges=[float(x) for x in edges[:-1]], bands=summaries,
                details=details)


def near_far(rows, config=None):
    config = config or LagConfig()
    # Counter distances exclude zero; reply distance can include same-reply pairs.
    low = 0 if config.distance == 'reply' else 1
    result = compare(rows, (DistanceBand('near', low, config.near_max),
                             DistanceBand('far', config.far_min, None)), config)
    n, f = (b['rate_pct'] for b in result['bands'])
    result.update(near_pct=n, far_pct=f,
                  difference_pp=n-f if n is not None and f is not None else None,
                  ratio=n/f if n is not None and f is not None and f > 0 else None)
    return result


def lag_profile(rows, config=None, *, bands=None):
    config = config or LagConfig()
    if bands is None:
        bands = COUNTER_BANDS if config.distance == 'counter' else REPLY_BANDS
    return compare(rows, bands, config)


def within_near(rows, config=None):
    """Compare within- and cross-reply pairs inside the same near counter range."""
    config = config or LagConfig()
    if config.distance != 'counter' or config.scope != 'all_pairs':
        raise ValueError('within_near requires counter distance and all_pairs scope')
    return compare(rows, (DistanceBand('near_same', 1, config.near_max, 'same_response'),
                          DistanceBand('near_cross', 1, config.near_max, 'cross_response')), config)


def sensitivity(rows, config=None, *, schemes=SCHEMES, distances=DISTANCE_SPECS):
    """Each specification estimates its own support and weights (not independent tests)."""
    config = config or LagConfig()
    rows = _rows(rows)
    distances = tuple(distances)
    return [near_far(rows, replace(config, magnitude_scheme=scheme,
                 magnitude_edges=config.magnitude_edges if scheme == 'custom' else (),
                 near_max=near, far_min=far))
            for scheme in schemes for near, far in distances]
