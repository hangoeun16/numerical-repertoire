"""Internal pair-analysis primitives shared by lag, permutation, and ablation."""

import re

import numpy as np


def ordered_rows(rows):
    rows = tuple(sorted(rows, key=lambda r: r.position))
    if len({(r.conversation_key, r.author) for r in rows}) > 1:
        raise ValueError("One conversation and author per analysis")
    if len({r.position for r in rows}) != len(rows):
        raise ValueError("Duplicate observation positions")
    return rows


def collision_codes(rows, config):
    # Factorise labels into codes; -1 denotes pattern-ineligible observations.
    labels = []
    for r in rows:
        if config.metric == "exact":
            label = r.display
        elif config.metric == "integer_suffix":
            digits = r.display.replace(",", "")
            label = (
                digits[-config.suffix_width :]
                if r.format == "exact_int"
                and re.fullmatch(r"[0-9]+", digits)
                and len(digits) >= config.suffix_width
                and len(digits.lstrip("0") or "0") >= config.suffix_width
                else None
            )
        else:
            m = re.fullmatch(r"[0-9]+\.([0-9]+)(?:[km]|만|천)", r.display)
            label = m[1][-1] if m and r.format != "exact_int" else None
        labels.append(label)
    codes = {}
    return np.array(
        [-1 if label is None else codes.setdefault(label, len(codes)) for label in labels],
        dtype=np.int64,
    )


def scope_mask(same, scope):
    if scope == "same_response":
        return same
    if scope == "cross_response":
        return ~same
    return True
