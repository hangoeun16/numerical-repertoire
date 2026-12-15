import pytest

from numerical_repertoire.config import DescribeConfig, SelectionConfig
from numerical_repertoire.describe import (
    digit_counts,
    ending_counts,
    matched_windows,
    rarefaction,
    rolling,
    suffix_counts,
    suffix_progression,
    summary,
)
from numerical_repertoire.models import Observation
from numerical_repertoire.selection import populations


def row(i, display="827", kind="heart", model="m1", key="a", format="exact_int", value=827):
    return Observation(key, i, i, model, True, "assistant", kind, format, display, value)


def test_default_groups():
    rows = [
        row(0),
        row(1, kind="like"),
        row(2, model="m2"),
        row(3, key="b"),
        row(4, format="abbr_1dp", display="8.0k", value=8000),
    ]
    assert len(populations(rows)) == 5


def test_pool_and_filter():
    rows = [row(0), row(1, kind="like"), row(2, model="m2"), row(3, key="b")]
    p = populations(rows, SelectionConfig(conversations=["a"], models=["m1"], pool=["kind"]))[0]
    assert len(p.observations) == 2 and p.warnings == ("Mixed kind: heart, like",)
    assert p.config.to_dict()["pool"] == ("kind",)


def test_position_selection_and_preservation():
    rows = [row(0), row(3, kind="like"), row(7, display="683", value=683)]
    p = populations(rows, SelectionConfig(kinds=("heart",)))[0].observations
    assert [r.position for r in p] == [0, 1]
    assert [r.reply_index for r in p] == [0, 7]
    assert [r.position for r in p if r.display != "827"] == [1]


def test_invalid_config():
    for kw in [
        dict(group_by=("conversation",)),
        dict(kinds="heart"),
        dict(min_value=-1),
        dict(max_value=-1),
    ]:
        with pytest.raises(ValueError):
            SelectionConfig(**kw)
    with pytest.raises(ValueError):
        DescribeConfig(sample_size=0)


def test_metrics():
    s = summary([row(0), row(1), row(2, display="683", value=683)])
    assert s["n"] == 3 and s["unique"] == 2 and s["repeated_pct"] == pytest.approx(200 / 3)
    assert s["collision_pct"] == pytest.approx(100 / 3) and s["mode_count"] == 2
    assert s["display_entropy"] == pytest.approx(0.918295834)
    assert s["median_engagement"] == 827


def test_empty_and_single():
    assert summary([])["collision_pct"] is None
    assert summary([row(0)])["collision_pct"] is None
    assert summary([])["display_entropy"] is None


def test_digits_and_suffix():
    rows = [
        row(0),
        row(1, display="8.0k", format="abbr_1dp", value=8000),
        row(2, display="10k", format="abbr_int", value=10000),
    ]
    assert digit_counts(rows)["0"] == 2
    assert digit_counts(rows, exclude_leading=True)["8"] == 0
    assert ending_counts(rows) == {"7": 1, "0": 1}
    assert suffix_counts(rows) == {"827": 1}
    assert summary(rows)["decimal_n"] == 1


def test_sampling_and_windows():
    rows = [row(i, display=str(i), value=i) for i in range(10)]
    c = DescribeConfig(sample_size=3, resamples=5, window=4, stride=2)
    assert matched_windows(rows, c)["middle"]["median_engagement"] == 4
    assert rarefaction(rows, c) == rarefaction(rows, c)
    assert [r["start"] for r in rolling(rows, c)] == [0, 2, 4, 6]
    with pytest.raises(ValueError):
        rarefaction(rows, DescribeConfig(sample_size=11))


def test_suffix_progression():
    rows = [row(0), row(3, display="683", value=683)]
    result = suffix_progression(rows, suffix="827", total_replies=5, portions=5)
    assert result[0]["pct"] == 100 and result[1]["pct"] is None and result[3]["pct"] == 0


def test_boundaries():
    with pytest.raises(ValueError):
        summary([row(0), row(1, key="b")])
    with pytest.raises(ValueError):
        populations([row(0), row(0)])
    with pytest.raises(ValueError):
        summary([row(0), row(0)])
