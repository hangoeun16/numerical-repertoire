import pytest

from numerical_repertoire.extract import extract_engagement, select_population
from numerical_repertoire.models import Message


def msg(text, index=0, role="assistant", key="synthetic"):
    return Message(
        key,
        str(index),
        role,
        text,
        index,
        index if role == "assistant" else None,
        "test-model",
        None,
        "text",
        False,
    )


def test_formats_and_order():
    rows = extract_engagement([msg("♡ 1,827\n24.8k upvotes\n댓글 42\n추천 2만\n10k upvotes")])
    assert [(r.kind, r.display, r.value, r.format) for r in rows] == [
        ("heart", "1827", 1827, "exact_int"),
        ("upvote", "24.8k", 24800, "abbr_1dp"),
        ("comment", "42", 42, "exact_int"),
        ("upvote", "2만", 20000, "ko_unit"),
        ("upvote", "10k", 10000, "abbr_int"),
    ]
    assert rows[0].number_text == "1,827"
    assert [r.position for r in rows] == list(range(5))


def test_no_cross_line_and_unrelated_revenue():
    assert not extract_engagement([msg("Likes:\n123\nQ3 revenue 4,827")])


def test_duplicates_preserved_and_overlaps_removed():
    rows = extract_engagement([msg("♡ 827\n♡ 827\n♡ 827 likes")])
    assert len(rows) == 3
    assert {r.display for r in rows} == {"827"}


def test_user_separate_and_empty_reply_index_preserved():
    msgs = [msg("♡ 827", 0, "user"), msg("ordinary text", 1), msg("♡ 1827", 2)]
    assert extract_engagement(msgs)[0].reply_index == 2
    assert extract_engagement(msgs, author="user")[0].reply_index is None


def test_population_selection_and_ablation():
    rows = extract_engagement([msg("♡ 827\n24.8k upvotes\n♡ 1827\n♡ 683")])
    hearts = select_population(rows, kind="heart")
    assert [r.position for r in hearts] == [0, 1, 2]
    assert [r.position for r in hearts if r.value % 1000 != 827] == [2]
    assert rows[2].position == 2


def test_conversation_boundary():
    with pytest.raises(ValueError):
        extract_engagement([msg("♡ 827"), msg("♡ 827", key="other")])


def test_filter_and_decimal_places():
    rows = extract_engagement([msg("1.25k upvotes\n♡ 5\n♡ 827")], min_value=10)
    assert rows[0].format == "abbr_2dp"
    assert rows[1].display == "827"
