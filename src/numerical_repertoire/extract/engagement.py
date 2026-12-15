"""Versioned engagement rules, isolated from export ingestion.
Candidates are not verified fictional counters.
"""

import re
from dataclasses import replace
from decimal import Decimal

from ..models import Observation

# ---------------------------------------------------------------- patterns
# Horizontal whitespace only: never join labels and numbers across lines.
_NUMBER_BODY = (
    r"(?P<num>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?:[ \t]*(?P<unit>[kKmM만천])(?![A-Za-z가-힣]))?"
)
NUM = _NUMBER_BODY + r"(?![\d,.])"
NUM_V3 = _NUMBER_BODY + r"(?!\d|[,.]\d)"
RULES = ("v2", "v3")
SYMBOL = r"♡|♥️?|❤️?|🤍|👍|▲|⬆️?|↑|🔼"
LABEL = (
    r"upvotes?|likes?|points?|karma|comments?|replies|reactions?|"
    r"reposts?|retweets?|shares?|views?|votes?|좋아요|공감|추천|댓글|조회수?"
)


def _compile_patterns(number):
    prefix = re.compile(r"(?<!\w)(?P<kind>" + LABEL + r")[ \t]*[:：][ \t]*" + number, re.I)
    symbol_prefix = re.compile(r"(?P<kind>" + SYMBOL + r")[ \t]*" + number)
    korean_prefix = re.compile(r"(?P<kind>좋아요|공감|추천|댓글|조회수)[ \t]+" + number)
    suffix = re.compile(
        r"(?<![\w.,$£€₩])"
        + number
        + r"[ \t]*(?P<kind>"
        + LABEL
        + r"|개의 댓글|명이 좋아합니다)(?![A-Za-z가-힣])",
        re.I,
    )
    return symbol_prefix, suffix, prefix, korean_prefix


_RULE_PATTERNS = {"v2": _compile_patterns(NUM), "v3": _compile_patterns(NUM_V3)}
# Keep the original named compiled patterns available for legacy callers.
SYMBOL_PREFIX, SUFFIX, PREFIX, KOREAN_PREFIX = _RULE_PATTERNS["v2"]


def _patterns_for(rules):
    if rules not in RULES:
        raise ValueError("Unknown extraction rules; choose v2 or v3")
    return _RULE_PATTERNS[rules]


SOCIAL = re.compile(
    r"블라인드|링크드인|레딧|\b(?:Blind|LinkedIn|Reddit)\b|게시판|게시글|댓글 반응|upvotes?|r/[A-Za-z0-9_]+",
    re.I,
)

KIND_MAP = {
    "♡": "heart",
    "♥": "heart",
    "❤": "heart",
    "❤️": "heart",
    "🤍": "heart",
    "👍": "like",
    "▲": "upvote",
    "⬆": "upvote",
    "⬆️": "upvote",
    "↑": "upvote",
    "🔼": "upvote",
    "좋아요": "like",
    "공감": "like",
    "추천": "upvote",
    "댓글": "comment",
    "조회": "view",
    "조회수": "view",
    "개의 댓글": "comment",
    "명이 좋아합니다": "like",
}


def norm_kind(k):
    k = k.strip().rstrip(":：").lower().replace("♥️", "♥")
    if k in KIND_MAP:
        return KIND_MAP[k]
    for stem, name in [
        ("upvote", "upvote"),
        ("like", "like"),
        ("point", "upvote"),
        ("karma", "upvote"),
        ("vote", "upvote"),
        ("comment", "comment"),
        ("repl", "comment"),
        ("reaction", "like"),
        ("repost", "share"),
        ("retweet", "share"),
        ("share", "share"),
        ("view", "view"),
    ]:
        if k.startswith(stem):
            return name
    return k


def parse_num(raw, suffix):
    """Return (int value or None, exact flag). Abbreviated values (1.2k) are not exact."""
    if suffix:
        mult = {"k": 1e3, "m": 1e6, "천": 1e3, "만": 1e4}[suffix.lower()]
        return int(Decimal(raw.replace(",", "")) * int(mult)), False
    if "." in raw:
        return None, False
    return int(raw.replace(",", "")), True


def _passes_context(line, label, kind, rx, symbol_prefix, prefix, suffix, has_social):
    """Apply the original conservative context filters without changing rule order."""
    stripped = line.strip()
    standalone = bool(
        re.fullmatch(
            r"[\s>*_~`•·|()\[\]\-–—:：,\d.kKmM만천♡♥❤️🤍👍▲⬆↑🔼]*(?:likes?|upvotes?|points?|comments?|replies|reactions?|reposts?|retweets?|shares?|views?|votes?|karma|좋아요|공감|추천|댓글|조회수?)[\s\d,.kKmM만천]*",
            stripped,
            re.I,
        )
    )
    multi_counter = len(list(suffix.finditer(line))) >= 2

    if rx is symbol_prefix:
        if not has_social and not re.fullmatch(
            r"[\s>*_~`•·|()\[\]\-–—:：,\d.kKmM만천♡♥❤️🤍👍▲⬆↑🔼]+", stripped
        ):
            return False
    elif not has_social:
        explicit_count = re.fullmatch(r"[\d,.]+[ \t]*(?:개의 댓글|명이 좋아합니다)", stripped)
        labelled_prefix = rx is prefix and stripped.lower().startswith(label.lower())
        if not (standalone or multi_counter or explicit_count or labelled_prefix):
            return False

    if (
        kind == "upvote"
        and re.search(
            r"\b(?:percentage|basis|score|grade|data|bullet|test|percentage points)\b", line, re.I
        )
        and not re.search(r"upvotes?|karma", line, re.I)
    ):
        return False
    if (
        label.lower() in ("share", "shares")
        and not multi_counter
        and not re.search(r"(?:likes?|reposts?|retweets?|comments?|upvotes?)", line, re.I)
    ):
        return False
    return True


def extract(text, broad=False, *, rules="v2"):
    """Extract candidates; v3 changes only the trailing numeric boundary."""
    symbol_prefix, suffix, prefix, korean_prefix = _patterns_for(rules)
    # Strip presentation markup, not line breaks. Do not count UI attributes.
    text = re.sub(r"<[^>\n]+>", "", text)
    text = text.replace("**", "").replace("__", "")
    has_social = bool(SOCIAL.search(text))
    out = []
    taken = set()
    for rx in (symbol_prefix, suffix, prefix, korean_prefix):
        for mt in rx.finditer(text):
            span = mt.span("num")
            if any(a < span[1] and span[0] < b for a, b in taken):
                continue
            kind = norm_kind(mt.group("kind"))
            line = text[
                text.rfind("\n", 0, span[0]) + 1 : text.find("\n", span[1])
                if "\n" in text[span[1] :]
                else len(text)
            ]
            if not broad and not _passes_context(
                line, mt.group("kind"), kind, rx, symbol_prefix, prefix, suffix, has_social
            ):
                continue
            val, exact = parse_num(mt.group("num"), mt.group("unit"))
            if val is None:
                continue
            taken.add(span)
            out.append(
                (
                    span[0],
                    val,
                    exact,
                    kind,
                    mt.group(0),
                    line.strip()[:300],
                    mt.group("num"),
                    mt.group("unit"),
                )
            )
    out.sort()
    return [(v, e, k, raw, line, num, unit) for _, v, e, k, raw, line, num, unit in out]


def _format(number, unit):
    if not unit:
        return "exact_int"
    if unit in ("만", "천"):
        return "ko_unit"
    places = len(number.partition(".")[2])
    return "abbr_int" if places == 0 else f"abbr_{places}dp"


def extract_engagement(
    messages, *, author="assistant", broad=False, kinds=None, min_value=0, rules="v2"
):
    """Extract ordered candidates from one conversation and one author.

    Assign positions in the selected population. Preserve them during ablation.
    For further model/format selection use select_population before analysis.
    Rules v2 preserve the published extractor; v3 allows terminal punctuation.
    """
    _patterns_for(rules)
    if author not in ("assistant", "user") or min_value < 0:
        raise ValueError("Invalid author or minimum value")
    kinds = set(kinds) if kinds is not None else None
    rows = []
    key = None
    for message in messages:
        if key is None:
            key = message.conversation_key
        elif message.conversation_key != key:
            raise ValueError("Extract one conversation at a time")
        if message.role != author:
            continue
        for value, exact, kind, _raw, _line, number, unit in extract(
            message.text, broad, rules=rules
        ):
            if value < min_value or (kinds is not None and kind not in kinds):
                continue
            rows.append(
                Observation(
                    message.conversation_key,
                    message.reply_index,
                    len(rows),
                    message.model,
                    message.on_main_path,
                    message.role,
                    kind,
                    _format(number, unit),
                    number.replace(",", "") + (unit.lower() if unit else ""),
                    value,
                    number_text=number,
                    unit=unit or "",
                )
            )
    return rows


def select_population(rows, *, model=None, kind=None, format=None):
    """Define a fresh analysis population BEFORE lag calculation or ablation."""
    rows = list(rows)
    if len({(r.conversation_key, r.author) for r in rows}) > 1:
        raise ValueError("Select one conversation and author at a time")
    return [
        replace(r, position=i)
        for i, r in enumerate(
            r
            for r in rows
            if (model is None or r.model == model)
            and (kind is None or r.kind == kind)
            and (format is None or r.format == format)
        )
    ]
