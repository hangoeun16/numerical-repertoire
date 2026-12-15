"""Select fresh populations before analysis; never reindex an ablation subset."""

from collections import defaultdict
from dataclasses import dataclass, replace

from .config import SelectionConfig
from .models import Observation


@dataclass(frozen=True)
class Population:
    key: tuple[tuple[str, str], ...]
    observations: tuple[Observation, ...]
    warnings: tuple[str, ...]
    config: SelectionConfig


def populations(rows, config=None):
    config = config or SelectionConfig()
    axes = tuple(a for a in config.group_by if a not in config.pool)
    buckets = defaultdict(list)
    for r in rows:
        if r.author != config.author or not r.on_main_path:
            continue
        if any(
            vals and getattr(r, attr) not in vals
            for attr, vals in (
                ("conversation_key", config.conversations),
                ("kind", config.kinds),
                ("format", config.formats),
                ("model", config.models),
                ("platform", config.platforms),
            )
        ):
            continue
        if r.value < config.min_value or (
            config.max_value is not None and r.value > config.max_value
        ):
            continue
        key = (("conversation_key", r.conversation_key), ("author", r.author)) + tuple(
            (a, getattr(r, a)) for a in axes
        )
        buckets[key].append(r)
    out = []
    for key, group in sorted(buckets.items()):
        group.sort(key=lambda r: r.position)
        if len({r.position for r in group}) != len(group):
            raise ValueError(
                "Duplicate positions; supply one original extraction stream per conversation and author"
            )
        warnings = tuple(
            f"Mixed {a}: " + ", ".join(sorted({getattr(r, a) for r in group}))
            for a in ("kind", "format", "model", "platform")
            if len({getattr(r, a) for r in group}) > 1
        )
        out.append(
            Population(
                key, tuple(replace(r, position=i) for i, r in enumerate(group)), warnings, config
            )
        )
    return out
