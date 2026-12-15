"""Shared, serialisable population and descriptive-analysis settings."""

from dataclasses import asdict, dataclass
from math import isfinite

AXES = ("kind", "format", "model", "platform")


@dataclass(frozen=True)
class SelectionConfig:
    conversations: tuple[str, ...] = ()
    kinds: tuple[str, ...] = ()
    formats: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    platforms: tuple[str, ...] = ()
    author: str = "assistant"
    group_by: tuple[str, ...] = ("kind", "format", "model")
    pool: tuple[str, ...] = ()
    min_value: float = 0
    max_value: float | None = None

    def __post_init__(self):
        for name in (
            "conversations",
            "kinds",
            "formats",
            "models",
            "platforms",
            "group_by",
            "pool",
        ):
            v = getattr(self, name)
            if isinstance(v, str):
                raise ValueError(f"{name} requires a sequence, not a string")
            v = tuple(v)
            if any(not isinstance(x, str) or not x for x in v) or len(set(v)) != len(v):
                raise ValueError(f"Invalid {name}")
            object.__setattr__(self, name, v)
        if self.author not in ("assistant", "user"):
            raise ValueError("Select one author")
        if not set(self.group_by + self.pool) <= set(AXES):
            raise ValueError("Invalid grouping axis; conversation and author are always separate")
        if (
            not isfinite(self.min_value)
            or self.min_value < 0
            or (
                self.max_value is not None
                and (not isfinite(self.max_value) or self.max_value < self.min_value)
            )
        ):
            raise ValueError("Invalid magnitude range")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class DescribeConfig:
    exclude_leading_digit: bool = False
    seed: int = 42
    sample_size: int = 79
    resamples: int = 1000
    window: int = 79
    stride: int = 10

    def __post_init__(self):
        for name in ("seed", "sample_size", "resamples", "window", "stride"):
            n = getattr(self, name)
            if isinstance(n, bool) or not isinstance(n, int) or n < (0 if name == "seed" else 1):
                raise ValueError(f"Invalid {name}")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class LagConfig:
    """Design for descriptive magnitude-conditioned pair comparisons."""

    distance: str = "counter"
    scope: str = "all_pairs"
    metric: str = "exact"
    near_max: int = 20
    far_min: int = 300
    min_pairs: int = 100
    magnitude_scheme: str = "original"
    magnitude_edges: tuple[float, ...] = ()
    suffix_width: int = 3

    def __post_init__(self):
        if self.distance not in ("counter", "reply"):
            raise ValueError("Unknown distance axis")
        if self.scope not in ("all_pairs", "cross_response", "same_response"):
            raise ValueError("Unknown pair scope")
        if self.metric not in ("exact", "integer_suffix", "decimal_digit"):
            raise ValueError("Unknown collision metric")
        for name in ("near_max", "far_min", "min_pairs", "suffix_width"):
            n = getattr(self, name)
            if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.near_max >= self.far_min:
            raise ValueError("Near and far intervals must be disjoint")
        if self.magnitude_scheme not in (
            "original",
            "narrow_5k",
            "wide_10k",
            "log_1.5",
            "quantile_10",
            "custom",
        ):
            raise ValueError("Unknown magnitude scheme")
        edges = tuple(self.magnitude_edges)
        if self.magnitude_scheme == "custom":
            if (
                not edges
                or edges[0] != 0
                or any(not isfinite(x) for x in edges)
                or any(a >= b for a, b in zip(edges, edges[1:]))
            ):
                raise ValueError(
                    "Custom edges must start at zero and increase strictly; infinity is implicit"
                )
        elif edges:
            raise ValueError("Set magnitude_scheme=custom to supply magnitude_edges")
        object.__setattr__(self, "magnitude_edges", edges)

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class PermutationConfig:
    """Monte Carlo settings; zero block size means magnitude-only shuffling."""

    iterations: int = 999
    seed: int = 42
    blocks: tuple[int, ...] = (0, 25, 50, 100, 200)
    include_null: bool = False

    def __post_init__(self):
        for name, lower in (("iterations", 1), ("seed", 0)):
            n = getattr(self, name)
            if isinstance(n, bool) or not isinstance(n, int) or n < lower:
                raise ValueError(f"Invalid {name}")
        blocks = tuple(self.blocks)
        if (
            not blocks
            or any(isinstance(b, bool) or not isinstance(b, int) or b < 0 for b in blocks)
            or len(set(blocks)) != len(blocks)
        ):
            raise ValueError("Supply unique nonnegative integer block sizes")
        if not isinstance(self.include_null, bool):
            raise ValueError("include_null must be boolean")
        object.__setattr__(self, "blocks", blocks)

    def to_dict(self):
        return asdict(self)
