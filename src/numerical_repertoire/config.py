"""Shared, serialisable population and descriptive-analysis settings."""
from dataclasses import dataclass, asdict
from math import isfinite

AXES = ('kind', 'format', 'model', 'platform')

@dataclass(frozen=True)
class SelectionConfig:
    conversations: tuple[str, ...] = ()
    kinds: tuple[str, ...] = ()
    formats: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    platforms: tuple[str, ...] = ()
    author: str = 'assistant'
    group_by: tuple[str, ...] = ('kind', 'format', 'model')
    pool: tuple[str, ...] = ()
    min_value: float = 0
    max_value: float | None = None

    def __post_init__(self):
        for name in ('conversations','kinds','formats','models','platforms','group_by','pool'):
            v = getattr(self,name)
            if isinstance(v,str):
                raise ValueError(f'{name} requires a sequence, not a string')
            v = tuple(v)
            if any(not isinstance(x,str) or not x for x in v) or len(set(v)) != len(v):
                raise ValueError(f'Invalid {name}')
            object.__setattr__(self,name,v)
        if self.author not in ('assistant','user'):
            raise ValueError('Select one author')
        if not set(self.group_by+self.pool) <= set(AXES):
            raise ValueError('Invalid grouping axis; conversation and author are always separate')
        if not isfinite(self.min_value) or self.min_value < 0 or (self.max_value is not None and (not isfinite(self.max_value) or self.max_value < self.min_value)):
            raise ValueError('Invalid magnitude range')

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
        for name in ('seed','sample_size','resamples','window','stride'):
            n=getattr(self,name)
            if isinstance(n,bool) or not isinstance(n,int) or n < (0 if name=='seed' else 1):
                raise ValueError(f'Invalid {name}')

    def to_dict(self):
        return asdict(self)
