"""Shared immutable records. Message records contain private data."""

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal


@dataclass(frozen=True)
class Message:
    conversation_key: str
    node_id: str
    role: Literal["user", "assistant"]
    text: str = field(repr=False)
    message_index: int
    reply_index: int | None
    model: str
    timestamp: float | None
    content_type: str
    hidden: bool
    on_main_path: bool = True


@dataclass(frozen=True)
class Observation:
    """One extracted occurrence, not one distinct value.

    Positions refer to the selected analysis population before ablation.
    Use separate conversation keys and never compact positions after removal.
    """

    conversation_key: str
    reply_index: int | None
    position: int
    model: str
    on_main_path: bool
    author: Literal["assistant", "user"]
    kind: str
    format: str
    display: str
    value: float
    platform: str = "unknown"
    platform_source: str = "unknown"
    number_text: str = ""
    unit: str = ""

    def __post_init__(self):
        if not self.conversation_key or not self.display:
            raise ValueError("Conversation key and display are required")
        if self.position < 0 or (self.reply_index is not None and self.reply_index < 0):
            raise ValueError("Positions must be nonnegative")
        if self.author not in ("user", "assistant"):
            raise ValueError("Invalid author")
        if self.author == "assistant" and self.reply_index is None:
            raise ValueError("Assistant observations require a reply index")
        if not isfinite(self.value) or self.value < 0:
            raise ValueError("Value must be finite and nonnegative")
