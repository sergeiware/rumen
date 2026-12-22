"""Protocol for graze discovery sinks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol


class Sink(Protocol):
    name: str

    def write(self, items: Sequence[Any]) -> dict[str, Any]: ...
