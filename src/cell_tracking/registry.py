"""Tiny name -> class registries used to make every pipeline stage swappable.

Each stage module (segmentation, tracking, metrics, ...) owns one `Registry`
instance and decorates its implementations with `@REGISTRY.register("name")`.
Callers then pick a component by string name (e.g. from a CLI flag or config
file) instead of importing a specific class, which is what keeps
`cell_tracking.pipeline` free of per-tool `if/elif` chains.
"""
from __future__ import annotations

from typing import Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """A `dict[str, type[T]]` with a decorator for populating it."""

    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._entries: dict[str, type[T]] = {}

    def register(self, name: str):
        def decorator(cls: type[T]) -> type[T]:
            if name in self._entries:
                raise ValueError(f"{self._kind} '{name}' is already registered")
            self._entries[name] = cls
            return cls

        return decorator

    def get(self, name: str) -> type[T]:
        try:
            return self._entries[name]
        except KeyError:
            available = ", ".join(sorted(self._entries)) or "(none registered)"
            raise KeyError(
                f"Unknown {self._kind} '{name}'. Available: {available}"
            ) from None

    def create(self, name: str, *args, **kwargs) -> T:
        return self.get(name)(*args, **kwargs)

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def __iter__(self):
        return iter(self._entries)

    def keys(self):
        return self._entries.keys()

    def items(self):
        return self._entries.items()

    def __repr__(self) -> str:
        return f"Registry({self._kind!r}, {sorted(self._entries)})"
