"""Swappable linking/tracking stage.

Every implementation self-registers under `LINKERS` via
`@LINKERS.register("name")`, so callers pick one by name:

    from cell_tracking.tracking import LINKERS
    linker = LINKERS.create("hungarian")
"""
from __future__ import annotations

from cell_tracking.tracking.base import LINKERS, Linker

# Imported for their registration side effects.
from cell_tracking.tracking import hungarian as _hungarian  # noqa: E402,F401
from cell_tracking.tracking import laptrack_linker as _laptrack_linker  # noqa: E402,F401
from cell_tracking.tracking import motile_linker as _motile_linker  # noqa: E402,F401
from cell_tracking.tracking import btrack_linker as _btrack_linker  # noqa: E402,F401
from cell_tracking.tracking import trackastra_linker as _trackastra_linker  # noqa: E402,F401
from cell_tracking.tracking import ultrack_linker as _ultrack_linker  # noqa: E402,F401

__all__ = ["LINKERS", "Linker"]
