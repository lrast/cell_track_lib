"""Swappable segmentation/detection stage.

Every implementation self-registers under `SEGMENTERS` via
`@SEGMENTERS.register("name")`, so callers pick one by name:

    from cell_tracking.segmentation import SEGMENTERS
    segmenter = SEGMENTERS.create("blob")
"""
from __future__ import annotations

from cell_tracking.segmentation.base import SEGMENTERS, Segmenter

# Imported for their registration side effects.
from cell_tracking.segmentation import blob as _blob  # noqa: E402,F401
from cell_tracking.segmentation import cellpose_seg as _cellpose_seg  # noqa: E402,F401
from cell_tracking.segmentation import stardist_seg as _stardist_seg  # noqa: E402,F401

__all__ = ["SEGMENTERS", "Segmenter"]
