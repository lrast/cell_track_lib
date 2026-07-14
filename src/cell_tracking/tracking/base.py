"""The `Linker` interface every frame-to-frame tracking stage implements."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np

from cell_tracking.registry import Registry
from cell_tracking.types import Detections, SegmentationHypotheses, TrackingGraph


class Linker(ABC):
    """Links per-frame detections (possibly from multiple segmenters) into a `TrackingGraph`.

    Implementations range from a dependency-free Hungarian/LAP matcher to
    learned (Trackastra) or ILP-based (motile, Ultrack) linkers. Each linker
    declares how many segmentation hypotheses it accepts via ``max_hypotheses``;
    the pipeline validates this at construction time.
    """

    max_hypotheses: ClassVar[int | None] = 1
    needs_label_stacks: ClassVar[bool] = False

    @staticmethod
    def primary_detections(hypotheses: SegmentationHypotheses) -> list[Detections]:
        """First segmentation hypothesis — used by single-stream linkers."""
        return hypotheses.primary()

    @abstractmethod
    def link(
        self,
        hypotheses: SegmentationHypotheses,
        *,
        scale_zyx: np.ndarray,
        volumes_by_frame: list[np.ndarray] | None = None,
    ) -> TrackingGraph:
        """Link detections across time into tracks (and, optionally, lineages).

        Args:
            hypotheses: one ``list[Detections]`` per segmentation hypothesis,
                each list ordered by timepoint.
            scale_zyx: micrometres per `(z, y, x)` voxel.
            volumes_by_frame: raw intensity volumes, one per timepoint, for
                linkers that reason about appearance or run joint solvers
                (e.g. Trackastra, Ultrack). Ignored by purely geometric
                linkers.
        """
        raise NotImplementedError


# Populated by each concrete module via `@LINKERS.register("name")`.
LINKERS: Registry[Linker] = Registry("linker")
