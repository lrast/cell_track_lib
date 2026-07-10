"""The `Linker` interface every frame-to-frame tracking stage implements."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from cell_tracking.registry import Registry
from cell_tracking.types import Detections, TrackingGraph


class Linker(ABC):
    """Links per-frame `Detections` into a `TrackingGraph`.

    Implementations range from a dependency-free Hungarian/LAP matcher to
    learned (Trackastra) or ILP-based (motile, Ultrack-adjacent) linkers.
    """

    @abstractmethod
    def link(
        self,
        detections_by_frame: list[Detections],
        *,
        scale_zyx: np.ndarray,
        volumes_by_frame: list[np.ndarray] | None = None,
    ) -> TrackingGraph:
        """Link detections across time into tracks (and, optionally, lineages).

        Args:
            detections_by_frame: one `Detections` per timepoint, in order.
            scale_zyx: micrometres per `(z, y, x)` voxel.
            volumes_by_frame: raw intensity volumes, one per timepoint, for
                linkers that reason about appearance rather than just
                position (e.g. Trackastra). Ignored by purely geometric
                linkers.
        """
        raise NotImplementedError


# Populated by each concrete module via `@LINKERS.register("name")`.
LINKERS: Registry[Linker] = Registry("linker")
